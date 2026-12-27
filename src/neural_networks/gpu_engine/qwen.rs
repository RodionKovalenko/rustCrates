//! Qwen3 language models (e.g. Qwen3-0.6B, Apache 2.0) in the engine: the weights of a Hugging Face checkpoint
//! (`config.json`, `model.safetensors`, `tokenizer.json`) run on the CPU with a key/value cache, in f32 or with
//! int8 weights.
//!
//!   token ids -> embedding
//!     -> layers x (x += Wo attention(rope(q_norm(Wq h)), rope(k_norm(Wk h)), Wv h), h = RMSNorm(x);
//!                  x += Wdown (silu(Wgate h) * Wup h), h = RMSNorm(x))
//!     -> RMSNorm -> head (the embedding when tied) -> logits
//!
//! Grouped-query attention (`num_key_value_heads` < `num_attention_heads`), RMS norm per head on queries and
//! keys, RoPE as in Hugging Face (`rotate_half`: dimension i pairs with i + head_dim / 2).

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;

/// The fields of `config.json` the model needs.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct QwenConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub max_position_embeddings: usize,
}

/// Weight precision of the matrices (norms stay f32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenPrecision {
    F32,
    Int8,
}

impl std::str::FromStr for QwenPrecision {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "f32" => Ok(Self::F32),
            "int8" => Ok(Self::Int8),
            other => Err(format!("unknown precision {other} (f32 | int8)")),
        }
    }
}

/// Entries per int8 scale (along a row).
const GROUP: usize = 64;

/// A matrix of `rows` x `cols` in the layout of torch Linear (`out` x `in`): y_j = W_j . x.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    data: Data,
}

enum Data {
    F32(Vec<f32>),
    /// Values and one scale per GROUP entries of a row.
    Int8(Vec<i8>, Vec<f32>),
}

impl Matrix {
    fn new(values: Vec<f32>, rows: usize, cols: usize, precision: QwenPrecision) -> Self {
        assert_eq!(values.len(), rows * cols);
        let data = match precision {
            QwenPrecision::F32 => Data::F32(values),
            QwenPrecision::Int8 => {
                assert!(cols % GROUP == 0, "int8 needs columns in groups of {GROUP}");
                let groups = cols / GROUP;
                let mut q = vec![0i8; rows * cols];
                let mut scales = vec![0.0f32; rows * groups];
                q.par_chunks_mut(cols).zip(scales.par_chunks_mut(groups)).enumerate().for_each(|(r, (qr, sr))| {
                    let row = &values[r * cols..(r + 1) * cols];
                    for g in 0..groups {
                        let part = &row[g * GROUP..(g + 1) * GROUP];
                        let max = part.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
                        sr[g] = scale;
                        for (o, v) in qr[g * GROUP..(g + 1) * GROUP].iter_mut().zip(part) {
                            *o = (v / scale).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                });
                Data::Int8(q, scales)
            }
        };
        Self { rows, cols, data }
    }

    /// W_r . x.
    #[inline]
    fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let c = self.cols;
        match &self.data {
            Data::F32(w) => dot(&w[r * c..(r + 1) * c], x),
            Data::Int8(q, s) => {
                let groups = c / GROUP;
                let (qr, sr) = (&q[r * c..(r + 1) * c], &s[r * groups..(r + 1) * groups]);
                let mut sum = 0.0f32;
                for g in 0..groups {
                    sum += sr[g] * dot_i8(&qr[g * GROUP..(g + 1) * GROUP], &x[g * GROUP..(g + 1) * GROUP]);
                }
                sum
            }
        }
    }

    /// y = W x for one row x (outputs in parallel chunks).
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.rows];
        y.par_chunks_mut(256).enumerate().for_each(|(chunk, out)| {
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.dot_row(chunk * 256 + i, x);
            }
        });
        y
    }

    /// Y = X W^T for `n` rows of X (n x cols) -> n x rows.
    pub fn matmul(&self, x: &[f32], n: usize) -> Vec<f32> {
        let (k, m) = (self.cols, self.rows);
        let mut y = vec![0.0f32; n * m];
        match &self.data {
            Data::F32(w) => unsafe {
                // Y (n x m) = X (n x k) * W^T: W is m x k row-major, so W^T has row stride 1 and column stride k.
                matrixmultiply::sgemm(n, k, m, 1.0, x.as_ptr(), k as isize, 1, w.as_ptr(), 1, k as isize, 0.0, y.as_mut_ptr(), m as isize, 1);
            },
            Data::Int8(..) => {
                y.par_chunks_mut(m).enumerate().for_each(|(t, row)| {
                    let xt = &x[t * k..(t + 1) * k];
                    for (j, o) in row.iter_mut().enumerate() {
                        *o = self.dot_row(j, xt);
                    }
                });
            }
        }
        y
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight partial sums: the compiler vectorizes this loop.
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for i in 0..chunks {
        for j in 0..8 {
            acc[j] += a[i * 8 + j] * b[i * 8 + j];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn dot_i8(q: &[i8], x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    for i in 0..q.len() / 8 {
        for j in 0..8 {
            acc[j] += q[i * 8 + j] as f32 * x[i * 8 + j];
        }
    }
    acc.iter().sum()
}

pub struct QwenLayer {
    pub input_norm: Vec<f32>,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

pub struct QwenModel {
    pub config: QwenConfig,
    pub embedding: Vec<f32>,
    pub layers: Vec<QwenLayer>,
    pub final_norm: Vec<f32>,
    /// The output head (the embedding table when tied), vocab x hidden.
    pub head: Matrix,
    /// RoPE inverse frequencies, head_dim / 2.
    inv_freq: Vec<f32>,
}

/// Rotated keys and values of all positions so far, per layer: positions x (kv_heads x head_dim).
pub struct QwenCache {
    pub position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// Reads the tensors of a safetensors file as f32 (F32, BF16 and F16 are converted).
pub fn read_safetensors(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err("safetensors file too short".into());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).map_err(|e| format!("safetensors header: {e}"))?;
    let data = &bytes[8 + header_len..];
    let mut out = HashMap::new();
    for (name, info) in header.as_object().ok_or("safetensors header is not an object")? {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().ok_or("tensor without dtype")?;
        let shape: Vec<usize> = info["shape"].as_array().ok_or("tensor without shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
        let offsets = info["data_offsets"].as_array().ok_or("tensor without offsets")?;
        let (a, b) = (offsets[0].as_u64().unwrap_or(0) as usize, offsets[1].as_u64().unwrap_or(0) as usize);
        let raw = &data[a..b];
        let values: Vec<f32> = match dtype {
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => raw.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            "F16" => raw.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        out.insert(name.clone(), (shape, values));
    }
    Ok(out)
}

/// All tensors of a Hugging Face folder: `model.safetensors` or the shards named by `model.safetensors.index.json`.
pub fn read_checkpoint_tensors(dir: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return read_safetensors(&single);
    }
    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("model.safetensors.index.json")).map_err(|e| format!("no model.safetensors and no index: {e}"))?).map_err(|e| format!("index: {e}"))?;
    let mut files: Vec<String> = index["weight_map"].as_object().ok_or("index without weight_map")?.values().filter_map(|v| v.as_str().map(String::from)).collect();
    files.sort();
    files.dedup();
    let mut t = HashMap::new();
    for f in files {
        t.extend(read_safetensors(&dir.join(f))?);
    }
    Ok(t)
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * inv * w;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl QwenModel {
    /// Loads `config.json` and `model.safetensors` from a Hugging Face model folder.
    pub fn load(dir: &Path, precision: QwenPrecision) -> Result<Self, String> {
        let config: QwenConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?).map_err(|e| format!("config.json: {e}"))?;
        let mut t = read_checkpoint_tensors(dir)?;
        let separate_head = !config.tie_word_embeddings && t.contains_key("lm_head.weight");
        let mut take = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let (s, v) = t.remove(name).ok_or(format!("tensor {name} missing"))?;
            if s != shape {
                return Err(format!("{name}: shape {s:?}, expected {shape:?}"));
            }
            Ok(v)
        };
        let c = &config;
        let (d, f, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qd, kvd) = (c.num_attention_heads * hd, c.num_key_value_heads * hd);
        let embedding = take("model.embed_tokens.weight", &[c.vocab_size, d])?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            let m = |v: Vec<f32>, rows: usize, cols: usize| Matrix::new(v, rows, cols, precision);
            layers.push(QwenLayer {
                input_norm: take(&format!("{p}input_layernorm.weight"), &[d])?,
                q: m(take(&format!("{p}self_attn.q_proj.weight"), &[qd, d])?, qd, d),
                k: m(take(&format!("{p}self_attn.k_proj.weight"), &[kvd, d])?, kvd, d),
                v: m(take(&format!("{p}self_attn.v_proj.weight"), &[kvd, d])?, kvd, d),
                o: m(take(&format!("{p}self_attn.o_proj.weight"), &[d, qd])?, d, qd),
                q_norm: take(&format!("{p}self_attn.q_norm.weight"), &[hd])?,
                k_norm: take(&format!("{p}self_attn.k_norm.weight"), &[hd])?,
                post_norm: take(&format!("{p}post_attention_layernorm.weight"), &[d])?,
                gate: m(take(&format!("{p}mlp.gate_proj.weight"), &[f, d])?, f, d),
                up: m(take(&format!("{p}mlp.up_proj.weight"), &[f, d])?, f, d),
                down: m(take(&format!("{p}mlp.down_proj.weight"), &[d, f])?, d, f),
            });
        }
        let final_norm = take("model.norm.weight", &[d])?;
        let head = if separate_head {
            Matrix::new(take("lm_head.weight", &[c.vocab_size, d])?, c.vocab_size, d, precision)
        } else {
            Matrix::new(embedding.clone(), c.vocab_size, d, precision)
        };
        let inv_freq = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f64).powf(2.0 * i as f64 / hd as f64) as f32).collect();
        Ok(Self { config, embedding, layers, final_norm, head, inv_freq })
    }

    pub fn new_cache(&self) -> QwenCache {
        let n = self.config.num_hidden_layers;
        QwenCache { position: 0, keys: vec![Vec::new(); n], values: vec![Vec::new(); n] }
    }

    /// RoPE (rotate_half) of `heads` head vectors of one position, in place.
    fn rope(&self, x: &mut [f32], heads: usize, position: usize) {
        let hd = self.config.head_dim;
        let half = hd / 2;
        for h in 0..heads {
            let v = &mut x[h * hd..(h + 1) * hd];
            for i in 0..half {
                let angle = position as f64 * self.inv_freq[i] as f64;
                let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
                let (a, b) = (v[i], v[i + half]);
                v[i] = a * cos - b * sin;
                v[i + half] = b * cos + a * sin;
            }
        }
    }

    /// Feeds `ids` (positions cache.position ..) and returns the logits of the last one (with `all`: of every one,
    /// rows of vocab_size).
    pub fn forward(&self, cache: &mut QwenCache, ids: &[u32], all: bool) -> Vec<f32> {
        let c = &self.config;
        let (d, hd, nh, nkv, eps) = (c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.rms_norm_eps);
        let (qd, kvd, group) = (nh * hd, nkv * hd, nh / nkv);
        let n = ids.len();
        let start = cache.position;
        let mut x = vec![0.0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.embedding[id as usize * d..(id as usize + 1) * d]);
        }
        let mut h = vec![0.0f32; n * d];
        let scale = 1.0 / (hd as f32).sqrt();
        for (l, layer) in self.layers.iter().enumerate() {
            for t in 0..n {
                rms_norm(&x[t * d..(t + 1) * d], &layer.input_norm, eps, &mut h[t * d..(t + 1) * d]);
            }
            let (mut q, mut k, v) = if n == 1 { (layer.q.matvec(&h), layer.k.matvec(&h), layer.v.matvec(&h)) } else { (layer.q.matmul(&h, n), layer.k.matmul(&h, n), layer.v.matmul(&h, n)) };
            for t in 0..n {
                let qt = &mut q[t * qd..(t + 1) * qd];
                for head in 0..nh {
                    let s = qt[head * hd..(head + 1) * hd].to_vec();
                    rms_norm(&s, &layer.q_norm, eps, &mut qt[head * hd..(head + 1) * hd]);
                }
                self.rope(qt, nh, start + t);
                let kt = &mut k[t * kvd..(t + 1) * kvd];
                for head in 0..nkv {
                    let s = kt[head * hd..(head + 1) * hd].to_vec();
                    rms_norm(&s, &layer.k_norm, eps, &mut kt[head * hd..(head + 1) * hd]);
                }
                self.rope(kt, nkv, start + t);
            }
            cache.keys[l].extend_from_slice(&k);
            cache.values[l].extend_from_slice(&v);
            let (keys, values) = (&cache.keys[l], &cache.values[l]);
            // Causal attention of every new position over the cached ones, one task per (position, head).
            let mut att = vec![0.0f32; n * qd];
            att.par_chunks_mut(hd).enumerate().for_each(|(task, out)| {
                let (t, head) = (task / nh, task % nh);
                let kv = head / group;
                let qh = &q[t * qd + head * hd..t * qd + (head + 1) * hd];
                let len = start + t + 1;
                let mut scores: Vec<f32> = (0..len).map(|s| scale * dot(qh, &keys[s * kvd + kv * hd..s * kvd + (kv + 1) * hd])).collect();
                let max = scores.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for (s, &p) in scores.iter().enumerate() {
                    let w = p / sum;
                    let vs = &values[s * kvd + kv * hd..s * kvd + (kv + 1) * hd];
                    for (o, vv) in out.iter_mut().zip(vs) {
                        *o += w * vv;
                    }
                }
            });
            let o = if n == 1 { layer.o.matvec(&att) } else { layer.o.matmul(&att, n) };
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            for t in 0..n {
                rms_norm(&x[t * d..(t + 1) * d], &layer.post_norm, eps, &mut h[t * d..(t + 1) * d]);
            }
            let (g, u) = if n == 1 { (layer.gate.matvec(&h), layer.up.matvec(&h)) } else { (layer.gate.matmul(&h, n), layer.up.matmul(&h, n)) };
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            let down = if n == 1 { layer.down.matvec(&a) } else { layer.down.matmul(&a, n) };
            x.iter_mut().zip(&down).for_each(|(a, b)| *a += b);
        }
        cache.position += n;
        let rows: Vec<usize> = if all { (0..n).collect() } else { vec![n - 1] };
        let mut logits = Vec::with_capacity(rows.len() * c.vocab_size);
        for t in rows {
            let mut hn = vec![0.0f32; d];
            rms_norm(&x[t * d..(t + 1) * d], &self.final_norm, eps, &mut hn);
            logits.extend(self.head.matvec(&hn));
        }
        logits
    }
}

/// Engine index e of a head vector holds Hugging Face index `rope_pair(e)`: the engine rotates the pairs (2m, 2m + 1),
/// Hugging Face (m, m + hd / 2), both with frequency m. Applied to Q and K (and their norm gammas) alike, the scores
/// do not change.
fn rope_pair(e: usize, hd: usize) -> usize {
    if e % 2 == 0 { e / 2 } else { e / 2 + hd / 2 }
}

/// The engine configuration of a Qwen3 model (the real model with grouped-query attention, QK norm, tied head).
pub fn engine_config(c: &QwenConfig, seq_len: usize, tokenizer: &str) -> Result<super::model::EngineConfig, String> {
    if !c.tie_word_embeddings {
        return Err("only Qwen3 models with tied embeddings are supported (0.6B, 1.7B, 4B)".into());
    }
    if (c.rms_norm_eps - super::model::real::RMS_EPSILON).abs() > 1e-9 {
        return Err(format!("rms_norm_eps {} differs from the engine's {}", c.rms_norm_eps, super::model::real::RMS_EPSILON));
    }
    let base = super::model::EngineConfig::preset("real").ok_or("no real preset")?;
    Ok(super::model::EngineConfig {
        vocab_size: c.vocab_size,
        width: c.hidden_size,
        layers: c.num_hidden_layers,
        heads: c.num_attention_heads,
        kv_heads: c.num_key_value_heads,
        head_size: c.head_dim,
        ffn_hidden: c.intermediate_size,
        window: seq_len,
        seq_len,
        qk_norm: true,
        tied_head: true,
        rope_base: c.rope_theta,
        tokenizer: tokenizer.to_string(),
        ..base
    })
}

/// Converts a Hugging Face Qwen3 folder into an engine configuration and parameter vector (f32).
pub fn import(dir: &Path, seq_len: usize) -> Result<(super::model::EngineConfig, Vec<f32>), String> {
    let qc: QwenConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?).map_err(|e| format!("config.json: {e}"))?;
    let tokenizer = dir.join("tokenizer.json");
    let config = engine_config(&qc, seq_len, &tokenizer.to_string_lossy())?;
    let layout = super::model::Layout::new(&config);
    let mut t = read_checkpoint_tensors(dir)?;
    let mut take = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
        let (s, v) = t.remove(name).ok_or(format!("tensor {name} missing"))?;
        if s != shape {
            return Err(format!("{name}: shape {s:?}, expected {shape:?}"));
        }
        Ok(v)
    };
    let (d, f, hd) = (qc.hidden_size, qc.intermediate_size, qc.head_dim);
    let (qd, kvd) = (qc.num_attention_heads * hd, qc.num_key_value_heads * hd);
    let n = qd + 2 * kvd;
    let mut p = vec![0.0f32; layout.total];
    let e = take("model.embed_tokens.weight", &[qc.vocab_size, d])?;
    p[layout.embedding_re..layout.embedding_re + e.len()].copy_from_slice(&e);
    drop(e);
    // Stored out x in (torch Linear) -> engine in x out, at column `col` of a matrix with `ld` columns; `perm` maps
    // engine output index -> Hugging Face output index.
    let place = |p: &mut [f32], off: usize, ld: usize, col: usize, w: &[f32], outs: usize, ins: usize, perm: &dyn Fn(usize) -> usize| {
        for o in 0..outs {
            let src = perm(o);
            for i in 0..ins {
                p[off + i * ld + col + o] = w[src * ins + i];
            }
        }
    };
    let id = |o: usize| o;
    let per_head = |o: usize| (o / hd) * hd + rope_pair(o % hd, hd);
    for l in 0..qc.num_hidden_layers {
        let lo = layout.real_layers[l];
        let pre = format!("model.layers.{l}.");
        p[lo.attention_norm..lo.attention_norm + d].copy_from_slice(&take(&format!("{pre}input_layernorm.weight"), &[d])?);
        place(&mut p, lo.wqkv, n, 0, &take(&format!("{pre}self_attn.q_proj.weight"), &[qd, d])?, qd, d, &per_head);
        place(&mut p, lo.wqkv, n, qd, &take(&format!("{pre}self_attn.k_proj.weight"), &[kvd, d])?, kvd, d, &per_head);
        place(&mut p, lo.wqkv, n, qd + kvd, &take(&format!("{pre}self_attn.v_proj.weight"), &[kvd, d])?, kvd, d, &id);
        let qn = take(&format!("{pre}self_attn.q_norm.weight"), &[hd])?;
        let kn = take(&format!("{pre}self_attn.k_norm.weight"), &[hd])?;
        let (qo, ko) = (lo.q_norm.ok_or("no q norm")?, lo.k_norm.ok_or("no k norm")?);
        for e in 0..hd {
            p[qo + e] = qn[rope_pair(e, hd)];
            p[ko + e] = kn[rope_pair(e, hd)];
        }
        place(&mut p, lo.wo, d, 0, &take(&format!("{pre}self_attn.o_proj.weight"), &[d, qd])?, d, qd, &id);
        p[lo.ffn_norm..lo.ffn_norm + d].copy_from_slice(&take(&format!("{pre}post_attention_layernorm.weight"), &[d])?);
        place(&mut p, lo.w1, 2 * f, 0, &take(&format!("{pre}mlp.gate_proj.weight"), &[f, d])?, f, d, &id);
        place(&mut p, lo.w1, 2 * f, f, &take(&format!("{pre}mlp.up_proj.weight"), &[f, d])?, f, d, &id);
        place(&mut p, lo.w2, d, 0, &take(&format!("{pre}mlp.down_proj.weight"), &[d, f])?, d, f, &id);
    }
    p[layout.real_final_gamma..layout.real_final_gamma + d].copy_from_slice(&take("model.norm.weight", &[d])?);
    Ok((config, p))
}

/// Writes engine parameters of an imported Qwen3 model as a Hugging Face folder (`model.safetensors` in f32, with
/// `config.json` and the tokenizer files copied from `original`; `bf16`: half the size), loadable by `QwenModel::load` and by transformers.
pub fn export(config: &super::model::EngineConfig, params: &[f32], original: &Path, out: &Path, bf16: bool) -> Result<(), String> {
    let qc: QwenConfig = serde_json::from_str(&std::fs::read_to_string(original.join("config.json")).map_err(|e| format!("config.json: {e}"))?).map_err(|e| format!("config.json: {e}"))?;
    if engine_config(&qc, config.seq_len, &config.tokenizer)?.layers != config.layers || qc.hidden_size != config.width {
        return Err("the checkpoint does not have the shape of the original model".into());
    }
    let layout = super::model::Layout::new(config);
    let (d, f, hd) = (qc.hidden_size, qc.intermediate_size, qc.head_dim);
    let (qd, kvd) = (qc.num_attention_heads * hd, qc.num_key_value_heads * hd);
    let n = qd + 2 * kvd;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    tensors.push(("model.embed_tokens.weight".into(), vec![qc.vocab_size, d], params[layout.embedding_re..layout.embedding_re + qc.vocab_size * d].to_vec()));
    let take = |off: usize, ld: usize, col: usize, outs: usize, ins: usize, inv: &dyn Fn(usize) -> usize| -> Vec<f32> {
        // Hugging Face row r (output) = engine column inv(r).
        let mut w = vec![0.0f32; outs * ins];
        for r in 0..outs {
            let o = inv(r);
            for i in 0..ins {
                w[r * ins + i] = params[off + i * ld + col + o];
            }
        }
        w
    };
    let id = |o: usize| o;
    // Inverse of rope_pair: Hugging Face index m < hd/2 is engine 2m, m + hd/2 is engine 2m + 1.
    let unpair = |m: usize| if m < hd / 2 { 2 * m } else { 2 * (m - hd / 2) + 1 };
    let per_head = |r: usize| (r / hd) * hd + unpair(r % hd);
    for l in 0..qc.num_hidden_layers {
        let lo = layout.real_layers[l];
        let pre = format!("model.layers.{l}.");
        let (qo, ko) = (lo.q_norm.ok_or("no q norm")?, lo.k_norm.ok_or("no k norm")?);
        tensors.push((format!("{pre}input_layernorm.weight"), vec![d], params[lo.attention_norm..lo.attention_norm + d].to_vec()));
        tensors.push((format!("{pre}self_attn.q_proj.weight"), vec![qd, d], take(lo.wqkv, n, 0, qd, d, &per_head)));
        tensors.push((format!("{pre}self_attn.k_proj.weight"), vec![kvd, d], take(lo.wqkv, n, qd, kvd, d, &per_head)));
        tensors.push((format!("{pre}self_attn.v_proj.weight"), vec![kvd, d], take(lo.wqkv, n, qd + kvd, kvd, d, &id)));
        tensors.push((format!("{pre}self_attn.q_norm.weight"), vec![hd], (0..hd).map(|m| params[qo + unpair(m)]).collect()));
        tensors.push((format!("{pre}self_attn.k_norm.weight"), vec![hd], (0..hd).map(|m| params[ko + unpair(m)]).collect()));
        tensors.push((format!("{pre}self_attn.o_proj.weight"), vec![d, qd], take(lo.wo, d, 0, d, qd, &id)));
        tensors.push((format!("{pre}post_attention_layernorm.weight"), vec![d], params[lo.ffn_norm..lo.ffn_norm + d].to_vec()));
        tensors.push((format!("{pre}mlp.gate_proj.weight"), vec![f, d], take(lo.w1, 2 * f, 0, f, d, &id)));
        tensors.push((format!("{pre}mlp.up_proj.weight"), vec![f, d], take(lo.w1, 2 * f, f, f, d, &id)));
        tensors.push((format!("{pre}mlp.down_proj.weight"), vec![d, f], take(lo.w2, d, 0, d, f, &id)));
    }
    tensors.push(("model.norm.weight".into(), vec![d], params[layout.real_final_gamma..layout.real_final_gamma + d].to_vec()));
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    write_safetensors(&out.join("model.safetensors"), &tensors, bf16)?;
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE"] {
        if original.join(name).exists() {
            std::fs::copy(original.join(name), out.join(name)).map_err(|e| format!("{name}: {e}"))?;
        }
    }
    Ok(())
}

/// Writes tensors as a safetensors file, in f32 or (`bf16`, rounded to nearest) bfloat16.
pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)], bf16: bool) -> Result<(), String> {
    let size = if bf16 { 2 } else { 4 };
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, values) in tensors {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        header.insert(name.clone(), serde_json::json!({"dtype": if bf16 { "BF16" } else { "F32" }, "shape": shape, "data_offsets": [offset, offset + size * values.len()]}));
        offset += size * values.len();
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header)).map_err(|e| e.to_string())?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    let io = |e: std::io::Error| e.to_string();
    w.write_all(&(header.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(&header).map_err(io)?;
    for (_, _, values) in tensors {
        for v in values {
            if bf16 {
                w.write_all(&half::bf16::from_f32(*v).to_bits().to_le_bytes()).map_err(io)?;
            } else {
                w.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        }
    }
    w.flush().map_err(io)
}

/// The Qwen chat format for one user message, without thinking (`enable_thinking=False`).
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random Qwen3 checkpoint of `config` in a new folder (safetensors in f32).
    fn tiny_checkpoint(dir: &Path, c: &QwenConfig) {
        let (d, f, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (qd, kvd) = (c.num_attention_heads * hd, c.num_key_value_heads * hd);
        let mut tensors: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![c.vocab_size, d]), ("model.norm.weight".into(), vec![d])];
        for l in 0..c.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            for (n, s) in [("input_layernorm.weight", vec![d]), ("self_attn.q_proj.weight", vec![qd, d]), ("self_attn.k_proj.weight", vec![kvd, d]), ("self_attn.v_proj.weight", vec![kvd, d]), ("self_attn.o_proj.weight", vec![d, qd]), ("self_attn.q_norm.weight", vec![hd]), ("self_attn.k_norm.weight", vec![hd]), ("post_attention_layernorm.weight", vec![d]), ("mlp.gate_proj.weight", vec![f, d]), ("mlp.up_proj.weight", vec![f, d]), ("mlp.down_proj.weight", vec![d, f])] {
                tensors.push((format!("{p}{n}"), s));
            }
        }
        let (mut header, mut data, mut seed) = (serde_json::Map::new(), Vec::<u8>::new(), 12345u64);
        for (name, shape) in &tensors {
            let len: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                let v = if name.ends_with("norm.weight") { 1.0 + 0.2 * u } else { 0.4 * u };
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let json = serde_json::json!({"vocab_size": c.vocab_size, "hidden_size": d, "intermediate_size": f, "num_hidden_layers": c.num_hidden_layers, "num_attention_heads": c.num_attention_heads, "num_key_value_heads": c.num_key_value_heads, "head_dim": hd, "rms_norm_eps": c.rms_norm_eps, "rope_theta": c.rope_theta, "tie_word_embeddings": true});
        std::fs::write(dir.join("config.json"), json.to_string()).unwrap();
    }

    #[test]
    fn cached_steps_match_the_prefill_and_int8_stays_close() {
        let c = QwenConfig { vocab_size: 97, hidden_size: 128, intermediate_size: 192, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 32, rms_norm_eps: 1e-6, rope_theta: 10000.0, tie_word_embeddings: true, max_position_embeddings: 0 };
        let dir = std::env::temp_dir().join(format!("qwen_tiny_{}", std::process::id()));
        tiny_checkpoint(&dir, &c);
        let model = QwenModel::load(&dir, QwenPrecision::F32).unwrap();
        let ids = [3u32, 17, 42, 5, 88, 1, 60];
        let mut cache = model.new_cache();
        let all = model.forward(&mut cache, &ids, true);
        let mut cache = model.new_cache();
        let mut stepped = Vec::new();
        for &id in &ids {
            stepped.extend(model.forward(&mut cache, &[id], false));
        }
        let worst = all.iter().zip(&stepped).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-3, "prefill vs steps {worst}");
        let int8 = QwenModel::load(&dir, QwenPrecision::Int8).unwrap();
        let mut cache = int8.new_cache();
        let q = int8.forward(&mut cache, &ids, true);
        let scale = all.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = all.iter().zip(&q).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 0.05 * scale, "int8 vs f32 {worst} (scale {scale})");
        std::fs::remove_dir_all(&dir).ok();
    }
}
