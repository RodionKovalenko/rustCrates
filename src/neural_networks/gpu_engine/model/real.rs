//! Real-valued model (`EngineConfig::real`): a standard pre-norm transformer with the same training, checkpoint,
//! generation and fine-tuning code as the complex model. First the control model of the complex architecture at the
//! same parameter count; with grouped-query attention, per-head QK norm, a free head size, a tied head and a RoPE
//! base it is also the architecture of Qwen3, whose checkpoints `qwen_import` converts (fine-tuning on the GPU).
//!
//!   token ids -> embedding (W)
//!     -> layers x (x += Wo attention(rope(qn(Q)), rope(kn(K)), V) of RMSNorm(x);  x += W2 swiglu(W1 RMSNorm(x)))
//!     -> RMSNorm -> linear head (or the embedding, tied) -> softmax cross-entropy
//!
//! Q has `heads` heads, K and V `kv_heads` heads of size `head_dim` (query head h reads key/value head
//! h / (heads / kv_heads)); qn / kn are RMS norms over each head with one gamma shared by the heads (`qk_norm`).
//!
//! Untied, the embedding table is stored as two halves (`embedding.re` / `embedding.im`, each vocab x W/2) so that
//! the planar embedding kernels of the complex model serve it unchanged: a row is `[first half | second half]`.
//! Tied, it is one vocab x W matrix (`embedding`, also the head); the same kernels read it with doubled token ids
//! (row 2 id = first half, row 2 id + 1 = second half of a table of W/2 columns).

use rand::{RngExt, SeedableRng};

use super::{Backend, EngineConfig, Gemm, Layout, Model, Segment, HEAD_CHUNK, IGNORE_TARGET};

pub const RMS_EPSILON: f32 = 1e-6;

/// Parameter offsets of one real layer (all matrices row-major, input dimension first).
#[derive(Clone, Copy, Debug)]
pub struct RealLayerOffsets {
    /// RMS norm gamma before the attention (W).
    pub attention_norm: usize,
    /// W x (Q + 2 KV): [Q | K | V] with Q = heads x head_dim, KV = kv_heads x head_dim.
    pub wqkv: usize,
    /// Per-head RMS norm gammas of queries and keys (head_dim each), with `qk_norm`.
    pub q_norm: Option<usize>,
    pub k_norm: Option<usize>,
    /// Attention output projection, Q x W.
    pub wo: usize,
    pub ffn_norm: usize,
    /// W x 2F: [gate a | value b] of SwiGLU.
    pub w1: usize,
    /// F x W.
    pub w2: usize,
}

/// Sizes of the attention of the real model.
#[derive(Clone, Copy)]
struct Dims {
    heads: usize,
    kv: usize,
    hd: usize,
    /// heads x hd and kv x hd.
    qd: usize,
    kvd: usize,
}

impl Dims {
    fn new(c: &EngineConfig) -> Self {
        let (heads, kv, hd) = (c.heads, c.kv_head_count(), c.head_dim());
        Self { heads, kv, hd, qd: heads * hd, kvd: kv * hd }
    }

    fn qkv(&self) -> usize {
        self.qd + 2 * self.kvd
    }

    /// Batched GEMM groups over the query heads: (first query head, key/value head, heads, key/value stride). All
    /// heads at once without grouping; one call per key/value head (stride 0) with it.
    fn groups(&self) -> Vec<(usize, usize, usize, usize)> {
        if self.kv == self.heads {
            return vec![(0, 0, self.heads, self.hd)];
        }
        let group = self.heads / self.kv;
        (0..self.kv).map(|j| (j * group, j, group, 0)).collect()
    }
}

pub(super) fn real_layout(c: &EngineConfig) -> Layout {
    let d = Dims::new(c);
    assert!(c.width % 2 == 0 && d.hd % 2 == 0, "width and head size must be even");
    assert!(c.heads % d.kv == 0, "heads must be a multiple of kv_heads");
    assert!(c.head_size > 0 || c.width % c.heads == 0, "width must split into heads");
    let mut segments = Vec::new();
    let mut total = 0;
    let mut add = |name: String, shape: Vec<usize>| -> usize {
        let offset = total;
        total += shape.iter().product::<usize>();
        segments.push(Segment { name, offset, shape });
        offset
    };
    let (w, f) = (c.width, c.ffn_hidden);
    let (embedding_re, embedding_im) = if c.tied_head {
        let e = add("embedding".into(), vec![c.vocab_size, w]);
        (e, e + w / 2)
    } else {
        (add("embedding.re".into(), vec![c.vocab_size, w / 2]), add("embedding.im".into(), vec![c.vocab_size, w / 2]))
    };
    let mut real_layers = Vec::new();
    for l in 0..c.layers {
        let attention_norm = add(format!("layer{l}.attention.norm.gamma"), vec![w]);
        let wqkv = add(format!("layer{l}.attention.wqkv"), vec![w, d.qkv()]);
        let (q_norm, k_norm) = if c.qk_norm {
            (Some(add(format!("layer{l}.attention.q_norm.gamma"), vec![d.hd])), Some(add(format!("layer{l}.attention.k_norm.gamma"), vec![d.hd])))
        } else {
            (None, None)
        };
        let wo = add(format!("layer{l}.attention.wo"), vec![d.qd, w]);
        let ffn_norm = add(format!("layer{l}.ffn.norm.gamma"), vec![w]);
        let w1 = add(format!("layer{l}.ffn.w_1"), vec![w, 2 * f]);
        let w2 = add(format!("layer{l}.ffn.w_2"), vec![f, w]);
        real_layers.push(RealLayerOffsets { attention_norm, wqkv, q_norm, k_norm, wo, ffn_norm, w1, w2 });
    }
    let real_final_gamma = add("final_norm.gamma".into(), vec![w]);
    // Tied: no head matrix and no bias (Qwen3 has none); `head` is the embedding.
    let (head, head_bias) = if c.tied_head { (embedding_re, usize::MAX) } else { (add("head".into(), vec![w, c.vocab_size]), add("head_bias".into(), vec![c.vocab_size])) };
    Layout {
        segments,
        total,
        embedding_re,
        embedding_im,
        input_norm: Default::default(),
        layers: Vec::new(),
        final_norm: None,
        ctl: 0,
        head,
        head_bias,
        real_layers,
        real_final_gamma,
        groups: None,
        torus: None,
    }
}

/// GPT-2 style: embedding and weights uniform with std 0.02, the residual output projections (Wo, W2) scaled by
/// 1 / sqrt(2 layers), norm gammas 1, biases 0.
pub(super) fn real_initial_parameters(c: &EngineConfig, layout: &Layout, seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; layout.total];
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let limit = 0.02 * 3f64.sqrt();
    let output_scale = 1.0 / (2.0 * c.layers as f64).sqrt();
    let mut fill = |p: &mut [f32], scale: f64| p.iter_mut().for_each(|v| *v = (rng.random_range(-limit..limit) * scale) as f32);
    for s in &layout.segments {
        let range = s.offset..s.offset + s.len();
        if s.name.ends_with("gamma") {
            p[range].fill(1.0);
        } else if s.name == "head_bias" {
        } else if s.name.ends_with(".wo") || s.name.ends_with(".w_2") {
            fill(&mut p[range], output_scale);
        } else {
            fill(&mut p[range], 1.0);
        }
    }
    p
}

struct RealLayerActivations<B: Backend> {
    input: B::Buf,
    h1: B::Buf,
    stats1: B::Buf,
    /// Q and K before the norm and the rotation, their norm statistics (with `qk_norm`), after the rotation; V.
    q_raw: B::Buf,
    q_stats: B::Buf,
    q: B::Buf,
    k_raw: B::Buf,
    k_stats: B::Buf,
    k: B::Buf,
    v: B::Buf,
    probs: B::Buf,
    att: B::Buf,
    mid: B::Buf,
    h2: B::Buf,
    stats2: B::Buf,
    u: B::Buf,
    g: B::Buf,
}

pub(crate) struct RealWorkspace<B: Backend> {
    rows: usize,
    batch: usize,
    /// Forward only (teacher of a distillation): one set of layer buffers reused by every layer, no gradients.
    inference: bool,
    layers: Vec<RealLayerActivations<B>>,
    final_x: B::Buf,
    xn: B::Buf,
    stats_f: B::Buf,
    logits: B::Buf,
    /// Scratch: attention / feed-forward output (W), normed Q / K before the rotation.
    out: B::Buf,
    q_tmp: B::Buf,
    k_tmp: B::Buf,
    d_xn: B::Buf,
    dx: B::Buf,
    dtmp: B::Buf,
    d_out: B::Buf,
    d_g: B::Buf,
    d_u: B::Buf,
    d_att: B::Buf,
    d_probs: B::Buf,
    d_q: B::Buf,
    d_k: B::Buf,
    d_v: B::Buf,
    d_q_raw: B::Buf,
    d_k_raw: B::Buf,
}

impl<B: Backend> Model<B> {
    fn real_workspace(&mut self, batch: usize) -> RealWorkspace<B> {
        self.real_workspace_for(batch, false)
    }

    fn real_workspace_for(&mut self, batch: usize, inference: bool) -> RealWorkspace<B> {
        let rows = batch * self.config.seq_len;
        if let Some(ws) = self.real_ws.take() {
            // The attention probabilities depend on the sequence length, not only on the rows.
            if ws.rows == rows && ws.batch == batch && ws.inference == inference {
                return ws;
            }
        }
        // Free the old buffers before allocating the new ones (large models).
        self.real_ws = None;
        let b = &self.backend;
        let c = &self.config;
        let d = Dims::new(c);
        let (w, f, t) = (c.width, c.ffn_hidden, c.seq_len);
        let z = |len: usize| b.zeros(len.max(1));
        let norm = c.qk_norm;
        // Gradient buffers only for training.
        let g = |len: usize| if inference { b.zeros(1) } else { z(len) };
        let layers = (0..if inference { 1 } else { c.layers })
            .map(|_| RealLayerActivations {
                input: z(rows * w),
                h1: z(rows * w),
                stats1: z(rows),
                q_raw: z(if norm { rows * d.qd } else { 1 }),
                q_stats: z(if norm { rows * d.heads } else { 1 }),
                q: z(rows * d.qd),
                k_raw: z(if norm { rows * d.kvd } else { 1 }),
                k_stats: z(if norm { rows * d.kv } else { 1 }),
                k: z(rows * d.kvd),
                v: z(rows * d.kvd),
                probs: z(batch * d.heads * t * t),
                att: z(rows * d.qd),
                mid: z(rows * w),
                h2: z(rows * w),
                stats2: z(rows),
                u: z(rows * 2 * f),
                g: z(rows * f),
            })
            .collect();
        RealWorkspace {
            rows,
            batch,
            inference,
            layers,
            final_x: z(rows * w),
            xn: z(rows * w),
            stats_f: z(rows),
            logits: z(HEAD_CHUNK.min(rows) * c.vocab_size),
            out: z(rows * w),
            q_tmp: z(rows * d.qd),
            k_tmp: z(rows * d.kvd),
            d_xn: g(rows * w),
            dx: g(rows * w),
            dtmp: g(rows * w),
            d_out: g(rows * w),
            d_g: g(rows * f),
            d_u: g(rows * 2 * f),
            d_att: g(rows * d.qd),
            d_probs: g(batch * d.heads * t * t),
            d_q: g(rows * d.qd),
            d_k: g(rows * d.kvd),
            d_v: g(rows * d.kvd),
            d_q_raw: g(rows * d.qd),
            d_k_raw: g(rows * d.kvd),
        }
    }

    /// Token ids for the embedding kernels: doubled with a tied (vocab x W) table, see the module documentation.
    fn real_embedding_ids(&self, inputs: &[u32]) -> B::Ids {
        if self.config.tied_head {
            self.backend.upload_ids(&inputs.iter().map(|&id| 2 * id).collect::<Vec<u32>>())
        } else {
            self.backend.upload_ids(inputs)
        }
    }

    fn real_forward(&self, ws: &mut RealWorkspace<B>, ids: &B::Ids) {
        let (b, c, l) = (&self.backend, &self.config, &self.layout);
        let d = Dims::new(c);
        let (rows, batch, w, f, t) = (ws.rows, ws.batch, c.width, c.ffn_hidden, c.seq_len);
        let (hd, qd, kvd, n) = (d.hd, d.qd, d.kvd, d.qkv());
        let rope = c.rope();
        let scale = 1.0 / ((hd as f64).sqrt() + 1e-12) as f32;
        b.embed(&self.params, l.embedding_re, l.embedding_im, ids, 0, rows, w / 2, &mut ws.layers[0].input);
        let shared = ws.layers.len() == 1 && c.layers > 1;
        for i in 0..c.layers {
            let lo = l.real_layers[i];
            let a = &mut ws.layers[if shared { 0 } else { i }];
            b.rms_norm(&a.input, rows, w, RMS_EPSILON, &self.params, lo.attention_norm, &mut a.h1, &mut a.stats1);
            // Q, K and V from the column blocks of Wqkv; norm per head, then rotation.
            let (q_pre, k_pre) = if c.qk_norm { (&mut a.q_raw, &mut a.k_raw) } else { (&mut ws.q_tmp, &mut ws.k_tmp) };
            b.gemm(&Gemm::new(rows, qd, w, false, false).ld(w, n, qd).offsets(0, lo.wqkv, 0), &a.h1, &self.params, q_pre);
            b.gemm(&Gemm::new(rows, kvd, w, false, false).ld(w, n, kvd).offsets(0, lo.wqkv + qd, 0), &a.h1, &self.params, k_pre);
            b.gemm(&Gemm::new(rows, kvd, w, false, false).ld(w, n, kvd).offsets(0, lo.wqkv + qd + kvd, 0), &a.h1, &self.params, &mut a.v);
            if let (Some(qn), Some(kn)) = (lo.q_norm, lo.k_norm) {
                b.rms_norm(&a.q_raw, rows * d.heads, hd, RMS_EPSILON, &self.params, qn, &mut ws.q_tmp, &mut a.q_stats);
                b.rms_norm(&a.k_raw, rows * d.kv, hd, RMS_EPSILON, &self.params, kn, &mut ws.k_tmp, &mut a.k_stats);
            }
            b.rope_rows(&ws.q_tmp, qd, 0, rows, t, d.heads, hd, rope, 1.0, &mut a.q, qd, 0);
            b.rope_rows(&ws.k_tmp, kvd, 0, rows, t, d.kv, hd, rope, 1.0, &mut a.k, kvd, 0);
            for s in 0..batch {
                for &(h0, j, count, kv_stride) in &d.groups() {
                    let g = Gemm::new(t, t, hd, false, true).ld(qd, kvd, t).offsets(s * t * qd + h0 * hd, s * t * kvd + j * hd, (s * d.heads + h0) * t * t).batched(count, hd, kv_stride, t * t).alpha(scale);
                    b.gemm(&g, &a.q, &a.k, &mut a.probs);
                }
            }
            b.softmax_window(&mut a.probs, batch * d.heads, t, c.window);
            for s in 0..batch {
                for &(h0, j, count, kv_stride) in &d.groups() {
                    let g = Gemm::new(t, hd, t, false, false).ld(t, kvd, qd).offsets((s * d.heads + h0) * t * t, s * t * kvd + j * hd, s * t * qd + h0 * hd).batched(count, t * t, kv_stride, hd);
                    b.gemm(&g, &a.probs, &a.v, &mut a.att);
                }
            }
            b.gemm(&Gemm::new(rows, w, qd, false, false).offsets(0, lo.wo, 0), &a.att, &self.params, &mut ws.out);
            b.copy(&a.input, 0, &mut a.mid, 0, rows * w);
            b.axpy(1.0, &ws.out, &mut a.mid, rows * w);
            b.rms_norm(&a.mid, rows, w, RMS_EPSILON, &self.params, lo.ffn_norm, &mut a.h2, &mut a.stats2);
            b.gemm(&Gemm::new(rows, 2 * f, w, false, false).offsets(0, lo.w1, 0), &a.h2, &self.params, &mut a.u);
            b.swiglu(&a.u, rows, f, &mut a.g);
            b.gemm(&Gemm::new(rows, w, f, false, false).offsets(0, lo.w2, 0), &a.g, &self.params, &mut ws.out);
            if shared {
                // One set of buffers: the layer output goes through final_x into the input of the same buffers.
                b.copy(&a.mid, 0, &mut ws.final_x, 0, rows * w);
                b.axpy(1.0, &ws.out, &mut ws.final_x, rows * w);
                if i + 1 < c.layers {
                    b.copy(&ws.final_x, 0, &mut ws.layers[0].input, 0, rows * w);
                }
                continue;
            }
            let (head, tail) = ws.layers.split_at_mut(i + 1);
            let next = if i + 1 < c.layers { &mut tail[0].input } else { &mut ws.final_x };
            b.copy(&head[i].mid, 0, next, 0, rows * w);
            b.axpy(1.0, &ws.out, next, rows * w);
        }
        b.rms_norm(&ws.final_x, rows, w, RMS_EPSILON, &self.params, l.real_final_gamma, &mut ws.xn, &mut ws.stats_f);
    }

    /// Logits of `len` rows of `xn` from `start` into `ws.logits`.
    fn real_logits(&self, ws: &mut RealWorkspace<B>, start: usize, len: usize) {
        let (l, b) = (&self.layout, &self.backend);
        let (w, v) = (self.config.width, self.config.vocab_size);
        if self.config.tied_head {
            b.gemm(&Gemm::new(len, v, w, false, true).ld(w, w, v).offsets(start * w, l.head, 0), &ws.xn, &self.params, &mut ws.logits);
        } else {
            b.gemm(&Gemm::new(len, v, w, false, false).offsets(start * w, l.head, 0), &ws.xn, &self.params, &mut ws.logits);
            b.add_row_vector(&mut ws.logits, len, v, &self.params, l.head_bias);
        }
    }

    /// Head and loss in chunks; with `backward`, the head gradients and `d_xn`.
    fn real_head(&mut self, ws: &mut RealWorkspace<B>, targets: &B::Ids, backward: bool, grad_scale: f32, counted: usize) -> f64 {
        let (rows, w, v) = (ws.rows, self.config.width, self.config.vocab_size);
        let chunk = HEAD_CHUNK.min(rows);
        let scale = grad_scale / counted as f32;
        let mut loss = 0.0;
        for start in (0..rows).step_by(chunk) {
            let len = chunk.min(rows - start);
            self.real_logits(ws, start, len);
            let (l, b) = (&self.layout, &self.backend);
            loss += b.cross_entropy(&mut ws.logits, len, v, targets, start, scale);
            if backward {
                if self.config.tied_head {
                    // logits = xn E^T: dE += dlogits^T xn, d_xn = dlogits E.
                    b.gemm(&Gemm::new(v, w, len, true, false).ld(v, w, w).offsets(0, start * w, l.head).accumulate(), &ws.logits, &ws.xn, &mut self.grads);
                    b.gemm(&Gemm::new(len, w, v, false, false).ld(v, w, w).offsets(0, l.head, start * w), &ws.logits, &self.params, &mut ws.d_xn);
                } else {
                    b.column_sums(&ws.logits, len, v, &mut self.grads, l.head_bias);
                    b.gemm(&Gemm::new(w, v, len, true, false).ld(w, v, v).offsets(start * w, 0, l.head).accumulate(), &ws.xn, &ws.logits, &mut self.grads);
                    b.gemm(&Gemm::new(len, w, v, false, true).ld(v, v, w).offsets(0, l.head, start * w), &ws.logits, &self.params, &mut ws.d_xn);
                }
            }
        }
        loss / counted as f64
    }

    fn real_backward(&mut self, ws: &mut RealWorkspace<B>, ids: &B::Ids) {
        let c = self.config.clone();
        let d = Dims::new(&c);
        let (rows, batch, w, f, t) = (ws.rows, ws.batch, c.width, c.ffn_hidden, c.seq_len);
        let (hd, qd, kvd, n) = (d.hd, d.qd, d.kvd, d.qkv());
        let group = d.heads / d.kv;
        let rope = c.rope();
        let scale = 1.0 / ((hd as f64).sqrt() + 1e-12) as f32;
        let b = &self.backend;
        let l = &self.layout;
        b.rms_norm_backward(&ws.final_x, &ws.stats_f, &ws.d_xn, rows, w, &self.params, l.real_final_gamma, &mut ws.dx, &mut self.grads, l.real_final_gamma);
        for i in (0..c.layers).rev() {
            let lo = l.real_layers[i];
            let a = &ws.layers[i];
            // Feed-forward: next = mid + g W2, g = swiglu(h2 W1).
            b.gemm(&Gemm::new(f, w, rows, true, false).offsets(0, 0, lo.w2).accumulate(), &a.g, &ws.dx, &mut self.grads);
            b.gemm(&Gemm::new(rows, f, w, false, true).offsets(0, lo.w2, 0), &ws.dx, &self.params, &mut ws.d_g);
            b.swiglu_backward(&a.u, &ws.d_g, rows, f, &mut ws.d_u);
            b.gemm(&Gemm::new(w, 2 * f, rows, true, false).offsets(0, 0, lo.w1).accumulate(), &a.h2, &ws.d_u, &mut self.grads);
            b.gemm(&Gemm::new(rows, w, 2 * f, false, true).offsets(0, lo.w1, 0), &ws.d_u, &self.params, &mut ws.dtmp);
            b.rms_norm_backward(&a.mid, &a.stats2, &ws.dtmp, rows, w, &self.params, lo.ffn_norm, &mut ws.d_out, &mut self.grads, lo.ffn_norm);
            b.axpy(1.0, &ws.d_out, &mut ws.dx, rows * w);
            // Attention: mid = input + att Wo.
            b.gemm(&Gemm::new(qd, w, rows, true, false).offsets(0, 0, lo.wo).accumulate(), &a.att, &ws.dx, &mut self.grads);
            b.gemm(&Gemm::new(rows, qd, w, false, true).offsets(0, lo.wo, 0), &ws.dx, &self.params, &mut ws.d_att);
            b.fill(&mut ws.d_v, 0, rows * kvd, 0.0);
            b.fill(&mut ws.d_k, 0, rows * kvd, 0.0);
            for s in 0..batch {
                for &(h0, j, count, kv_stride) in &d.groups() {
                    let g = Gemm::new(t, t, hd, false, true).ld(qd, kvd, t).offsets(s * t * qd + h0 * hd, s * t * kvd + j * hd, (s * d.heads + h0) * t * t).batched(count, hd, kv_stride, t * t);
                    b.gemm(&g, &ws.d_att, &a.v, &mut ws.d_probs);
                }
                // dV_j += P_h^T dAtt_h over the query heads of key/value head j (one call per head when grouped).
                for h in 0..d.heads {
                    if group == 1 && h > 0 {
                        break;
                    }
                    let (count, j) = if group == 1 { (d.heads, 0) } else { (1, h / group) };
                    let g = Gemm::new(t, hd, t, true, false).ld(t, qd, kvd).offsets((s * d.heads + h) * t * t, s * t * qd + h * hd, s * t * kvd + j * hd).batched(count, t * t, hd, hd).accumulate();
                    b.gemm(&g, &a.probs, &ws.d_att, &mut ws.d_v);
                }
            }
            b.softmax_window_backward(&a.probs, &mut ws.d_probs, batch * d.heads, t);
            for s in 0..batch {
                for &(h0, j, count, kv_stride) in &d.groups() {
                    let g = Gemm::new(t, hd, t, false, false).ld(t, kvd, qd).offsets((s * d.heads + h0) * t * t, s * t * kvd + j * hd, s * t * qd + h0 * hd).batched(count, t * t, kv_stride, hd).alpha(scale);
                    b.gemm(&g, &ws.d_probs, &a.k, &mut ws.d_q);
                }
                for h in 0..d.heads {
                    if group == 1 && h > 0 {
                        break;
                    }
                    let (count, j) = if group == 1 { (d.heads, 0) } else { (1, h / group) };
                    let g = Gemm::new(t, hd, t, true, false).ld(t, qd, kvd).offsets((s * d.heads + h) * t * t, s * t * qd + h * hd, s * t * kvd + j * hd).batched(count, t * t, hd, hd).alpha(scale).accumulate();
                    b.gemm(&g, &ws.d_probs, &a.q, &mut ws.d_k);
                }
            }
            // Undo the rotation, then the per-head norms.
            if let (Some(qn), Some(kn)) = (lo.q_norm, lo.k_norm) {
                b.rope_rows(&ws.d_q, qd, 0, rows, t, d.heads, hd, rope, -1.0, &mut ws.q_tmp, qd, 0);
                b.rope_rows(&ws.d_k, kvd, 0, rows, t, d.kv, hd, rope, -1.0, &mut ws.k_tmp, kvd, 0);
                b.rms_norm_backward(&a.q_raw, &a.q_stats, &ws.q_tmp, rows * d.heads, hd, &self.params, qn, &mut ws.d_q_raw, &mut self.grads, qn);
                b.rms_norm_backward(&a.k_raw, &a.k_stats, &ws.k_tmp, rows * d.kv, hd, &self.params, kn, &mut ws.d_k_raw, &mut self.grads, kn);
            } else {
                b.rope_rows(&ws.d_q, qd, 0, rows, t, d.heads, hd, rope, -1.0, &mut ws.d_q_raw, qd, 0);
                b.rope_rows(&ws.d_k, kvd, 0, rows, t, d.kv, hd, rope, -1.0, &mut ws.d_k_raw, kvd, 0);
            }
            let parts: [(&B::Buf, usize, usize); 3] = [(&ws.d_q_raw, 0, qd), (&ws.d_k_raw, qd, kvd), (&ws.d_v, qd + kvd, kvd)];
            for (k, &(dp, col, width)) in parts.iter().enumerate() {
                b.gemm(&Gemm::new(w, width, rows, true, false).ld(w, width, n).offsets(0, 0, lo.wqkv + col).accumulate(), &a.h1, dp, &mut self.grads);
                let g = Gemm::new(rows, w, width, false, true).ld(width, n, w).offsets(0, lo.wqkv + col, 0);
                b.gemm(&if k == 0 { g } else { g.accumulate() }, dp, &self.params, &mut ws.dtmp);
            }
            b.rms_norm_backward(&a.input, &a.stats1, &ws.dtmp, rows, w, &self.params, lo.attention_norm, &mut ws.d_out, &mut self.grads, lo.attention_norm);
            b.axpy(1.0, &ws.d_out, &mut ws.dx, rows * w);
        }
        b.embed_backward(&ws.dx, ids, 0, rows, w / 2, &mut self.grads, l.embedding_re, l.embedding_im);
    }

    pub(super) fn real_forward_backward(&mut self, inputs: &[u32], targets: &[u32], backward: bool, grad_scale: f32, counted: usize) -> f64 {
        debug_assert!(targets.iter().any(|&t| t != IGNORE_TARGET));
        let batch = inputs.len() / self.config.seq_len;
        let ids = self.real_embedding_ids(inputs);
        let target_ids = self.backend.upload_ids(targets);
        let mut ws = self.real_workspace(batch);
        self.real_forward(&mut ws, &ids);
        let loss = self.real_head(&mut ws, &target_ids, backward, grad_scale, counted);
        if backward {
            self.real_backward(&mut ws, &ids);
        }
        self.real_ws = Some(ws);
        loss
    }

    pub(super) fn real_forward_hidden(&mut self, inputs: &[u32]) -> Vec<f32> {
        let ids = self.real_embedding_ids(inputs);
        let mut ws = self.real_workspace(inputs.len() / self.config.seq_len);
        self.real_forward(&mut ws, &ids);
        let mut hidden = self.backend.download(&ws.xn);
        hidden.truncate(ws.rows * self.config.width);
        self.real_ws = Some(ws);
        hidden
    }

    pub(super) fn real_backward_hidden(&mut self, inputs: &[u32], d_hidden: &[f32]) {
        let mut ws = self.real_ws.take().expect("backward_hidden needs a forward_hidden first");
        assert_eq!(d_hidden.len(), ws.rows * self.config.width, "d_hidden must have the shape of the hidden states");
        let ids = self.real_embedding_ids(inputs);
        ws.d_xn = self.backend.upload(d_hidden);
        self.real_backward(&mut ws, &ids);
        self.real_ws = Some(ws);
    }

    /// Teacher of a distillation: forward pass of `inputs` (batch x seq_len ids) without gradients and with one set
    /// of layer buffers; then `teacher_logits` gives the logits of row chunks.
    pub fn teacher_forward(&mut self, inputs: &[u32]) {
        assert!(self.config.real, "the teacher must be a real (imported Qwen3) model");
        let ids = self.real_embedding_ids(inputs);
        let mut ws = self.real_workspace_for(inputs.len() / self.config.seq_len, true);
        self.real_forward(&mut ws, &ids);
        self.real_ws = Some(ws);
    }

    /// Logits of rows `start .. start + len` (len <= HEAD_CHUNK) of the last `teacher_forward`.
    pub fn teacher_logits(&mut self, start: usize, len: usize) -> &B::Buf {
        let mut ws = self.real_ws.take().expect("teacher_logits needs a teacher_forward first");
        self.real_logits(&mut ws, start, len);
        self.real_ws = Some(ws);
        &self.real_ws.as_ref().unwrap().logits
    }

    /// `ids` has `t` (<= seq_len) tokens; the logits at `position`.
    pub(super) fn real_next_token_logits(&mut self, ids: &[u32], t: usize, position: usize) -> Vec<f32> {
        let full = self.config.seq_len;
        self.config.seq_len = t;
        let inputs = self.real_embedding_ids(ids);
        let mut ws = self.real_workspace(1);
        self.real_forward(&mut ws, &inputs);
        self.config.seq_len = full;
        self.real_logits(&mut ws, position, 1);
        let mut logits = self.backend.download(&ws.logits);
        logits.truncate(self.config.vocab_size);
        self.real_ws = Some(ws);
        logits
    }
}
