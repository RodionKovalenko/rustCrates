//! Incremental decoding on the CPU: one generated token costs one row through every layer instead of a forward pass
//! over the whole context. Per layer the cache holds what the next row needs from the earlier ones:
//!   attention   the rotated keys and the values of the last `window + 1` positions (the band of the softmax),
//!   wavelet     the last (taps - 1) 2^(scales - 1) + 1 rows of [v | g] (the reach of the filters),
//!   Bayes       the state S (hd x hd complex) per head.
//! `decode_prefill` builds the cache from one forward pass over the prompt; `decode_step` adds one token. Both give
//! the same logits as `next_token_logits` on the same context (tested), as long as the context fits in `seq_len`.

use super::super::backend::Backend;
use super::super::cpu::{bayes_decay, bayes_features, bayes_step, delta_step, pyramid_build_block, pyramid_query, pyramid_vh, scale_sum, CpuBackend};
use super::{ComplexWeight, EngineConfig, Model, NORM_EPSILON, WAVELET_SCALES, WAVELET_TAPS};
use rayon::prelude::*;
use std::collections::HashMap;

/// Rows of [v | g] the wavelet mixer of the next position reads (the current one included).
const WAVELET_REACH: usize = (WAVELET_TAPS - 1) * (1 << (WAVELET_SCALES - 1)) + 1;

/// What the next generated token needs from the earlier positions of every layer.
pub struct DecodeCache {
    /// Position of the next token (= number of tokens seen).
    pub position: usize,
    layers: Vec<LayerCache>,
}

#[derive(Default)]
struct LayerCache {
    /// Rotated keys, head-planar rows of 2w ([re hd | im hd] per head), the last window + 1 positions.
    keys: Vec<f32>,
    /// Values, rows of 2w ([re w | im w]), the same positions.
    values: Vec<f32>,
    /// Rows of [v | g] (4w) of the wavelet mixer.
    history: Vec<f32>,
    /// Bayes state per head (hd x hd), and the decay per head.
    states: Vec<Vec<(f32, f32)>>,
    decay: Vec<Vec<(f32, f32)>>,
    /// Pyramid attention: every position so far (laid out for the full seq_len, as one sequence of the forward pass).
    pyramid: Option<PyramidCache>,
}

/// Rotated keys (2w), qkv rows (6w), level-0 values (2w) of all positions and the key / value pyramids (levels >= 1).
struct PyramidCache {
    kh: Vec<f32>,
    qkv: Vec<f32>,
    vh: Vec<f32>,
    pk: Vec<f32>,
    pv: Vec<f32>,
}

impl PyramidCache {
    fn new(seq_len: usize, w: usize) -> Self {
        let z = |n: usize| vec![0.0f32; seq_len * n];
        Self { kh: z(2 * w), qkv: z(6 * w), vh: z(2 * w), pk: z(2 * w), pv: z(2 * w) }
    }

    /// Stores position t (rotated key, qkv row) and builds every pyramid block that ends at t.
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, t: usize, key: &[f32], qkv: &[f32], seq_len: usize, heads: usize, hd: usize, params: &[f32], gate: Option<usize>) {
        let w = heads * hd;
        self.kh[t * 2 * w..(t + 1) * 2 * w].copy_from_slice(key);
        self.qkv[t * 6 * w..(t + 1) * 6 * w].copy_from_slice(qkv);
        self.vh[t * 2 * w..(t + 1) * 2 * w].copy_from_slice(&pyramid_vh(qkv, 1, heads, hd));
        let mut level = 1;
        while (t + 1) % (1 << level) == 0 && seq_len >> level > 0 {
            let b = (t + 1) / (1 << level) - 1;
            pyramid_build_block(&self.kh, &self.qkv, &mut self.pk, &mut self.pv, seq_len, 0, heads, hd, params, gate, level, b);
            level += 1;
        }
    }
}

impl EngineConfig {
    /// Why the cached decoding does not support this architecture (None: it does).
    pub fn decode_unsupported(&self) -> Option<&'static str> {
        if self.real {
            Some("real model")
        } else if !self.complex_values || !self.standard_residual {
            Some("needs complex values and plain residuals")
        } else if self.hedgehog || self.qk_norm || self.value_phase || !self.hermitian_scores {
            Some("attention variant without a cached path (hedgehog, qk norm, value phase or ComplexToLinear scores)")
        } else if self.selective_mixer {
            Some("selective wavelet mixer")
        } else if self.bayes_variant != super::BayesVariant::Sum {
            Some("selective / Kalman Bayes layers")
        } else {
            None
        }
    }
}

/// Keeps the last `rows` rows of width `width` of a row buffer (drops the older ones in batches).
fn keep_last(buf: &mut Vec<f32>, rows: usize, width: usize) {
    let n = buf.len() / width;
    if n > 2 * rows {
        buf.drain(..(n - rows) * width);
    }
}

/// y = x W for one planar complex row x = [re k | im k] and the complex weight W (k x n, re and im segments of
/// `params`): y = [xr Wr - xi Wi | xr Wi + xi Wr]. Reads W once (the block matrix of the training path holds it twice).
fn complex_gemv(params: &[f32], quantized: Option<&QuantizedWeights>, cw: &ComplexWeight, x: &[f32]) -> Vec<f32> {
    if let Some(q) = quantized.and_then(|q| q.weights.get(&cw.re)) {
        return q.gemv(x);
    }
    let (k, n) = (cw.k, cw.n);
    let (wr, wi) = (&params[cw.re..cw.re + k * n], &params[cw.im..cw.im + k * n]);
    let (xr, xi) = x[..2 * k].split_at(k);
    // Rows of W in contiguous ranges per task (streams W linearly), partial outputs summed at the end.
    let tasks = (rayon::current_num_threads() * 2).min(k).max(1);
    let per = k.div_ceil(tasks);
    (0..k.div_ceil(per))
        .into_par_iter()
        .map(|task| {
            let mut part = vec![0.0f32; 2 * n];
            let (re, im) = part.split_at_mut(n);
            for r in task * per..((task + 1) * per).min(k) {
                let (a, c) = (xr[r], xi[r]);
                let (rr, ri) = (&wr[r * n..(r + 1) * n], &wi[r * n..(r + 1) * n]);
                for j in 0..n {
                    re[j] += a * rr[j] - c * ri[j];
                    im[j] += a * ri[j] + c * rr[j];
                }
            }
            part
        })
        .reduce(|| vec![0.0f32; 2 * n], |mut acc, part| {
            acc.iter_mut().zip(&part).for_each(|(a, p)| *a += p);
            acc
        })
}

fn last_rows(buf: &[f32], rows: usize, width: usize) -> &[f32] {
    let n = buf.len() / width;
    &buf[n.saturating_sub(rows) * width..]
}

impl Model<CpuBackend> {
    /// Cache and logits of the token after `prompt` (at most `seq_len` tokens), from one forward pass.
    pub fn decode_prefill(&mut self, prompt: &[u32]) -> (DecodeCache, Vec<f32>) {
        if let Some(why) = self.config.decode_unsupported() {
            panic!("cached decoding does not support this architecture: {why}");
        }
        let n = prompt.len();
        assert!(n > 0 && n <= self.config.seq_len, "the prompt must have 1 to seq_len tokens");
        self.prepare_decode_weights();
        let full = self.config.seq_len;
        let (w, heads, hd) = (self.config.width, self.config.heads, self.config.head_dim());
        self.config.seq_len = n;
        self.workspace = None;
        let mut ws = self.workspace(1);
        let ids = prompt.to_vec();
        self.forward(&mut ws, &ids);
        self.config.seq_len = full;
        let c = &self.config;
        let mut layers = Vec::with_capacity(c.layers);
        for (i, a) in ws.layers.iter().enumerate() {
            let lo = &self.layout.layers[i];
            let mut cache = LayerCache::default();
            if lo.pyramid_bias.is_some() {
                let mut pc = PyramidCache::new(full, w);
                for r in 0..n {
                    pc.push(r, &a.kh[r * 2 * w..(r + 1) * 2 * w], &a.qkv[r * 6 * w..(r + 1) * 6 * w], full, heads, hd, &self.params, lo.pyramid_gate);
                }
                cache.pyramid = Some(pc);
            } else if lo.wqkv.is_some() {
                let first = n.saturating_sub(c.window + 1);
                cache.keys = a.kh[first * 2 * w..n * 2 * w].to_vec();
                for r in first..n {
                    let row = &a.qkv[r * 6 * w..(r + 1) * 6 * w];
                    cache.values.extend_from_slice(&row[2 * w..3 * w]);
                    cache.values.extend_from_slice(&row[5 * w..6 * w]);
                }
            }
            if lo.mixer.is_some() {
                cache.history = a.vg[n.saturating_sub(WAVELET_REACH) * 4 * w..n * 4 * w].to_vec();
            }
            if let Some(bo) = lo.bayes {
                for h in 0..heads {
                    let lam = bayes_decay(&self.params, bo.decay, w, h, hd);
                    let mut st = vec![(0.0f32, 0.0f32); hd * hd];
                    for r in 0..n {
                        Self::bayes_update(c.bayes_delta, &mut st, &lam, &a.theta, &a.vg, r, w, h, hd);
                    }
                    cache.states.push(st);
                    cache.decay.push(lam);
                }
            }
            layers.push(cache);
        }
        let x = if self.layout.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let (mut logits_buf, mut real) = (vec![0.0f32; c.vocab_size], vec![0.0f32; w]);
        let logits = self.row_logits(x, n - 1, &mut logits_buf, &mut real);
        self.workspace = None;
        (DecodeCache { position: n, layers }, logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn bayes_update(delta: bool, st: &mut [(f32, f32)], lam: &[(f32, f32)], theta: &[f32], vg: &[f32], r: usize, w: usize, h: usize, hd: usize) {
        if delta {
            delta_step(st, lam, theta, vg, r, 4 * w, w, h, hd);
        } else {
            let (_, fk) = bayes_features(theta, r, 4 * w, w, h, hd);
            bayes_step(st, lam, &fk, vg, r, 4 * w, w, h, hd);
        }
    }

    /// Adds token `id` at position `cache.position` and returns the logits of the token after it.
    pub fn decode_step(&self, cache: &mut DecodeCache, id: u32) -> Vec<f32> {
        let (b, c, l, p) = (&self.backend, &self.config, &self.layout, &self.params);
        let qw = self.decode_weights.as_deref();
        let (w, heads, hd, hf) = (c.width, c.heads, c.head_dim(), c.ffn_hidden);
        let t = cache.position;
        assert!(t < c.seq_len, "the cache is full (seq_len {}): prefill again with a shorter context", c.seq_len);
        let mut stats = vec![0.0f32; 3];
        let row = |n: usize| vec![0.0f32; n];
        let mut embedded = row(2 * w);
        b.embed(p, l.embedding_re, l.embedding_im, &vec![id], 0, 1, w, &mut embedded);
        let mut input = row(2 * w);
        b.layer_norm(&embedded, 1, w, NORM_EPSILON, !c.rms_norm, p, l.input_norm.gamma, l.input_norm.beta, &mut input, &mut stats);
        let rope = c.rope();
        let scale = 1.0 / ((2.0 * hd as f64).sqrt() + 1e-12) as f32;
        for (i, lc) in cache.layers.iter_mut().enumerate() {
            let lo = &l.layers[i];
            let mut h1 = row(2 * w);
            b.layer_norm(&input, 1, w, NORM_EPSILON, !c.rms_norm, p, lo.attention_norm.gamma, lo.attention_norm.beta, &mut h1, &mut stats);
            let mut mid = input.clone();
            if let Some(wqkv) = &lo.wqkv {
                let qkv = complex_gemv(p, qw, wqkv, &h1);
                // RoPE of q (columns 0 / 3w) and k (w / 4w) into head-planar rows, as rope_to_heads.
                let (mut q, mut k) = (row(2 * w), row(2 * w));
                for h in 0..heads {
                    for j in 0..hd / 2 {
                        let a = rope.angle(t, j, hd);
                        let (cos, sin) = (a.cos(), a.sin());
                        for (out, re_off, im_off) in [(&mut q, 0, 3 * w), (&mut k, w, 4 * w)] {
                            for (part, off) in [(0, re_off), (1, im_off)] {
                                let (e, o) = (qkv[off + h * hd + 2 * j], qkv[off + h * hd + 2 * j + 1]);
                                let base = h * 2 * hd + part * hd + 2 * j;
                                out[base] = e * cos - o * sin;
                                out[base + 1] = e * sin + o * cos;
                            }
                        }
                    }
                }
                let mut att = row(2 * w);
                if let (Some(pc), Some(bias)) = (lc.pyramid.as_mut(), lo.pyramid_bias) {
                    pc.push(t, &k, &qkv, c.seq_len, heads, hd, p, lo.pyramid_gate);
                    let mut lse = row(heads);
                    let ext = super::super::backend::PyramidExt { correction: lo.pyramid_corr, ..c.pyramid_ext() };
                    pyramid_query(&pc.kh, &pc.vh, &pc.pk, &pc.pv, c.seq_len, 0, t, &q, heads, hd, c.window, c.pyramid_blocks, p, bias, scale, ext, &mut att, &mut lse);
                } else {
                    lc.keys.extend_from_slice(&k);
                    lc.values.extend_from_slice(&qkv[2 * w..3 * w]);
                    lc.values.extend_from_slice(&qkv[5 * w..6 * w]);
                    keep_last(&mut lc.keys, c.window + 1, 2 * w);
                    keep_last(&mut lc.values, c.window + 1, 2 * w);
                    let (keys, values) = (last_rows(&lc.keys, c.window + 1, 2 * w), last_rows(&lc.values, c.window + 1, 2 * w));
                    let n = keys.len() / (2 * w);
                    let mut scores = vec![0.0f32; n];
                    for h in 0..heads {
                        let qh = &q[h * 2 * hd..(h + 1) * 2 * hd];
                        for (s, score) in scores.iter_mut().enumerate() {
                            let kh = &keys[s * 2 * w + h * 2 * hd..s * 2 * w + (h + 1) * 2 * hd];
                            *score = scale * qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
                        }
                        let max = scores.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                        let mut sum = 0.0f32;
                        scores.iter_mut().for_each(|v| {
                            *v = (*v - max).exp();
                            sum += *v;
                        });
                        for (s, &weight) in scores.iter().enumerate() {
                            let pw = weight / sum;
                            let vr = &values[s * 2 * w..(s + 1) * 2 * w];
                            for d in 0..hd {
                                att[h * hd + d] += pw * vr[h * hd + d];
                                att[w + h * hd + d] += pw * vr[w + h * hd + d];
                            }
                        }
                    }
                }
                let att_o = if let Some(wo) = &lo.wo {
                    complex_gemv(p, qw, wo, &att)
                } else {
                    att
                };
                mid.iter_mut().zip(&att_o).for_each(|(m, a)| *m += a);
            }
            if let Some(m) = &lo.mixer {
                let vg = complex_gemv(p, qw, &m.wvg, &h1);
                lc.history.extend_from_slice(&vg);
                keep_last(&mut lc.history, WAVELET_REACH, 4 * w);
                let r = lc.history.len() / (4 * w) - 1;
                let mut cg = vg;
                cg[..w].iter_mut().for_each(|v| *v = 0.0);
                cg[2 * w..3 * w].iter_mut().for_each(|v| *v = 0.0);
                for s in 0..WAVELET_SCALES {
                    let y = scale_sum(&lc.history, 4 * w, 0, 2 * w, w, p, m.taps_re, m.taps_im, WAVELET_TAPS, r, t, s);
                    for (j, (yr, yi)) in y.into_iter().enumerate() {
                        cg[j] += yr;
                        cg[2 * w + j] += yi;
                    }
                }
                let mut u = row(2 * w);
                b.gated(&cg, 1, w, &mut u);
                let o = complex_gemv(p, qw, &m.wo, &u);
                mid.iter_mut().zip(&o).for_each(|(m, a)| *m += a);
            }
            if let Some(bo) = &lo.bayes {
                let (theta, vg) = (complex_gemv(p, qw, &bo.wtheta, &h1), complex_gemv(p, qw, &bo.wvg, &h1));
                let mut cg = vg.clone();
                for h in 0..heads {
                    let st = &mut lc.states[h];
                    Self::bayes_update(c.bayes_delta, st, &lc.decay[h], &theta, &vg, 0, w, h, hd);
                    let (fq, _) = bayes_features(&theta, 0, 4 * w, w, h, hd);
                    for j in 0..hd {
                        // N = Σ_m conj(φq[m]) S[m, j]
                        let (mut nr, mut ni) = (0.0f32, 0.0f32);
                        for (mm, &(qr, qi)) in fq.iter().enumerate() {
                            let (sr, si) = st[mm * hd + j];
                            nr += qr * sr + qi * si;
                            ni += qr * si - qi * sr;
                        }
                        cg[h * hd + j] = nr;
                        cg[2 * w + h * hd + j] = ni;
                    }
                }
                let mut u = row(2 * w);
                b.gated(&cg, 1, w, &mut u);
                let mut normed = row(2 * w);
                b.layer_norm(&u, 1, w, NORM_EPSILON, false, p, bo.norm.gamma, bo.norm.beta, &mut normed, &mut stats);
                let o = complex_gemv(p, qw, &bo.wo, &normed);
                mid.iter_mut().zip(&o).for_each(|(m, a)| *m += a);
            }
            // Feed-forward.
            let mut h2 = row(2 * w);
            b.layer_norm(&mid, 1, w, NORM_EPSILON, !c.rms_norm, p, lo.ffn_norm.gamma, lo.ffn_norm.beta, &mut h2, &mut stats);
            let (mut hidden, mut gated) = (complex_gemv(p, qw, &lo.w1, &h2), row(2 * hf));
            b.add_row_vector(&mut hidden, 1, 4 * hf, p, lo.b1);
            b.gated(&hidden, 1, hf, &mut gated);
            let mut out = complex_gemv(p, qw, &lo.w2, &gated);
            b.add_row_vector(&mut out, 1, 2 * w, p, lo.b2);
            input = mid;
            input.iter_mut().zip(&out).for_each(|(x, o)| *x += o);
        }
        cache.position += 1;
        let x = if let Some(n) = l.final_norm {
            let mut y = row(2 * w);
            b.layer_norm(&input, 1, w, NORM_EPSILON, !c.rms_norm, p, n.gamma, n.beta, &mut y, &mut stats);
            y
        } else {
            input
        };
        if let Some(head) = qw.and_then(|q| q.head.as_ref()) {
            let mut logits = head.dot_rows(&x);
            logits.iter_mut().zip(&p[l.head_bias..l.head_bias + c.vocab_size]).for_each(|(v, bias)| *v += bias);
            return logits;
        }
        let (mut logits_buf, mut real) = (row(c.vocab_size), row(w));
        self.row_logits(&x, 0, &mut logits_buf, &mut real)
    }

    /// Precision of the weights of the cached decoding (`decode_step`): a copy of every complex layer weight in f32,
    /// f16 or int8 (f16 and int8 also of the tied output head; norms, biases, taps and decays stay f32).
    /// `decode_prefill` converts them again when the parameters changed.
    pub fn set_decode_precision(&mut self, precision: DecodePrecision) {
        self.decode_weights = Some(Box::new(QuantizedWeights::new(self, precision)));
    }

    /// Converts the weights for the decoding when there are none yet (f32) or the parameters changed since.
    fn prepare_decode_weights(&mut self) {
        let stale = self.decode_weights.as_ref().map(|q| (q.precision, q.fingerprint != fingerprint(&self.params)));
        match stale {
            None => self.set_decode_precision(DecodePrecision::F32),
            Some((precision, true)) => self.set_decode_precision(precision),
            Some((_, false)) => {}
        }
    }

    pub fn decode_precision(&self) -> DecodePrecision {
        self.decode_weights.as_ref().map_or(DecodePrecision::F32, |q| q.precision)
    }
}

/// Number format of the weights of the cached decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePrecision {
    F32,
    /// IEEE half precision (10-bit mantissa), half the memory traffic.
    F16,
    /// 8-bit integers with one f32 scale per group of `INT8_GROUP` entries of a row, a quarter of the traffic.
    Int8,
}

impl std::str::FromStr for DecodePrecision {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "int8" => Ok(Self::Int8),
            _ => Err(format!("unknown precision {s} (f32, f16 or int8)")),
        }
    }
}

/// Entries of a row that share one int8 scale.
pub const INT8_GROUP: usize = 64;

/// f16 bits to f32 (normal and subnormal numbers; weights are never infinite or NaN): the exponent and mantissa moved
/// into an f32 and rescaled by 2^112, branch-free so that the loops vectorize.
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let magnitude = f32::from_bits(((h & 0x7fff) as u32) << 13) * f32::from_bits(0x7780_0000); // 2^112
    f32::from_bits(magnitude.to_bits() | (((h & 0x8000) as u32) << 16))
}

/// Σ_j x[j] q[j] for four (x, q) pairs at once, eight partial sums each (vectorizes; one running sum would not, its
/// order is fixed). Returns [xa . qa, xb . qb, xa . qb, xb . qa] for x = (xa, xb), q = (qa, qb).
#[inline(always)]
fn dot4<T: Copy>(xa: &[f32], xb: &[f32], qa: &[T], qb: &[T], conv: impl Fn(T) -> f32) -> [f32; 4] {
    let len = qa.len();
    let (xa, xb, qb) = (&xa[..len], &xb[..len], &qb[..len]);
    let (mut l0, mut l1, mut l2, mut l3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
    let chunks = xa.chunks_exact(8).zip(xb.chunks_exact(8)).zip(qa.chunks_exact(8).zip(qb.chunks_exact(8)));
    for ((xa8, xb8), (qa8, qb8)) in chunks {
        let (xa8, xb8): (&[f32; 8], &[f32; 8]) = (xa8.try_into().unwrap(), xb8.try_into().unwrap());
        let (qa8, qb8): (&[T; 8], &[T; 8]) = (qa8.try_into().unwrap(), qb8.try_into().unwrap());
        for l in 0..8 {
            let (a, b) = (conv(qa8[l]), conv(qb8[l]));
            l0[l] += xa8[l] * a;
            l1[l] += xb8[l] * b;
            l2[l] += xa8[l] * b;
            l3[l] += xb8[l] * a;
        }
    }
    let mut out = [l0, l1, l2, l3].map(|l| l.iter().sum::<f32>());
    for j in len / 8 * 8..len {
        let (a, b) = (conv(qa[j]), conv(qb[j]));
        out[0] += xa[j] * a;
        out[1] += xb[j] * b;
        out[2] += xa[j] * b;
        out[3] += xb[j] * a;
    }
    out
}

/// A real matrix stored by rows of length `cols` (for the decoding: the transposed weight, one row per output).
enum Store {
    F32(Vec<f32>),
    F16(Vec<u16>),
    /// Values and one scale per (row, group of INT8_GROUP columns).
    Int8(Vec<i8>, Vec<f32>),
}

impl Store {
    /// `values` holds `rows x cols` row-major; with `transpose` it holds `cols x rows` (the weight W, k x n) and is
    /// stored transposed.
    fn new(values: &[f32], rows: usize, cols: usize, transpose: bool, precision: DecodePrecision) -> Self {
        let at = |r: usize, c: usize| if transpose { values[c * rows + r] } else { values[r * cols + c] };
        let all: Vec<f32> = (0..rows * cols).map(|i| at(i / cols, i % cols)).collect();
        match precision {
            DecodePrecision::F32 => Store::F32(all),
            DecodePrecision::F16 => Store::F16(all.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect()),
            DecodePrecision::Int8 => {
                let groups = cols.div_ceil(INT8_GROUP);
                let mut q = vec![0i8; rows * cols];
                let mut scales = vec![0.0f32; rows * groups];
                for r in 0..rows {
                    for g in 0..groups {
                        let range = r * cols + g * INT8_GROUP..r * cols + ((g + 1) * INT8_GROUP).min(cols);
                        let max = all[range.clone()].iter().fold(0f32, |m, v| m.max(v.abs()));
                        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
                        scales[r * groups + g] = scale;
                        for i in range {
                            q[i] = (all[i] / scale).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
                Store::Int8(q, scales)
            }
        }
    }
}

/// [xa . A_j, xb . B_j, xa . B_j, xb . A_j] for row j of two stores of the same format (row length = x length).
#[inline(always)]
fn row_dots(a: &Store, b: &Store, j: usize, xa: &[f32], xb: &[f32]) -> [f32; 4] {
    let len = xa.len();
    match (a, b) {
        (Store::F32(qa), Store::F32(qb)) => dot4(xa, xb, &qa[j * len..(j + 1) * len], &qb[j * len..(j + 1) * len], |v: f32| v),
        (Store::F16(qa), Store::F16(qb)) => dot4(xa, xb, &qa[j * len..(j + 1) * len], &qb[j * len..(j + 1) * len], f16_to_f32),
        (Store::Int8(qa, sa), Store::Int8(qb, sb)) => {
            let groups = len.div_ceil(INT8_GROUP);
            let mut out = [0f32; 4];
            for g in 0..groups {
                let (c0, c1) = (g * INT8_GROUP, ((g + 1) * INT8_GROUP).min(len));
                let d = dot4(&xa[c0..c1], &xb[c0..c1], &qa[j * len + c0..j * len + c1], &qb[j * len + c0..j * len + c1], |v: i8| v as f32);
                let (s_a, s_b) = (sa[j * groups + g], sb[j * groups + g]);
                out[0] += s_a * d[0];
                out[1] += s_b * d[1];
                out[2] += s_a * d[2];
                out[3] += s_b * d[3];
            }
            out
        }
        _ => unreachable!("both stores share the precision"),
    }
}

/// Smallest weight (real entries) whose products run on several threads; below it, waking the thread pool costs
/// more than it saves (~0.1 ms per parallel call measured).
const PARALLEL_ENTRIES: usize = 1 << 19;

/// Runs `f(j, &mut out[j])` for every output, in parallel blocks when the matrix is large enough.
fn for_outputs(out: &mut [f32], entries: usize, f: impl Fn(usize, &mut f32) + Sync + Send) {
    if entries >= PARALLEL_ENTRIES {
        let block = out.len().div_ceil(rayon::current_num_threads() * 2).max(16);
        out.par_chunks_mut(block).enumerate().for_each(|(b, o)| o.iter_mut().enumerate().for_each(|(i, v)| f(b * block + i, v)));
    } else {
        out.iter_mut().enumerate().for_each(|(j, v)| f(j, v));
    }
}

/// A complex weight (k x n), stored by rows (k rows of n) in f32, f16 or int8.
struct QuantizedWeight {
    k: usize,
    n: usize,
    re: Store,
    im: Store,
}

impl QuantizedWeight {
    /// As `complex_gemv`: y = [xr Wr - xi Wi | xr Wi + xi Wr]; W stored by rows (k rows of n), the rows split into
    /// contiguous ranges per task (one task for small weights), partial outputs summed.
    fn gemv(&self, x: &[f32]) -> Vec<f32> {
        let (k, n) = (self.k, self.n);
        let (xr, xi) = x[..2 * k].split_at(k);
        let tasks = if 2 * k * n >= PARALLEL_ENTRIES { (rayon::current_num_threads() * 2).min(k / 4).max(1) } else { 1 };
        let per = k.div_ceil(tasks).next_multiple_of(4);
        let run = |task: usize| {
            let mut part = vec![0.0f32; 2 * n];
            let (re, im) = part.split_at_mut(n);
            rows_axpy(&self.re, &self.im, task * per..((task + 1) * per).min(k), n, xr, xi, re, im);
            part
        };
        if tasks == 1 {
            return run(0);
        }
        (0..k.div_ceil(per)).into_par_iter().map(run).reduce(|| vec![0.0f32; 2 * n], |mut acc, part| {
            acc.iter_mut().zip(&part).for_each(|(a, p)| *a += p);
            acc
        })
    }

    /// Tied output head: logits_v = Re<x, e_v> = xr . Er_v + xi . Ei_v for every row v (k = vocabulary, n = width).
    fn dot_rows(&self, x: &[f32]) -> Vec<f32> {
        let (rows, w) = (self.k, self.n);
        let (xr, xi) = x[..2 * w].split_at(w);
        let mut out = vec![0.0f32; rows];
        for_outputs(&mut out, 2 * rows * w, |v, logit| {
            let d = row_dots(&self.re, &self.im, v, xr, xi);
            *logit = d[0] + d[1];
        });
        out
    }
}

/// re += Σ_r (xr_r Wr_r - xi_r Wi_r), im += Σ_r (xr_r Wi_r + xi_r Wr_r) over the weight rows `rows` (each of n
/// entries; int8 with one scale per group of INT8_GROUP). AVX2 + FMA (+ F16C) when the CPU has them, else plain.
#[allow(clippy::too_many_arguments)]
fn rows_axpy(wr: &Store, wi: &Store, rows: std::ops::Range<usize>, n: usize, xr: &[f32], xi: &[f32], re: &mut [f32], im: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c") && n % 8 == 0 {
            // SAFETY: the features were detected above; all slices are bounds-checked before the loads.
            unsafe { simd::rows_axpy(wr, wi, rows, n, xr, xi, re, im) };
            return;
        }
    }
    rows_axpy_plain(wr, wi, rows, n, xr, xi, re, im);
}

#[allow(clippy::too_many_arguments)]
fn rows_axpy_plain(wr: &Store, wi: &Store, rows: std::ops::Range<usize>, n: usize, xr: &[f32], xi: &[f32], re: &mut [f32], im: &mut [f32]) {
    let groups = n.div_ceil(INT8_GROUP);
    for r in rows {
        for g in 0..groups {
            let (j0, j1) = (g * INT8_GROUP, ((g + 1) * INT8_GROUP).min(n));
            let (sr, si) = match (wr, wi) {
                (Store::Int8(_, a), Store::Int8(_, b)) => (a[r * groups + g], b[r * groups + g]),
                _ => (1.0, 1.0),
            };
            let (ar, ai, cr, ci) = (xr[r] * sr, xr[r] * si, xi[r] * sr, xi[r] * si);
            for j in j0..j1 {
                let at = |s: &Store| match s {
                    Store::F32(v) => v[r * n + j],
                    Store::F16(v) => f16_to_f32(v[r * n + j]),
                    Store::Int8(v, _) => v[r * n + j] as f32,
                };
                let (vr, vi) = (at(wr), at(wi));
                re[j] += ar * vr - ci * vi;
                im[j] += ai * vi + cr * vr;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{Store, INT8_GROUP};
    use std::arch::x86_64::*;

    /// Eight weights from `v` at `i` as f32.
    #[inline(always)]
    unsafe fn load8(s: &Store, i: usize) -> __m256 {
        match s {
            Store::F32(v) => {
                assert!(i + 8 <= v.len());
                _mm256_loadu_ps(v.as_ptr().add(i))
            }
            Store::F16(v) => {
                assert!(i + 8 <= v.len());
                _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i) as *const __m128i))
            }
            Store::Int8(v, _) => {
                assert!(i + 8 <= v.len());
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(v.as_ptr().add(i) as *const __m128i)))
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rows_axpy(wr: &Store, wi: &Store, rows: std::ops::Range<usize>, n: usize, xr: &[f32], xi: &[f32], re: &mut [f32], im: &mut [f32]) {
        assert!(re.len() >= n && im.len() >= n);
        let groups = n.div_ceil(INT8_GROUP);
        let scale = |s: &Store, r: usize, g: usize| match s {
            Store::Int8(_, sc) => sc[r * groups + g],
            _ => 1.0,
        };
        let mut r = rows.start;
        while r < rows.end {
            let count = (rows.end - r).min(4);
            for g in 0..groups {
                let (j0, j1) = (g * INT8_GROUP, ((g + 1) * INT8_GROUP).min(n));
                // Per row u: [xr sr, xr si, xi sr, xi si] broadcast.
                let mut co = [[_mm256_setzero_ps(); 4]; 4];
                for u in 0..count {
                    let (sr, si) = (scale(wr, r + u, g), scale(wi, r + u, g));
                    let (a, c) = (xr[r + u], xi[r + u]);
                    co[u] = [_mm256_set1_ps(a * sr), _mm256_set1_ps(a * si), _mm256_set1_ps(c * sr), _mm256_set1_ps(c * si)];
                }
                let mut j = j0;
                while j + 8 <= j1 {
                    let (mut acc_r, mut acc_i) = (_mm256_loadu_ps(re.as_ptr().add(j)), _mm256_loadu_ps(im.as_ptr().add(j)));
                    for u in 0..count {
                        let (vr, vi) = (load8(wr, (r + u) * n + j), load8(wi, (r + u) * n + j));
                        acc_r = _mm256_fmadd_ps(co[u][0], vr, acc_r);
                        acc_r = _mm256_fnmadd_ps(co[u][3], vi, acc_r);
                        acc_i = _mm256_fmadd_ps(co[u][1], vi, acc_i);
                        acc_i = _mm256_fmadd_ps(co[u][2], vr, acc_i);
                    }
                    _mm256_storeu_ps(re.as_mut_ptr().add(j), acc_r);
                    _mm256_storeu_ps(im.as_mut_ptr().add(j), acc_i);
                    j += 8;
                }
            }
            r += count;
        }
    }
}

/// The converted weights of the cached decoding, keyed by the offset of their real segment.
pub struct QuantizedWeights {
    precision: DecodePrecision,
    weights: HashMap<usize, QuantizedWeight>,
    /// Tied output head (the embedding, vocabulary x width), when the model has one.
    head: Option<QuantizedWeight>,
    /// Sample of the parameters the weights were built from (rebuilt when they changed, e.g. by training).
    fingerprint: Vec<f32>,
}

/// Every 997th parameter: a cheap check whether the parameters changed since the weights were converted.
fn fingerprint(params: &[f32]) -> Vec<f32> {
    params.iter().step_by(997).copied().collect()
}

impl QuantizedWeights {
    fn new(model: &Model<CpuBackend>, precision: DecodePrecision) -> Self {
        let (p, l, c) = (&model.params, &model.layout, &model.config);
        let convert = |cw: &ComplexWeight| QuantizedWeight {
            k: cw.k,
            n: cw.n,
            re: Store::new(&p[cw.re..cw.re + cw.k * cw.n], cw.k, cw.n, false, precision),
            im: Store::new(&p[cw.im..cw.im + cw.k * cw.n], cw.k, cw.n, false, precision),
        };
        let mut list: Vec<&ComplexWeight> = Vec::new();
        for lo in &l.layers {
            list.extend([&lo.w1, &lo.w2]);
            list.extend(lo.wqkv.iter().chain(lo.wo.iter()));
            if let Some(m) = &lo.mixer {
                list.extend([&m.wvg, &m.wo]);
            }
            if let Some(bo) = &lo.bayes {
                list.extend([&bo.wtheta, &bo.wvg, &bo.wo]);
            }
        }
        let weights: HashMap<usize, QuantizedWeight> = list.par_iter().map(|cw| (cw.re, convert(cw))).collect();
        // An f32 head stays in the parameters (row_logits is as fast); f16 and int8 get a converted copy.
        let plain_tied = c.tied_head && !c.torus_head && l.groups.is_none() && precision != DecodePrecision::F32;
        let (v, w) = (c.vocab_size, c.width);
        let head = plain_tied.then(|| QuantizedWeight {
            k: v,
            n: w,
            re: Store::new(&p[l.embedding_re..l.embedding_re + v * w], v, w, false, precision),
            im: Store::new(&p[l.embedding_im..l.embedding_im + v * w], v, w, false, precision),
        });
        Self { precision, weights, head, fingerprint: fingerprint(p) }
    }
}


#[cfg(test)]
mod bench {
    use super::*;

    /// The AVX2 kernel (where the CPU has it) gives the plain loop's result for every format, rows not a multiple
    /// of 4 included.
    #[test]
    fn simd_rows_match_the_plain_loop() {
        let (k, n) = (13, 136);
        let values: Vec<f32> = (0..2 * k * n).map(|i| ((i * 7919 % 1009) as f32 / 1009.0) - 0.5).collect();
        let x: Vec<f32> = (0..2 * k).map(|i| (i as f32 * 0.37).sin()).collect();
        for precision in [DecodePrecision::F32, DecodePrecision::F16, DecodePrecision::Int8] {
            let (wr, wi) = (Store::new(&values[..k * n], k, n, false, precision), Store::new(&values[k * n..], k, n, false, precision));
            let (mut a, mut b) = ((vec![0.1f32; n], vec![0.2f32; n]), (vec![0.1f32; n], vec![0.2f32; n]));
            rows_axpy(&wr, &wi, 2..k, n, &x[..k], &x[k..], &mut a.0, &mut a.1);
            rows_axpy_plain(&wr, &wi, 2..k, n, &x[..k], &x[k..], &mut b.0, &mut b.1);
            let worst = a.0.iter().chain(&a.1).zip(b.0.iter().chain(&b.1)).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-5, "{precision:?}: {worst}");
        }
    }
    #[test]
    #[ignore]
    fn gemv_speed() {
        for (k, n) in [(256usize, 2048usize), (1024, 256), (256, 256)] {
            let params: Vec<f32> = (0..2 * k * n).map(|i| ((i * 7919 % 1009) as f32 / 1009.0) - 0.5).collect();
            let cw = ComplexWeight { re: 0, im: k * n, k, n };
            let x: Vec<f32> = (0..2 * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let reps = 2000;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { std::hint::black_box(complex_gemv(&params, None, &cw, &x)); }
            let f32_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let mut line = format!("k {k} n {n}: f32 {f32_us:.1} us ({:.1} GB/s)", (8 * k * n) as f64 / f32_us / 1e3);
            for precision in [DecodePrecision::F32, DecodePrecision::F16, DecodePrecision::Int8] {
                let q = QuantizedWeight { k, n, re: Store::new(&params[..k * n], k, n, false, precision), im: Store::new(&params[k * n..], k, n, false, precision) };
                let t0 = std::time::Instant::now();
                for _ in 0..reps { std::hint::black_box(q.gemv(&x)); }
                line += &format!(", {precision:?} {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
            }
            println!("{line}");
        }
    }
}
