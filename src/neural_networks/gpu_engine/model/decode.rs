//! Incremental decoding on the CPU: one generated token costs one row through every layer instead of a forward pass
//! over the whole context. Per layer the cache holds what the next row needs from the earlier ones:
//!   attention   the rotated keys and the values of the last `window + 1` positions (the band of the softmax),
//!   wavelet     the last (taps - 1) 2^(scales - 1) + 1 rows of [v | g] (the reach of the filters),
//!   Bayes       the state S (hd x hd complex) per head.
//! `decode_prefill` builds the cache from one forward pass over the prompt; `decode_step` adds one token. Both give
//! the same logits as `next_token_logits` on the same context (tested), as long as the context fits in `seq_len`.

use super::super::backend::Backend;
use super::super::cpu::{bayes_decay, bayes_features, bayes_step, delta_step, scale_sum, CpuBackend};
use super::{ComplexWeight, EngineConfig, Model, NORM_EPSILON, WAVELET_SCALES, WAVELET_TAPS};
use rayon::prelude::*;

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
}

impl EngineConfig {
    /// Why the cached decoding does not support this architecture (None: it does).
    pub fn decode_unsupported(&self) -> Option<&'static str> {
        if self.real {
            Some("real model")
        } else if !self.complex_values || !self.standard_residual {
            Some("needs complex values and plain residuals")
        } else if self.pyramid_blocks > 0 {
            Some("pyramid attention")
        } else if self.hedgehog || self.qk_norm || self.value_phase || !self.hermitian_scores {
            Some("attention variant without a cached path (hedgehog, qk norm, value phase or ComplexToLinear scores)")
        } else if self.selective_mixer {
            Some("selective wavelet mixer")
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
fn complex_gemv(params: &[f32], cw: &ComplexWeight, x: &[f32]) -> Vec<f32> {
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
            if lo.wqkv.is_some() {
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
                let qkv = complex_gemv(p, wqkv, &h1);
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
                lc.keys.extend_from_slice(&k);
                lc.values.extend_from_slice(&qkv[2 * w..3 * w]);
                lc.values.extend_from_slice(&qkv[5 * w..6 * w]);
                keep_last(&mut lc.keys, c.window + 1, 2 * w);
                keep_last(&mut lc.values, c.window + 1, 2 * w);
                let (keys, values) = (last_rows(&lc.keys, c.window + 1, 2 * w), last_rows(&lc.values, c.window + 1, 2 * w));
                let n = keys.len() / (2 * w);
                let mut att = row(2 * w);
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
                let att_o = if let Some(wo) = &lo.wo {
                    complex_gemv(p, wo, &att)
                } else {
                    att
                };
                mid.iter_mut().zip(&att_o).for_each(|(m, a)| *m += a);
            }
            if let Some(m) = &lo.mixer {
                let vg = complex_gemv(p, &m.wvg, &h1);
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
                let o = complex_gemv(p, &m.wo, &u);
                mid.iter_mut().zip(&o).for_each(|(m, a)| *m += a);
            }
            if let Some(bo) = &lo.bayes {
                let (theta, vg) = (complex_gemv(p, &bo.wtheta, &h1), complex_gemv(p, &bo.wvg, &h1));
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
                let o = complex_gemv(p, &bo.wo, &normed);
                mid.iter_mut().zip(&o).for_each(|(m, a)| *m += a);
            }
            // Feed-forward.
            let mut h2 = row(2 * w);
            b.layer_norm(&mid, 1, w, NORM_EPSILON, !c.rms_norm, p, lo.ffn_norm.gamma, lo.ffn_norm.beta, &mut h2, &mut stats);
            let (mut hidden, mut gated) = (complex_gemv(p, &lo.w1, &h2), row(2 * hf));
            b.add_row_vector(&mut hidden, 1, 4 * hf, p, lo.b1);
            b.gated(&hidden, 1, hf, &mut gated);
            let mut out = complex_gemv(p, &lo.w2, &gated);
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
        let (mut logits_buf, mut real) = (row(c.vocab_size), row(w));
        self.row_logits(&x, 0, &mut logits_buf, &mut real)
    }
}
