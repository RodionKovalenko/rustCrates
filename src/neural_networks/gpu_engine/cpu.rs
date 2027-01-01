//! Reference implementation of the engine operations on the CPU (`f32`, rayon over rows). It defines what every
//! CUDA kernel has to compute and makes the whole model testable without a GPU.

use std::borrow::Cow;

use rayon::prelude::*;

use super::backend::{pyramid_levels, pyramid_offset, Backend, Gemm, PyramidExt, Rope, DISTILL_FLOOR, IGNORE_TARGET, PYRAMID_GATE_LEVELS};

pub struct CpuBackend;

/// Scale gate `2 sigmoid(a[r, s])` of the selective wavelet mixer (1 without gates).
fn gate_value(gates: Option<(&Vec<f32>, usize)>, r: usize, s: usize) -> f32 {
    gates.map_or(1.0, |(a, ld)| 2.0 * sigmoid(a[r * ld + s]))
}

/// `y_s[r, j] = sum_k c[s, k, j] v[r - k 2^s, j]` (within the sequence; t = r % seq_len) for all channels j.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_sum(v: &[f32], ld: usize, re_off: usize, im_off: usize, w: usize, params: &[f32], taps_re: usize, taps_im: usize, taps: usize, r: usize, t: usize, s: usize) -> Vec<(f32, f32)> {
    let mut y = vec![(0.0f32, 0.0f32); w];
    for k in 0..taps {
        let lag = k << s;
        if lag > t {
            break;
        }
        let src = (r - lag) * ld;
        let c = (s * taps + k) * w;
        for (j, acc) in y.iter_mut().enumerate() {
            let (cr, ci) = (params[taps_re + c + j], params[taps_im + c + j]);
            let (vr, vi) = (v[src + re_off + j], v[src + im_off + j]);
            acc.0 += cr * vr - ci * vi;
            acc.1 += cr * vi + ci * vr;
        }
    }
    y
}

/// Decay λ_m = sigmoid(a) e^{ib} of the features of head h (Bayes recurrence).
pub(crate) fn bayes_decay(params: &[f32], decay_off: usize, w: usize, h: usize, hd: usize) -> Vec<(f32, f32)> {
    (0..hd)
        .map(|m| {
            let c = h * hd + m;
            let r = sigmoid(params[decay_off + c]);
            let b = params[decay_off + w + c];
            (r * b.cos(), r * b.sin())
        })
        .collect()
}

/// Features φq = e^{iθq}, φk = e^{iθk} of head h at row r (θq at column h hd + m, θk at w + h hd + m).
pub(crate) fn bayes_features(theta: &[f32], r: usize, ld: usize, w: usize, h: usize, hd: usize) -> (Vec<(f32, f32)>, Vec<(f32, f32)>) {
    let f = |off: usize| (0..hd).map(|m| { let t = theta[r * ld + off + h * hd + m]; (t.cos(), t.sin()) }).collect();
    (f(0), f(w))
}

/// One step S[m, j] = λ_m S[m, j] + φk[m] v[j] of head h at row r.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bayes_step(st: &mut [(f32, f32)], lam: &[(f32, f32)], fk: &[(f32, f32)], v: &[f32], r: usize, ld: usize, w: usize, h: usize, hd: usize) {
    for m in 0..hd {
        let ((lr, li), (kr, ki)) = (lam[m], fk[m]);
        for j in 0..hd {
            let (vr, vi) = (v[r * ld + h * hd + j], v[r * ld + 2 * w + h * hd + j]);
            let (sr, si) = st[m * hd + j];
            st[m * hd + j] = (lr * sr - li * si + kr * vr - ki * vi, lr * si + li * sr + kr * vi + ki * vr);
        }
    }
}

/// Softplus ln(1 + e^x), stable for large x.
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Everything the generalized Bayes recurrence (`Backend::bayes_gen_scan`) computes for one sequence and head:
/// the states S_t (index t + 1, index 0 the empty state), the decays λ_t, and for the Kalman mode P'_t, D_t and
/// the uncertainty after every step (index t + 1, index 0 = P_{-1} = 1).
pub(crate) struct GenTrace {
    pub s: Vec<(f32, f32)>,
    pub lam: Vec<(f32, f32)>,
    pub pp: Vec<f32>,
    pub d: Vec<f32>,
    pub pa: Vec<f32>,
}

/// Decay λ_t of feature c at row r: (λ, pre-activation of |λ|, angle).
pub(crate) fn gen_lambda(mode: u32, params: &[f32], decay_off: usize, theta: &[f32], r: usize, ld: usize, w: usize, c: usize) -> ((f32, f32), f32, f32) {
    let (mut pre, mut ang) = (params[decay_off + c], params[decay_off + w + c]);
    if mode == 1 {
        pre += params[decay_off + 2 * w + c] * theta[r * ld + 2 * w + c];
        ang += params[decay_off + 3 * w + c] * theta[r * ld + 3 * w + c];
    }
    let rad = sigmoid(pre);
    ((rad * ang.cos(), rad * ang.sin()), pre, ang)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gen_trace(mode: u32, theta: &[f32], v: &[f32], ld: usize, s: usize, seq_len: usize, w: usize, h: usize, hd: usize, params: &[f32], decay_off: usize) -> GenTrace {
    let kalman = mode == 2;
    let norm = 1.0 / (hd as f32).sqrt();
    let mut tr = GenTrace { s: vec![(0.0, 0.0); (seq_len + 1) * hd * hd], lam: vec![(0.0, 0.0); seq_len * hd], pp: vec![0.0; seq_len * hd], d: vec![0.0; seq_len], pa: vec![1.0; (seq_len + 1) * hd] };
    let (rho, q): (Vec<f32>, Vec<f32>) = (0..hd)
        .map(|m| {
            let c = h * hd + m;
            let rad = sigmoid(params[decay_off + c]);
            let rho = rad * rad;
            (rho, if kalman { (1.0 - rho) * params[decay_off + 2 * w + c].exp() } else { 0.0 })
        })
        .unzip();
    let mut st = vec![(0.0f32, 0.0f32); hd * hd];
    let mut p = vec![1.0f32; hd];
    for t in 0..seq_len {
        let r = s * seq_len + t;
        for m in 0..hd {
            tr.lam[t * hd + m] = gen_lambda(mode, params, decay_off, theta, r, ld, w, h * hd + m).0;
        }
        for (i, x) in st.iter_mut().enumerate() {
            let ((lr, li), (sr, si)) = (tr.lam[t * hd + i / hd], *x);
            *x = (lr * sr - li * si, lr * si + li * sr);
        }
        let (_, fk) = bayes_features(theta, r, ld, w, h, hd);
        if kalman {
            let pp: Vec<f32> = (0..hd).map(|m| rho[m] * p[m] + q[m]).collect();
            let d = pp.iter().sum::<f32>() / hd as f32 + softplus(theta[r * ld + 3 * w + h * hd]);
            for j in 0..hd {
                let (mut ur, mut ui) = (0.0f32, 0.0f32);
                for m in 0..hd {
                    let ((kr, ki), (sr, si)) = (fk[m], st[m * hd + j]);
                    ur += kr * sr + ki * si;
                    ui += kr * si - ki * sr;
                }
                let (er, ei) = (v[r * ld + h * hd + j] - norm * ur, v[r * ld + 2 * w + h * hd + j] - norm * ui);
                for m in 0..hd {
                    let (kr, ki) = fk[m];
                    let g = pp[m] / d * norm;
                    let x = &mut st[m * hd + j];
                    x.0 += g * (kr * er - ki * ei);
                    x.1 += g * (kr * ei + ki * er);
                }
            }
            for m in 0..hd {
                p[m] = pp[m] - pp[m] * pp[m] / (hd as f32 * d);
                tr.pp[t * hd + m] = pp[m];
                tr.pa[(t + 1) * hd + m] = p[m];
            }
            tr.d[t] = d;
        } else {
            bayes_step(&mut st, &vec![(1.0, 0.0); hd], &fk, v, r, ld, w, h, hd);
        }
        tr.s[(t + 1) * hd * hd..(t + 2) * hd * hd].copy_from_slice(&st);
    }
    tr
}

/// One delta-rule step of head h at row r: S' = λ S, u = κ^H S', S = S' + β κ (v − u)^T with κ = φk / sqrt(hd) and
/// β = sigmoid(θ[r, 3w + h hd]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_step(st: &mut [(f32, f32)], lam: &[(f32, f32)], theta: &[f32], v: &[f32], r: usize, ld: usize, w: usize, h: usize, hd: usize) {
    let norm = 1.0 / (hd as f32).sqrt();
    let (_, fk) = bayes_features(theta, r, ld, w, h, hd);
    let beta = sigmoid(theta[r * ld + 3 * w + h * hd]);
    for (i, s) in st.iter_mut().enumerate() {
        let ((lr, li), (sr, si)) = (lam[i / hd], *s);
        *s = (lr * sr - li * si, lr * si + li * sr);
    }
    for j in 0..hd {
        let (mut ur, mut ui) = (0.0f32, 0.0f32);
        for m in 0..hd {
            let ((kr, ki), (sr, si)) = (fk[m], st[m * hd + j]);
            ur += kr * sr + ki * si;
            ui += kr * si - ki * sr;
        }
        let (er, ei) = (v[r * ld + h * hd + j] - norm * ur, v[r * ld + 2 * w + h * hd + j] - norm * ui);
        for m in 0..hd {
            let (kr, ki) = fk[m];
            let s = &mut st[m * hd + j];
            s.0 += beta * norm * (kr * er - ki * ei);
            s.1 += beta * norm * (kr * ei + ki * er);
        }
    }
}

/// Level-0 value of head h, head-planar channel d (re for d < hd, im above), row r of `qkv`.
fn pyramid_value0(qkv: &[f32], r: usize, w: usize, h: usize, hd: usize, d: usize) -> f32 {
    qkv[r * 6 * w + if d < hd { 2 * w + h * hd + d } else { 5 * w + h * hd + d - hd }]
}

#[allow(clippy::too_many_arguments)]
fn pyramid_value(qkv: &[f32], pv: &[f32], level: usize, row: usize, w: usize, h: usize, hd: usize, d: usize) -> f32 {
    if level == 0 { pyramid_value0(qkv, row, w, h, hd, d) } else { pv[row * 2 * w + h * 2 * hd + d] }
}

/// Pyramid attention of one (sequence, head): the inputs, sizes and the level bias of the head.
struct Pyr<'a> {
    kh: &'a [f32],
    /// Level-0 values, head-planar like `kh` (see `pyramid_vh`).
    vh: &'a [f32],
    pk: &'a [f32],
    pv: &'a [f32],
    seq_len: usize,
    w: usize,
    heads: usize,
    hd: usize,
    s: usize,
    h: usize,
    scale: f32,
    a: f32,
    c: f32,
    params: &'a [f32],
    /// Offset of the detail-correction strengths alpha (PYRAMID_GATE_LEVELS x heads), if any.
    corr: Option<usize>,
}

impl<'a> Pyr<'a> {
    /// Buffer row of entry `idx` of `level` (level 0: the token row of kh / qkv; else the row of pk / pv).
    fn row(&self, level: usize, idx: usize) -> usize {
        pyramid_row(self.seq_len, self.s, level, idx)
    }

    fn key(&self, level: usize, idx: usize) -> &'a [f32] {
        let src = if level == 0 { self.kh } else { self.pk };
        let start = self.row(level, idx) * 2 * self.w + self.h * 2 * self.hd;
        &src[start..start + 2 * self.hd]
    }

    fn value(&self, level: usize, idx: usize) -> &'a [f32] {
        let src = if level == 0 { self.vh } else { self.pv };
        let start = self.row(level, idx) * 2 * self.w + self.h * 2 * self.hd;
        &src[start..start + 2 * self.hd]
    }

    /// Level bias (ln 2 + a_h) l + c_h [l > 0]: a block of 2^l tokens counts like its tokens.
    fn bias(&self, level: usize) -> f32 {
        (std::f32::consts::LN_2 + self.a) * level as f32 + if level > 0 { self.c } else { 0.0 }
    }

    /// Detail-correction strength alpha of `level` (>= 1) and offset of alpha in the parameters.
    fn alpha(&self, level: usize) -> Option<(f32, usize)> {
        self.corr.map(|off| {
            let i = off + (level.min(PYRAMID_GATE_LEVELS) - 1) * self.heads + self.h;
            (self.params[i], i)
        })
    }

    fn logit(&self, q: &[f32], level: usize, idx: usize) -> f32 {
        self.scale * dot(q, self.key(level, idx)) + self.bias(level)
    }
}

fn pyramid_row(seq_len: usize, s: usize, level: usize, idx: usize) -> usize {
    s * seq_len + if level == 0 { 0 } else { pyramid_offset(seq_len, level) } + idx
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn log_add(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// ln cosh(u), stable for large |u|.
fn ln_cosh(u: f32) -> f32 {
    u.abs() + (-2.0 * u.abs()).exp().ln_1p() - std::f32::consts::LN_2
}

/// A candidate of a query: entry `idx` of `level`; `detail`: seen through its Haar detail (detail heads).
#[derive(Clone, Copy, Debug)]
struct PyrCand {
    level: usize,
    idx: usize,
    detail: bool,
}

/// Candidates of position t for one head: `pyramid_levels`, then for the block-mean heads `ext.refine` times the
/// block whose two halves carry the most mass, log(e^{s(left)} + e^{s(right)}) (its score corrected by its Haar
/// detail), replaced by its halves; the detail heads see every block of level >= 1 through its detail.
fn pyramid_select(p: &Pyr, q: &[f32], t: usize, window: usize, blocks: usize, ext: PyramidExt) -> Vec<PyrCand> {
    let detail = p.h + ext.detail_heads >= p.heads;
    let mut cands: Vec<PyrCand> = pyramid_levels(t, window, blocks).into_iter().flat_map(|(level, first, count)| (first..first + count).map(move |idx| PyrCand { level, idx, detail: detail && level > 0 })).collect();
    if detail || ext.refine == 0 {
        return cands;
    }
    let priority = |c: &PyrCand| if c.level == 0 { f32::NEG_INFINITY } else { log_add(p.logit(q, c.level - 1, 2 * c.idx), p.logit(q, c.level - 1, 2 * c.idx + 1)) };
    let mut prio: Vec<f32> = cands.iter().map(priority).collect();
    for _ in 0..ext.refine {
        let Some((i, _)) = prio.iter().enumerate().filter(|(_, v)| v.is_finite()).max_by(|a, b| a.1.total_cmp(b.1)) else { break };
        let c = cands[i];
        let halves = [PyrCand { level: c.level - 1, idx: 2 * c.idx, detail: false }, PyrCand { level: c.level - 1, idx: 2 * c.idx + 1, detail: false }];
        cands.splice(i..=i, halves);
        prio.splice(i..=i, halves.iter().map(priority));
    }
    cands
}

/// Score and value of a candidate; detail candidates: score bias(l) + ln cosh(u), value tanh(u) D_v with
/// u = scale q . D_k, D = (first half - second half) / 2 (key D_k in `key`, D_v in `dv`). Block means with the
/// detail correction (`alpha`): score scale q . A_k + bias(l) + alpha ln cosh(u), value A_v + alpha tanh(u) D_v
/// (A_k in `key`, D_k in `dk`).
struct PyrEval<'a> {
    logit: f32,
    value: Cow<'a, [f32]>,
    key: Cow<'a, [f32]>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    u: f32,
    alpha: Option<(f32, usize)>,
}

/// Haar detail (first half - second half) / 2 of block `idx` of `level` (>= 1): key and value.
fn pyramid_detail(p: &Pyr, level: usize, idx: usize) -> (Vec<f32>, Vec<f32>) {
    let (l, i) = (level - 1, 2 * idx);
    let half = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| 0.5 * (x - y)).collect::<Vec<f32>>();
    (half(p.key(l, i), p.key(l, i + 1)), half(p.value(l, i), p.value(l, i + 1)))
}

fn pyramid_eval<'a>(p: &Pyr<'a>, q: &[f32], c: PyrCand) -> PyrEval<'a> {
    if !c.detail {
        let key = p.key(c.level, c.idx);
        let mut e = PyrEval { logit: p.scale * dot(q, key) + p.bias(c.level), value: Cow::Borrowed(p.value(c.level, c.idx)), key: Cow::Borrowed(key), dk: Vec::new(), dv: Vec::new(), u: 0.0, alpha: None };
        if let (true, Some((alpha, i))) = (c.level > 0, p.alpha(c.level.max(1))) {
            let (dk, dv) = pyramid_detail(p, c.level, c.idx);
            let u = p.scale * dot(q, &dk);
            let th = u.tanh();
            e.logit += alpha * ln_cosh(u);
            e.value.to_mut().iter_mut().zip(&dv).for_each(|(v, d)| *v += alpha * th * d);
            (e.dk, e.dv, e.u, e.alpha) = (dk, dv, u, Some((alpha, i)));
        }
        return e;
    }
    let (key, dv) = pyramid_detail(p, c.level, c.idx);
    let u = p.scale * dot(q, &key);
    let th = u.tanh();
    PyrEval { logit: p.bias(c.level) + ln_cosh(u), value: Cow::Owned(dv.iter().map(|v| th * v).collect()), key: Cow::Owned(key), dk: Vec::new(), dv, u, alpha: None }
}

/// Block `b` of `level` (>= 1) of sequence `s`, all heads: the gated mean of its two children (pyramid_build).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pyramid_build_block(kh: &[f32], qkv: &[f32], pk: &mut [f32], pv: &mut [f32], seq_len: usize, s: usize, heads: usize, hd: usize, params: &[f32], gate: Option<usize>, level: usize, b: usize) {
    let w = heads * hd;
    let row = pyramid_row(seq_len, s, level, b);
    for h in 0..heads {
        let (k1, v1) = pyramid_child(kh, qkv, pk, pv, seq_len, s, w, h, hd, level - 1, 2 * b);
        let (k2, v2) = pyramid_child(kh, qkv, pk, pv, seq_len, s, w, h, hd, level - 1, 2 * b + 1);
        let (g, _) = pyramid_gate_weight(params, gate, level, heads, h, hd, &k1, &k2);
        for d in 0..2 * hd {
            pk[row * 2 * w + h * 2 * hd + d] = k2[d] + g * (k1[d] - k2[d]);
            pv[row * 2 * w + h * 2 * hd + d] = v2[d] + g * (v1[d] - v2[d]);
        }
    }
}

/// Pyramid attention of the query at position `t` of sequence `s` (`q`: its head-planar row, 2w), all heads:
/// writes the attention row (2w planar) to `out` and the log-sum-exp per head to `lse`. Reads only keys, values and
/// blocks of positions 0..=t.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pyramid_query(kh: &[f32], vh: &[f32], pk: &[f32], pv: &[f32], seq_len: usize, s: usize, t: usize, q: &[f32], heads: usize, hd: usize, window: usize, blocks: usize, params: &[f32], bias_off: usize, scale: f32, ext: PyramidExt, out: &mut [f32], lse: &mut [f32]) {
    let w = heads * hd;
    let mut acc = vec![0.0f32; 2 * hd];
    for h in 0..heads {
        let p = Pyr { kh, vh, pk, pv, seq_len, w, heads, hd, s, h, scale, a: params[bias_off + h], c: params[bias_off + heads + h], params, corr: ext.correction };
        let q = &q[h * 2 * hd..(h + 1) * 2 * hd];
        let evals: Vec<PyrEval> = pyramid_select(&p, q, t, window, blocks, ext).into_iter().map(|c| pyramid_eval(&p, q, c)).collect();
        let m = evals.iter().map(|e| e.logit).fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = evals.iter().map(|e| (e.logit - m).exp()).sum();
        lse[h] = m + sum.ln();
        acc.fill(0.0);
        for e in &evals {
            let pe = (e.logit - m).exp() / sum;
            acc.iter_mut().zip(e.value.iter()).for_each(|(a, v)| *a += pe * v);
        }
        for (d, a) in acc.iter().enumerate() {
            out[if d < hd { h * hd + d } else { w + h * hd + d - hd }] = *a;
        }
    }
}

/// Level-0 values head-planar like the keys: row r, head h, channel d at r 2w + h 2hd + d.
pub(crate) fn pyramid_vh(qkv: &[f32], rows: usize, heads: usize, hd: usize) -> Vec<f32> {
    let w = heads * hd;
    let mut vh = vec![0.0f32; rows * 2 * w];
    vh.par_chunks_mut(2 * w).enumerate().for_each(|(r, row)| {
        for h in 0..heads {
            for d in 0..2 * hd {
                row[h * 2 * hd + d] = pyramid_value0(qkv, r, w, h, hd, d);
            }
        }
    });
    vh
}

/// Gradient buffers of the pyramid for writes from several threads: the backward pass runs one task per (sequence,
/// head), and the entries a task touches (rows of its sequence, columns of its head) belong to no other task.
#[derive(Clone, Copy)]
struct PyrGrads {
    d_kh: *mut f32,
    d_qkv: *mut f32,
    d_pk: *mut f32,
    d_pv: *mut f32,
}

unsafe impl Send for PyrGrads {}
unsafe impl Sync for PyrGrads {}

impl PyrGrads {
    fn new(d_kh: &mut [f32], d_qkv: &mut [f32], d_pk: &mut [f32], d_pv: &mut [f32]) -> Self {
        Self { d_kh: d_kh.as_mut_ptr(), d_qkv: d_qkv.as_mut_ptr(), d_pk: d_pk.as_mut_ptr(), d_pv: d_pv.as_mut_ptr() }
    }

    /// The first pointer (method, so that closures capture the whole Sync struct, not the raw field).
    fn first(self) -> *mut f32 {
        self.d_kh
    }
}

/// Adds `g` to the key (`value`: false) or value gradient of entry `idx` of `level` of head h (level 0: d_kh /
/// the V columns of d_qkv; else d_pk / d_pv).
#[allow(clippy::too_many_arguments)]
fn pyramid_add_grad(seq_len: usize, s: usize, w: usize, h: usize, hd: usize, level: usize, idx: usize, value: bool, g: &[f32], factor: f32, grads: PyrGrads) {
    let row = pyramid_row(seq_len, s, level, idx);
    for (d, gd) in g.iter().enumerate() {
        let x = factor * gd;
        // Safety: in bounds of the buffers (row of sequence s, head h), and only the task of (s, h) writes there.
        unsafe {
            match (level, value) {
                (0, false) => *grads.d_kh.add(row * 2 * w + h * 2 * hd + d) += x,
                (0, true) => *grads.d_qkv.add(row * 6 * w + if d < hd { 2 * w + h * hd + d } else { 5 * w + h * hd + d - hd }) += x,
                (_, false) => *grads.d_pk.add(row * 2 * w + h * 2 * hd + d) += x,
                (_, true) => *grads.d_pv.add(row * 2 * w + h * 2 * hd + d) += x,
            }
        }
    }
}

/// Key and value of child entry `idx` of `level` (head h): level 0 from kh / qkv, else from pk / pv.
#[allow(clippy::too_many_arguments)]
fn pyramid_child(kh: &[f32], qkv: &[f32], pk: &[f32], pv: &[f32], seq_len: usize, s: usize, w: usize, h: usize, hd: usize, level: usize, idx: usize) -> (Vec<f32>, Vec<f32>) {
    let row = pyramid_row(seq_len, s, level, idx);
    let keys = if level == 0 { kh } else { pk };
    let k = keys[row * 2 * w + h * 2 * hd..row * 2 * w + (h + 1) * 2 * hd].to_vec();
    let v = (0..2 * hd).map(|d| pyramid_value(qkv, pv, level, row, w, h, hd, d)).collect();
    (k, v)
}

/// Filter weight g of block (level, head) from its halves' keys: sigmoid(u . (k1 - k2)), 1/2 without a gate.
fn pyramid_gate_weight(params: &[f32], gate: Option<usize>, level: usize, heads: usize, h: usize, hd: usize, k1: &[f32], k2: &[f32]) -> (f32, usize) {
    match gate {
        None => (0.5, 0),
        Some(off) => {
            let u = off + ((level.min(PYRAMID_GATE_LEVELS) - 1) * heads + h) * 2 * hd;
            let z: f32 = (0..2 * hd).map(|d| params[u + d] * (k1[d] - k2[d])).sum();
            (1.0 / (1.0 + (-z).exp()), u)
        }
    }
}

/// Complex scale `c_h` of head h (1 without a scale).
fn head_scale(params: &[f32], scale: Option<usize>, heads: usize, h: usize) -> (f32, f32) {
    scale.map_or((1.0, 0.0), |off| (params[off + h], params[off + heads + h]))
}

/// Frequency `base^(-j / hd)` of channel j of the value phase.
pub fn phase_frequency(base: f32, j: usize, hd: usize) -> f64 {
    (base as f64).powf(-(j as f64) / hd as f64)
}

fn sigmoid(t: f32) -> f32 {
    if t >= 0.0 {
        1.0 / (1.0 + (-t).exp())
    } else {
        let e = t.exp();
        e / (1.0 + e)
    }
}

fn silu(t: f32) -> f32 {
    t * sigmoid(t)
}

fn silu_derivative(t: f32) -> f32 {
    let s = sigmoid(t);
    s * (1.0 + t * (1.0 - s))
}

/// Smallest n * k for which a single-row product takes the parallel matrix-vector path.
const GEMV_PARALLEL: usize = 1 << 16;

/// c = alpha a op(B) + beta c for one row `a` (length k); `b` starts at the first element of B and `c` has n entries.
/// With `trans_b`, column j of op(B) is the contiguous row j of B (a dot product per output); otherwise row r of B
/// is added with weight a[r] to a block of outputs.
fn gemv(g: &Gemm, a: &[f32], b: &[f32], c: &mut [f32]) {
    const BLOCK: usize = 256;
    c.par_chunks_mut(BLOCK).enumerate().for_each(|(block, out)| {
        let j0 = block * BLOCK;
        let mut acc = [0f32; BLOCK];
        let acc = &mut acc[..out.len()];
        if g.trans_b {
            for (jj, s) in acc.iter_mut().enumerate() {
                let row = &b[(j0 + jj) * g.ldb..(j0 + jj) * g.ldb + g.k];
                // Eight partial sums so the compiler can vectorize without reassociating one sum.
                let mut part = [0f32; 8];
                let (chunks, rest) = (row.chunks_exact(8), row.len() / 8 * 8);
                for (r, x) in chunks.zip(a.chunks_exact(8)) {
                    for l in 0..8 {
                        part[l] += r[l] * x[l];
                    }
                }
                let mut sum: f32 = part.iter().sum();
                for l in rest..g.k {
                    sum += row[l] * a[l];
                }
                *s = sum;
            }
        } else {
            for (r, &x) in a.iter().enumerate() {
                let row = &b[r * g.ldb + j0..r * g.ldb + j0 + out.len()];
                for (s, v) in acc.iter_mut().zip(row) {
                    *s += x * v;
                }
            }
        }
        for (o, s) in out.iter_mut().zip(acc.iter()) {
            *o = if g.beta == 0.0 { g.alpha * s } else { g.alpha * s + g.beta * *o };
        }
    });
}

impl Backend for CpuBackend {
    type Buf = Vec<f32>;
    type Ids = Vec<u32>;

    fn zeros(&self, len: usize) -> Vec<f32> {
        vec![0.0; len]
    }
    fn upload(&self, data: &[f32]) -> Vec<f32> {
        data.to_vec()
    }
    fn download(&self, buf: &Vec<f32>) -> Vec<f32> {
        buf.clone()
    }
    fn upload_ids(&self, ids: &[u32]) -> Vec<u32> {
        ids.to_vec()
    }
    fn len(&self, buf: &Vec<f32>) -> usize {
        buf.len()
    }

    fn fill(&self, buf: &mut Vec<f32>, off: usize, len: usize, value: f32) {
        buf[off..off + len].fill(value);
    }
    fn copy(&self, src: &Vec<f32>, src_off: usize, dst: &mut Vec<f32>, dst_off: usize, len: usize) {
        dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
    }
    fn axpy(&self, alpha: f32, src: &Vec<f32>, dst: &mut Vec<f32>, len: usize) {
        dst[..len].par_iter_mut().zip(&src[..len]).for_each(|(d, s)| *d += alpha * s);
    }
    fn scale(&self, buf: &mut Vec<f32>, len: usize, alpha: f32) {
        buf[..len].par_iter_mut().for_each(|v| *v *= alpha);
    }
    fn sum_squares(&self, buf: &Vec<f32>, len: usize) -> f64 {
        buf[..len].par_iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }
    fn all_finite(&self, buf: &Vec<f32>, len: usize) -> bool {
        buf[..len].par_iter().all(|v| v.is_finite())
    }

    fn gemm(&self, g: &Gemm, a: &Vec<f32>, b: &Vec<f32>, c: &mut Vec<f32>) {
        // Row-major element (i, j) of a stored matrix is at i * ld + j; a transposed operand swaps the strides.
        let (rsa, csa) = if g.trans_a { (1, g.lda as isize) } else { (g.lda as isize, 1) };
        let (rsb, csb) = if g.trans_b { (1, g.ldb as isize) } else { (g.ldb as isize, 1) };
        for i in 0..g.batch {
            let (ao, bo, co) = (g.a_off + i * g.stride_a, g.b_off + i * g.stride_b, g.c_off + i * g.stride_c);
            // The extent each operand touches, so that the slices below are bounds-checked once.
            let a_end = ao + if g.trans_a { (g.k - 1) * g.lda + g.m } else { (g.m - 1) * g.lda + g.k };
            let b_end = bo + if g.trans_b { (g.n - 1) * g.ldb + g.k } else { (g.k - 1) * g.ldb + g.n };
            let c_end = co + (g.m - 1) * g.ldc + g.n;
            assert!(a_end <= a.len() && b_end <= b.len() && c_end <= c.len(), "gemm out of bounds: {g:?}");
            if g.m == 1 && !g.trans_a && g.n * g.k >= GEMV_PARALLEL {
                // One row (the head of a generated token): matrixmultiply packs B for a single row and runs at
                // a fraction of the memory bandwidth; a parallel matrix-vector product over the columns does not.
                gemv(g, &a[ao..ao + g.k], &b[bo..b_end], &mut c[co..co + g.n]);
                continue;
            }
            unsafe {
                matrixmultiply::sgemm(
                    g.m,
                    g.k,
                    g.n,
                    g.alpha,
                    a.as_ptr().add(ao),
                    rsa,
                    csa,
                    b.as_ptr().add(bo),
                    rsb,
                    csb,
                    g.beta,
                    c.as_mut_ptr().add(co),
                    g.ldc as isize,
                    1,
                );
            }
        }
    }

    fn build_block(&self, params: &Vec<f32>, re_off: usize, im_off: usize, k: usize, n: usize, out: &mut Vec<f32>) {
        let (wr, wi) = (&params[re_off..re_off + k * n], &params[im_off..im_off + k * n]);
        out[..4 * k * n].par_chunks_mut(2 * n).enumerate().for_each(|(row, o)| {
            let (src, top) = (row % k, row < k);
            for j in 0..n {
                let (r, i) = (wr[src * n + j], wi[src * n + j]);
                // [[Wr, Wi], [-Wi, Wr]]
                (o[j], o[n + j]) = if top { (r, i) } else { (-i, r) };
            }
        });
    }

    fn fold_block_grad(&self, block_grad: &Vec<f32>, k: usize, n: usize, grads: &mut Vec<f32>, re_off: usize, im_off: usize) {
        let g = block_grad;
        for row in 0..k {
            for j in 0..n {
                let (g11, g12) = (g[row * 2 * n + j], g[row * 2 * n + n + j]);
                let (g21, g22) = (g[(k + row) * 2 * n + j], g[(k + row) * 2 * n + n + j]);
                grads[re_off + row * n + j] += g11 + g22;
                grads[im_off + row * n + j] += g12 - g21;
            }
        }
    }

    fn add_row_vector(&self, y: &mut Vec<f32>, rows: usize, cols: usize, params: &Vec<f32>, off: usize) {
        let v = &params[off..off + cols];
        y[..rows * cols].par_chunks_mut(cols).for_each(|row| row.iter_mut().zip(v).for_each(|(y, b)| *y += b));
    }

    fn column_sums(&self, dy: &Vec<f32>, rows: usize, cols: usize, grads: &mut Vec<f32>, off: usize) {
        let sums = dy[..rows * cols].par_chunks(cols).fold(|| vec![0.0f64; cols], |mut acc, row| {
            acc.iter_mut().zip(row).for_each(|(a, v)| *a += *v as f64);
            acc
        });
        let total = sums.reduce(|| vec![0.0f64; cols], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        });
        grads[off..off + cols].iter_mut().zip(total).for_each(|(g, s)| *g += s as f32);
    }

    fn layer_norm(&self, x: &Vec<f32>, rows: usize, w: usize, eps: f32, center: bool, params: &Vec<f32>, gamma_off: usize, beta_off: usize, y: &mut Vec<f32>, stats: &mut Vec<f32>) {
        let (gamma, beta) = (&params[gamma_off..gamma_off + 2 * w], &params[beta_off..beta_off + 2 * w]);
        y[..rows * 2 * w].par_chunks_mut(2 * w).zip(stats[..rows * 3].par_chunks_mut(3)).enumerate().for_each(|(r, (yr, st))| {
            let xr = &x[r * 2 * w..(r + 1) * 2 * w];
            let (mut mre, mut mim) = (0.0f32, 0.0f32);
            for j in 0..w {
                mre += xr[j];
                mim += xr[w + j];
            }
            (mre, mim) = if center { (mre / w as f32, mim / w as f32) } else { (0.0, 0.0) };
            let mut var = 0.0f32;
            for j in 0..w {
                let (dr, di) = (xr[j] - mre, xr[w + j] - mim);
                var += dr * dr + di * di;
            }
            let rstd = 1.0 / (var / w as f32 + eps).sqrt();
            for j in 0..w {
                let (hr, hi) = ((xr[j] - mre) * rstd, (xr[w + j] - mim) * rstd);
                let (gr, gi) = (gamma[j], gamma[w + j]);
                yr[j] = hr * gr - hi * gi + beta[j];
                yr[w + j] = hr * gi + hi * gr + beta[w + j];
            }
            st.copy_from_slice(&[mre, mim, rstd]);
        });
    }

    fn layer_norm_backward(&self, x: &Vec<f32>, stats: &Vec<f32>, dy: &Vec<f32>, rows: usize, w: usize, center: bool, params: &Vec<f32>, gamma_off: usize, dx: &mut Vec<f32>, grads: &mut Vec<f32>, dgamma_off: usize, dbeta_off: usize) {
        // With x_hat = (x - mu) / sigma and u = G conj(gamma) (complex_layer_norm::layer_norm_row_backward):
        // dx = (u - mean(u)) / sigma - x_hat * S / (n sigma) with S = sum Re(conj(u) x_hat),
        // dgamma = G conj(x_hat), dbeta = G.
        let gamma = &params[gamma_off..gamma_off + 2 * w];
        let partial = dx[..rows * 2 * w]
            .par_chunks_mut(2 * w)
            .enumerate()
            .fold(
                || vec![0.0f64; 4 * w],
                |mut acc, (r, dxr)| {
                    let (xr, g) = (&x[r * 2 * w..(r + 1) * 2 * w], &dy[r * 2 * w..(r + 1) * 2 * w]);
                    let (mre, mim, rstd) = (stats[3 * r], stats[3 * r + 1], stats[3 * r + 2]);
                    let (mut ure_mean, mut uim_mean, mut s) = (0.0f32, 0.0f32, 0.0f32);
                    for j in 0..w {
                        let (gr, gi, gmr, gmi) = (g[j], g[w + j], gamma[j], gamma[w + j]);
                        let (ur, ui) = (gr * gmr + gi * gmi, gi * gmr - gr * gmi);
                        let (hr, hi) = ((xr[j] - mre) * rstd, (xr[w + j] - mim) * rstd);
                        ure_mean += ur;
                        uim_mean += ui;
                        s += ur * hr + ui * hi;
                        // dgamma = G conj(x_hat), dbeta = G
                        acc[j] += (gr * hr + gi * hi) as f64;
                        acc[w + j] += (gi * hr - gr * hi) as f64;
                        acc[2 * w + j] += gr as f64;
                        acc[3 * w + j] += gi as f64;
                    }
                    (ure_mean, uim_mean) = if center { (ure_mean / w as f32, uim_mean / w as f32) } else { (0.0, 0.0) };
                    let c = s / w as f32;
                    for j in 0..w {
                        let (gr, gi, gmr, gmi) = (g[j], g[w + j], gamma[j], gamma[w + j]);
                        let (ur, ui) = (gr * gmr + gi * gmi, gi * gmr - gr * gmi);
                        let (hr, hi) = ((xr[j] - mre) * rstd, (xr[w + j] - mim) * rstd);
                        dxr[j] = (ur - ure_mean - hr * c) * rstd;
                        dxr[w + j] = (ui - uim_mean - hi * c) * rstd;
                    }
                    acc
                },
            )
            .reduce(|| vec![0.0f64; 4 * w], |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                a
            });
        for j in 0..2 * w {
            grads[dgamma_off + j] += partial[j] as f32;
            grads[dbeta_off + j] += partial[2 * w + j] as f32;
        }
    }

    fn rope_to_heads(&self, src: &Vec<f32>, src_ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut Vec<f32>) {
        let dst_ld = 2 * heads * head_dim;
        dst[..rows * dst_ld].par_chunks_mut(dst_ld).enumerate().for_each(|(r, out)| {
            let s = &src[r * src_ld..(r + 1) * src_ld];
            let position = r % seq_len;
            for h in 0..heads {
                for i in 0..head_dim / 2 {
                    let (cos, sin) = { let a = rope.angle(position, i, head_dim); (a.cos(), a.sin()) };
                    for (part, off) in [(0, re_off), (1, im_off)] {
                        let (e, o) = (s[off + h * head_dim + 2 * i], s[off + h * head_dim + 2 * i + 1]);
                        let base = h * 2 * head_dim + part * head_dim + 2 * i;
                        out[base] = e * cos - o * sin;
                        out[base + 1] = e * sin + o * cos;
                    }
                }
            }
        });
    }

    fn rope_from_heads(&self, src: &Vec<f32>, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut Vec<f32>, dst_ld: usize, re_off: usize, im_off: usize) {
        let src_ld = 2 * heads * head_dim;
        dst[..rows * dst_ld].par_chunks_mut(dst_ld).enumerate().for_each(|(r, out)| {
            let s = &src[r * src_ld..(r + 1) * src_ld];
            let position = r % seq_len;
            for h in 0..heads {
                for i in 0..head_dim / 2 {
                    let (cos, sin) = { let a = rope.angle(position, i, head_dim); (a.cos(), a.sin()) };
                    for (part, off) in [(0, re_off), (1, im_off)] {
                        let base = h * 2 * head_dim + part * head_dim + 2 * i;
                        let (e, o) = (s[base], s[base + 1]);
                        // The transpose of the rotation: rotation by -angle.
                        out[off + h * head_dim + 2 * i] = e * cos + o * sin;
                        out[off + h * head_dim + 2 * i + 1] = -e * sin + o * cos;
                    }
                }
            }
        });
    }

    fn softmax_window(&self, s: &mut Vec<f32>, groups: usize, t: usize, window: usize) {
        s[..groups * t * t].par_chunks_mut(t).enumerate().for_each(|(row, values)| {
            let i = row % t;
            let first = i.saturating_sub(window);
            let max = values[first..=i].iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
            let mut sum = 0.0f32;
            for (j, v) in values.iter_mut().enumerate() {
                *v = if j >= first && j <= i { (*v - max).exp() } else { 0.0 };
                sum += *v;
            }
            values.iter_mut().for_each(|v| *v /= sum);
        });
    }

    fn softmax_band(&self, s: &mut Vec<f32>, rows: usize, n: usize, t: usize, chunk: usize, window: usize) {
        s[..rows * n].par_chunks_mut(n).enumerate().for_each(|(row, values)| {
            let i = row % t;
            let ks = (i / chunk).max(1).saturating_sub(1) * chunk;
            let visible = |jj: usize| {
                let j = ks + jj;
                j <= i && j + window >= i
            };
            let max = (0..n).filter(|&jj| visible(jj)).fold(f32::NEG_INFINITY, |m, jj| m.max(values[jj]));
            let mut sum = 0.0f32;
            for (jj, v) in values.iter_mut().enumerate() {
                *v = if visible(jj) { (*v - max).exp() } else { 0.0 };
                sum += *v;
            }
            values.iter_mut().for_each(|v| *v /= sum);
        });
    }

    fn softmax_band_backward(&self, p: &Vec<f32>, dp: &mut Vec<f32>, rows: usize, n: usize) {
        dp[..rows * n].par_chunks_mut(n).enumerate().for_each(|(row, d)| {
            let pr = &p[row * n..(row + 1) * n];
            let dot: f32 = pr.iter().zip(d.iter()).map(|(p, d)| p * d).sum();
            d.iter_mut().zip(pr).for_each(|(d, p)| *d = p * (*d - dot));
        });
    }

    fn softmax_window_backward(&self, p: &Vec<f32>, dp: &mut Vec<f32>, groups: usize, t: usize) {
        dp[..groups * t * t].par_chunks_mut(t).enumerate().for_each(|(row, d)| {
            let pr = &p[row * t..(row + 1) * t];
            let dot: f32 = pr.iter().zip(d.iter()).map(|(p, d)| p * d).sum();
            d.iter_mut().zip(pr).for_each(|(d, p)| *d = p * (*d - dot));
        });
    }

    fn normalize_window(&self, s: &mut Vec<f32>, groups: usize, t: usize, window: usize, eps: f32, sums: &mut Vec<f32>) {
        s[..groups * t * t].par_chunks_mut(t).zip(sums[..groups * t].par_iter_mut()).enumerate().for_each(|(row, (values, sum_out))| {
            let i = row % t;
            let first = i.saturating_sub(window);
            let mut sum = eps;
            for (j, v) in values.iter_mut().enumerate() {
                if j < first || j > i {
                    *v = 0.0;
                }
                sum += *v;
            }
            values.iter_mut().for_each(|v| *v /= sum);
            *sum_out = sum;
        });
    }

    fn normalize_window_backward(&self, p: &Vec<f32>, sums: &Vec<f32>, dp: &mut Vec<f32>, groups: usize, t: usize, window: usize) {
        dp[..groups * t * t].par_chunks_mut(t).enumerate().for_each(|(row, d)| {
            let (i, pr) = (row % t, &p[row * t..(row + 1) * t]);
            let first = i.saturating_sub(window);
            let dot: f32 = pr.iter().zip(d.iter()).map(|(p, d)| p * d).sum();
            for (j, dj) in d.iter_mut().enumerate() {
                *dj = if j >= first && j <= i { (*dj - dot) / sums[row] } else { 0.0 };
            }
        });
    }

    fn attention_distill(&self, p: &Vec<f32>, a: &Vec<f32>, groups: usize, t: usize, window: usize, scale: f32, d_a: &mut Vec<f32>) -> f64 {
        d_a[..groups * t * t]
            .par_chunks_mut(t)
            .enumerate()
            .map(|(row, d)| {
                let i = row % t;
                let first = i.saturating_sub(window);
                let (pr, ar) = (&p[row * t..(row + 1) * t], &a[row * t..(row + 1) * t]);
                let mut loss = 0.0f64;
                for (j, dj) in d.iter_mut().enumerate() {
                    *dj = 0.0;
                    if j >= first && j <= i && pr[j] > 0.0 {
                        let student = ar[j] + DISTILL_FLOOR;
                        loss += pr[j] as f64 * (pr[j] as f64 / student as f64).ln();
                        *dj = -scale * pr[j] / student;
                    }
                }
                loss
            })
            .sum()
    }

    fn hedgehog_features(&self, u: &Vec<f32>, rows: usize, heads: usize, hd: usize, phi: &mut Vec<f32>) {
        let n = 2 * hd;
        phi[..rows * heads * 2 * n].par_chunks_mut(2 * n).enumerate().for_each(|(rh, out)| {
            let x = &u[rh * n..(rh + 1) * n];
            for (sign, half) in [(1.0f32, 0), (-1.0f32, n)] {
                let max = x.iter().fold(f32::NEG_INFINITY, |m, v| m.max(sign * v));
                let mut sum = 0.0f32;
                for (o, v) in out[half..half + n].iter_mut().zip(x) {
                    *o = (sign * v - max).exp();
                    sum += *o;
                }
                out[half..half + n].iter_mut().for_each(|o| *o /= sum);
            }
        });
    }

    fn hedgehog_features_backward(&self, phi: &Vec<f32>, d_phi: &Vec<f32>, rows: usize, heads: usize, hd: usize, d_u: &mut Vec<f32>) {
        let n = 2 * hd;
        d_u[..rows * heads * n].par_chunks_mut(n).enumerate().for_each(|(rh, du)| {
            du.fill(0.0);
            for (sign, half) in [(1.0f32, 0), (-1.0f32, n)] {
                let (p, g) = (&phi[rh * 2 * n + half..rh * 2 * n + half + n], &d_phi[rh * 2 * n + half..rh * 2 * n + half + n]);
                let dot: f32 = p.iter().zip(g).map(|(p, g)| p * g).sum();
                for ((d, p), g) in du.iter_mut().zip(p).zip(g) {
                    *d += sign * p * (g - dot);
                }
            }
        });
    }

    fn attention_residual(&self, x: &Vec<f32>, att: &Vec<f32>, rows: usize, w: usize, beta: f32, y: &mut Vec<f32>) {
        y[..rows * 2 * w].par_chunks_mut(2 * w).enumerate().for_each(|(r, yr)| {
            for j in 0..w {
                yr[j] = x[r * 2 * w + j] + beta * att[r * w + j];
                yr[w + j] = x[r * 2 * w + w + j];
            }
        });
    }

    fn real_part_scaled(&self, dy: &Vec<f32>, rows: usize, w: usize, beta: f32, out: &mut Vec<f32>) {
        out[..rows * w].par_chunks_mut(w).enumerate().for_each(|(r, o)| {
            for j in 0..w {
                o[j] = beta * dy[r * 2 * w + j];
            }
        });
    }

    fn gated(&self, h: &Vec<f32>, rows: usize, hidden: usize, g: &mut Vec<f32>) {
        g[..rows * 2 * hidden].par_chunks_mut(2 * hidden).enumerate().for_each(|(r, gr)| {
            let hr = &h[r * 4 * hidden..(r + 1) * 4 * hidden];
            for j in 0..hidden {
                let (ar, br, ai, bi) = (hr[j], hr[hidden + j], hr[2 * hidden + j], hr[3 * hidden + j]);
                let (sr, si) = (silu(br), silu(bi));
                gr[j] = ar * sr - ai * si;
                gr[hidden + j] = ar * si + ai * sr;
            }
        });
    }

    fn gated_backward(&self, h: &Vec<f32>, dg: &Vec<f32>, rows: usize, hidden: usize, dh: &mut Vec<f32>) {
        // complex_layer_norm::gated_backward: da = g conj(s), db = (Re(u) silu'(br), Im(u) silu'(bi)), u = g conj(a).
        dh[..rows * 4 * hidden].par_chunks_mut(4 * hidden).enumerate().for_each(|(r, d)| {
            let hr = &h[r * 4 * hidden..(r + 1) * 4 * hidden];
            let gr = &dg[r * 2 * hidden..(r + 1) * 2 * hidden];
            for j in 0..hidden {
                let (ar, br, ai, bi) = (hr[j], hr[hidden + j], hr[2 * hidden + j], hr[3 * hidden + j]);
                let (gre, gim) = (gr[j], gr[hidden + j]);
                let (sr, si) = (silu(br), silu(bi));
                d[j] = gre * sr + gim * si;
                d[2 * hidden + j] = gim * sr - gre * si;
                let (ur, ui) = (gre * ar + gim * ai, gim * ar - gre * ai);
                d[hidden + j] = ur * silu_derivative(br);
                d[3 * hidden + j] = ui * silu_derivative(bi);
            }
        });
    }

    fn leaky_residual(&self, o: &Vec<f32>, x: &Vec<f32>, rows: usize, w: usize, beta: f32, slope: f32, y: &mut Vec<f32>) {
        y[..rows * 2 * w].par_chunks_mut(2 * w).enumerate().for_each(|(r, yr)| {
            for j in 0..w {
                let (or, oi) = (o[r * 2 * w + j], o[r * 2 * w + w + j]);
                let f = if or > 0.0 { beta } else { beta * slope };
                yr[j] = x[r * 2 * w + j] + f * or;
                yr[w + j] = x[r * 2 * w + w + j] + f * oi;
            }
        });
    }

    fn leaky_residual_backward(&self, o: &Vec<f32>, dy: &Vec<f32>, rows: usize, w: usize, beta: f32, slope: f32, d_o: &mut Vec<f32>) {
        d_o[..rows * 2 * w].par_chunks_mut(2 * w).enumerate().for_each(|(r, d)| {
            for j in 0..w {
                let f = if o[r * 2 * w + j] > 0.0 { beta } else { beta * slope };
                d[j] = f * dy[r * 2 * w + j];
                d[w + j] = f * dy[r * 2 * w + w + j];
            }
        });
    }

    fn wavelet_conv(&self, v: &Vec<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Vec<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&Vec<f32>, usize)>, z: &mut Vec<f32>) {
        let out: Vec<(usize, Vec<(f32, f32)>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let t = r % seq_len;
                let mut row = vec![(0.0f32, 0.0f32); w];
                for s in 0..scales {
                    let g = gate_value(gates, r, s);
                    let y = scale_sum(v, ld, re_off, im_off, w, params, taps_re, taps_im, taps, r, t, s);
                    for (acc, (yr, yi)) in row.iter_mut().zip(y) {
                        acc.0 += g * yr;
                        acc.1 += g * yi;
                    }
                }
                (r, row)
            })
            .collect();
        for (r, row) in out {
            for (j, (zr, zi)) in row.into_iter().enumerate() {
                z[r * ld + re_off + j] = zr;
                z[r * ld + im_off + j] = zi;
            }
        }
    }

    fn wavelet_conv_backward_input(&self, dz: &Vec<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Vec<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&Vec<f32>, usize)>, dv: &mut Vec<f32>) {
        let out: Vec<(usize, Vec<(f32, f32)>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let t = r % seq_len;
                let mut row = vec![(0.0f32, 0.0f32); w];
                for s in 0..scales {
                    for k in 0..taps {
                        let lag = k << s;
                        if t + lag >= seq_len {
                            break;
                        }
                        let g = gate_value(gates, r + lag, s);
                        let src = (r + lag) * ld;
                        let c = (s * taps + k) * w;
                        for (j, acc) in row.iter_mut().enumerate() {
                            // g dz * conj(c)
                            let (cr, ci) = (params[taps_re + c + j], params[taps_im + c + j]);
                            let (gr, gi) = (g * dz[src + re_off + j], g * dz[src + im_off + j]);
                            acc.0 += gr * cr + gi * ci;
                            acc.1 += gi * cr - gr * ci;
                        }
                    }
                }
                (r, row)
            })
            .collect();
        for (r, row) in out {
            for (j, (a, b)) in row.into_iter().enumerate() {
                dv[r * ld + re_off + j] = a;
                dv[r * ld + im_off + j] = b;
            }
        }
    }

    fn wavelet_conv_backward_taps(&self, dz: &Vec<f32>, v: &Vec<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, scales: usize, taps: usize, gates: Option<(&Vec<f32>, usize)>, grads: &mut Vec<f32>, taps_re: usize, taps_im: usize) {
        let sums: Vec<(f64, f64)> = (0..scales * taps * w)
            .into_par_iter()
            .map(|idx| {
                let (s, k, j) = (idx / (taps * w), (idx / w) % taps, idx % w);
                let lag = k << s;
                let (mut ar, mut ai) = (0.0f64, 0.0f64);
                for r in 0..rows {
                    if r % seq_len < lag {
                        continue;
                    }
                    // g dz * conj(v)
                    let g = gate_value(gates, r, s) as f64;
                    let (gr, gi) = (g * dz[r * ld + re_off + j] as f64, g * dz[r * ld + im_off + j] as f64);
                    let (vr, vi) = (v[(r - lag) * ld + re_off + j] as f64, v[(r - lag) * ld + im_off + j] as f64);
                    ar += gr * vr + gi * vi;
                    ai += gi * vr - gr * vi;
                }
                (ar, ai)
            })
            .collect();
        for (idx, (ar, ai)) in sums.into_iter().enumerate() {
            grads[taps_re + idx] += ar as f32;
            grads[taps_im + idx] += ai as f32;
        }
    }

    fn wavelet_conv_backward_gates(&self, dz: &Vec<f32>, v: &Vec<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Vec<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: (&Vec<f32>, usize), d_gates: &mut Vec<f32>) {
        let out: Vec<Vec<f32>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let t = r % seq_len;
                (0..scales)
                    .map(|s| {
                        let y = scale_sum(v, ld, re_off, im_off, w, params, taps_re, taps_im, taps, r, t, s);
                        let dot: f64 = y.iter().enumerate().map(|(j, (yr, yi))| (dz[r * ld + re_off + j] * yr + dz[r * ld + im_off + j] * yi) as f64).sum();
                        let g = gate_value(Some(gates), r, s);
                        (dot * (g * (1.0 - 0.5 * g)) as f64) as f32
                    })
                    .collect()
            })
            .collect();
        for (r, row) in out.into_iter().enumerate() {
            d_gates[r * gates.1..r * gates.1 + scales].copy_from_slice(&row);
        }
    }

    fn head_norm(&self, x: &Vec<f32>, rows: usize, heads: usize, hd: usize, eps: f32, params: &Vec<f32>, scale: Option<usize>, y: &mut Vec<f32>, stats: &mut Vec<f32>) {
        y[..rows * heads * 2 * hd].par_chunks_mut(2 * hd).zip(stats[..rows * heads].par_iter_mut()).enumerate().for_each(|(b, (yb, st))| {
            let xb = &x[b * 2 * hd..(b + 1) * 2 * hd];
            let ms: f64 = xb.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / hd as f64;
            let rstd = (1.0 / (ms + eps as f64).sqrt()) as f32;
            let (cr, ci) = head_scale(params, scale, heads, b % heads);
            for j in 0..hd {
                let (nr, ni) = (xb[j] * rstd, xb[hd + j] * rstd);
                yb[j] = cr * nr - ci * ni;
                yb[hd + j] = cr * ni + ci * nr;
            }
            *st = rstd;
        });
    }

    fn head_norm_backward(&self, x: &Vec<f32>, stats: &Vec<f32>, dy: &Vec<f32>, rows: usize, heads: usize, hd: usize, params: &Vec<f32>, scale: Option<usize>, dx: &mut Vec<f32>, grads: &mut Vec<f32>) {
        // n = x rstd, y = c n: dn = conj(c) dy, dx = (dn - n sum(dn . n) / hd) rstd, dc = sum dy conj(n).
        let dc: Vec<(f64, f64)> = dx[..rows * heads * 2 * hd]
            .par_chunks_mut(2 * hd)
            .enumerate()
            .map(|(b, d)| {
                let (xb, g, rstd) = (&x[b * 2 * hd..(b + 1) * 2 * hd], &dy[b * 2 * hd..(b + 1) * 2 * hd], stats[b]);
                let (cr, ci) = head_scale(params, scale, heads, b % heads);
                let dn: Vec<(f32, f32)> = (0..hd).map(|j| (g[j] * cr + g[hd + j] * ci, g[hd + j] * cr - g[j] * ci)).collect();
                let s: f32 = (0..hd).map(|j| dn[j].0 * xb[j] * rstd + dn[j].1 * xb[hd + j] * rstd).sum::<f32>() / hd as f32;
                let (mut ar, mut ai) = (0.0f64, 0.0f64);
                for j in 0..hd {
                    let (nr, ni) = (xb[j] * rstd, xb[hd + j] * rstd);
                    d[j] = (dn[j].0 - nr * s) * rstd;
                    d[hd + j] = (dn[j].1 - ni * s) * rstd;
                    ar += (g[j] * nr + g[hd + j] * ni) as f64;
                    ai += (g[hd + j] * nr - g[j] * ni) as f64;
                }
                (ar, ai)
            })
            .collect();
        if let Some(off) = scale {
            for (b, (ar, ai)) in dc.into_iter().enumerate() {
                grads[off + b % heads] += ar as f32;
                grads[off + heads + b % heads] += ai as f32;
            }
        }
    }

    fn phase_rotate(&self, buf: &mut Vec<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, base: f32, sign: f32) {
        buf.par_chunks_mut(ld).take(rows).enumerate().for_each(|(r, row)| {
            let position = (r % seq_len) as f64;
            for j in 0..hd {
                let a = sign as f64 * position * phase_frequency(base, j, hd);
                let (cos, sin) = (a.cos() as f32, a.sin() as f32);
                for h in 0..heads {
                    let c = h * hd + j;
                    let (vr, vi) = (row[re_off + c], row[im_off + c]);
                    row[re_off + c] = vr * cos - vi * sin;
                    row[im_off + c] = vr * sin + vi * cos;
                }
            }
        });
    }

    fn bayes_scan(&self, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, _chunk: usize, params: &Vec<f32>, decay_off: usize, out: &mut Vec<f32>, _states: &mut Vec<f32>, _scratch: &mut Vec<f32>) {
        let w = heads * hd;
        let results: Vec<(usize, usize, Vec<(f32, f32)>)> = (0..rows / seq_len * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let lam = bayes_decay(params, decay_off, w, h, hd);
                let mut st = vec![(0.0f32, 0.0f32); hd * hd];
                let mut res = vec![(0.0f32, 0.0f32); seq_len * hd];
                for t in 0..seq_len {
                    let r = s * seq_len + t;
                    let (fq, fk) = bayes_features(theta, r, ld, w, h, hd);
                    bayes_step(&mut st, &lam, &fk, v, r, ld, w, h, hd);
                    for j in 0..hd {
                        // N = Σ_m conj(φq[m]) S[m, j]
                        let (mut nr, mut ni) = (0.0f32, 0.0f32);
                        for m in 0..hd {
                            let ((qr, qi), (sr, si)) = (fq[m], st[m * hd + j]);
                            nr += qr * sr + qi * si;
                            ni += qr * si - qi * sr;
                        }
                        res[t * hd + j] = (nr, ni);
                    }
                }
                (s, h, res)
            })
            .collect();
        for (s, h, res) in results {
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for j in 0..hd {
                    out[r * ld + h * hd + j] = res[t * hd + j].0;
                    out[r * ld + 2 * w + h * hd + j] = res[t * hd + j].1;
                }
            }
        }
    }

    fn bayes_scan_backward(&self, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Vec<f32>, decay_off: usize, d_out: &Vec<f32>, states: &Vec<f32>, scratch: &mut Vec<f32>, d_theta: &mut Vec<f32>, d_v: &mut Vec<f32>, grads: &mut Vec<f32>) {
        // Buffers sized as the GPU needs them (unused here), so that a wrong size shows up in the CPU tests.
        let seqs = rows / seq_len;
        assert!(scratch.len() >= super::backend::bayes_scratch_len(seqs, heads, hd, seq_len, chunk), "bayes_scan_backward: scratch too small");
        assert!(states.len() >= seqs * heads * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_scan_backward: states too small");
        let w = heads * hd;
        // Per sequence and head: dθq, dθk (seq_len x hd each), dv (seq_len x hd complex), dλ (hd complex).
        type Out = (usize, usize, Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f64, f64)>);
        let results: Vec<Out> = (0..rows / seq_len * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let lam = bayes_decay(params, decay_off, w, h, hd);
                // All states S_t, recomputed.
                let mut states = vec![(0.0f32, 0.0f32); seq_len * hd * hd];
                let mut st = vec![(0.0f32, 0.0f32); hd * hd];
                for t in 0..seq_len {
                    let r = s * seq_len + t;
                    let (_, fk) = bayes_features(theta, r, ld, w, h, hd);
                    bayes_step(&mut st, &lam, &fk, v, r, ld, w, h, hd);
                    states[t * hd * hd..(t + 1) * hd * hd].copy_from_slice(&st);
                }
                let (mut dq, mut dk) = (vec![0.0f32; seq_len * hd], vec![0.0f32; seq_len * hd]);
                let mut dv = vec![(0.0f32, 0.0f32); seq_len * hd];
                let mut dlam = vec![(0.0f64, 0.0f64); hd];
                let mut big_r = vec![(0.0f32, 0.0f32); hd * hd];
                let zero = vec![(0.0f32, 0.0f32); hd * hd];
                for t in (0..seq_len).rev() {
                    let r = s * seq_len + t;
                    let (fq, fk) = bayes_features(theta, r, ld, w, h, hd);
                    let cur = &states[t * hd * hd..(t + 1) * hd * hd];
                    let prev = if t > 0 { &states[(t - 1) * hd * hd..t * hd * hd] } else { &zero[..] };
                    let dn: Vec<(f32, f32)> = (0..hd).map(|j| (d_out[r * ld + h * hd + j], d_out[r * ld + 2 * w + h * hd + j])).collect();
                    let vt: Vec<(f32, f32)> = (0..hd).map(|j| (v[r * ld + h * hd + j], v[r * ld + 2 * w + h * hd + j])).collect();
                    for m in 0..hd {
                        let ((lr, li), (qr, qi)) = (lam[m], fq[m]);
                        let (mut gqr, mut gqi, mut gkr, mut gki) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for j in 0..hd {
                            let i = m * hd + j;
                            let ((rr, ri), (gr, gi)) = (big_r[i], dn[j]);
                            // R = conj(λ) R + dN φq
                            let nr = lr * rr + li * ri + gr * qr - gi * qi;
                            let ni = lr * ri - li * rr + gr * qi + gi * qr;
                            big_r[i] = (nr, ni);
                            // dφq += conj(dN) S_t,  dφk += R conj(v),  dλ += R conj(S_{t-1})
                            let (sr, si) = cur[i];
                            gqr += gr * sr + gi * si;
                            gqi += gr * si - gi * sr;
                            let (vr, vi) = vt[j];
                            gkr += nr * vr + ni * vi;
                            gki += ni * vr - nr * vi;
                            let (pr, pi) = prev[i];
                            dlam[m].0 += (nr * pr + ni * pi) as f64;
                            dlam[m].1 += (ni * pr - nr * pi) as f64;
                        }
                        // dθ = Re(conj(dφ) i φ)
                        dq[t * hd + m] = -gqr * qi + gqi * qr;
                        let (kr, ki) = fk[m];
                        dk[t * hd + m] = -gkr * ki + gki * kr;
                    }
                    for j in 0..hd {
                        // dv = Σ_m R conj(φk)
                        let (mut ar, mut ai) = (0.0f32, 0.0f32);
                        for m in 0..hd {
                            let ((rr, ri), (kr, ki)) = (big_r[m * hd + j], fk[m]);
                            ar += rr * kr + ri * ki;
                            ai += ri * kr - rr * ki;
                        }
                        dv[t * hd + j] = (ar, ai);
                    }
                }
                (s, h, dq, dk, dv, dlam)
            })
            .collect();
        for (s, h, dq, dk, dv, dlam) in results {
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for m in 0..hd {
                    d_theta[r * ld + h * hd + m] = dq[t * hd + m];
                    d_theta[r * ld + w + h * hd + m] = dk[t * hd + m];
                    d_v[r * ld + h * hd + m] = dv[t * hd + m].0;
                    d_v[r * ld + 2 * w + h * hd + m] = dv[t * hd + m].1;
                }
            }
            for (m, (gr, gi)) in dlam.into_iter().enumerate() {
                let c = h * hd + m;
                let (a, b) = (params[decay_off + c] as f64, params[decay_off + w + c] as f64);
                let rr = 1.0 / (1.0 + (-a).exp());
                // λ = r e^{ib}: dL/da = Re(conj(dλ) r(1-r) e^{ib}), dL/db = Re(conj(dλ) i λ)
                let (er, ei) = (b.cos(), b.sin());
                grads[decay_off + c] += (rr * (1.0 - rr) * (gr * er + gi * ei)) as f32;
                grads[decay_off + w + c] += (rr * (gr * -ei + gi * er)) as f32;
            }
        }
    }

    fn bayes_delta_scan(&self, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Vec<f32>, decay_off: usize, out: &mut Vec<f32>, states: &mut Vec<f32>, _scratch: &mut Vec<f32>) {
        assert!(states.len() >= rows / seq_len * heads * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_delta_scan: states too small");
        let w = heads * hd;
        let results: Vec<(usize, usize, Vec<(f32, f32)>)> = (0..rows / seq_len * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let lam = bayes_decay(params, decay_off, w, h, hd);
                let mut st = vec![(0.0f32, 0.0f32); hd * hd];
                let mut res = vec![(0.0f32, 0.0f32); seq_len * hd];
                for t in 0..seq_len {
                    let r = s * seq_len + t;
                    delta_step(&mut st, &lam, theta, v, r, ld, w, h, hd);
                    let (fq, _) = bayes_features(theta, r, ld, w, h, hd);
                    for j in 0..hd {
                        let (mut nr, mut ni) = (0.0f32, 0.0f32);
                        for m in 0..hd {
                            let ((qr, qi), (sr, si)) = (fq[m], st[m * hd + j]);
                            nr += qr * sr + qi * si;
                            ni += qr * si - qi * sr;
                        }
                        res[t * hd + j] = (nr, ni);
                    }
                }
                (s, h, res)
            })
            .collect();
        for (s, h, res) in results {
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for j in 0..hd {
                    out[r * ld + h * hd + j] = res[t * hd + j].0;
                    out[r * ld + 2 * w + h * hd + j] = res[t * hd + j].1;
                }
            }
        }
    }

    fn bayes_delta_scan_backward(&self, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Vec<f32>, decay_off: usize, d_out: &Vec<f32>, states: &Vec<f32>, scratch: &mut Vec<f32>, d_theta: &mut Vec<f32>, d_v: &mut Vec<f32>, grads: &mut Vec<f32>) {
        let seqs = rows / seq_len;
        assert!(scratch.len() >= super::backend::bayes_scratch_len(seqs, heads, hd, seq_len, chunk), "bayes_delta_scan_backward: scratch too small");
        assert!(states.len() >= seqs * heads * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_delta_scan_backward: states too small");
        let w = heads * hd;
        let norm = 1.0 / (hd as f32).sqrt();
        // Per sequence and head: dθq, dθk, dβ-column (seq_len x hd, seq_len x hd, seq_len), dv, dλ.
        type Out = (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f64, f64)>);
        let results: Vec<Out> = (0..seqs * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let lam = bayes_decay(params, decay_off, w, h, hd);
                // All states S_t, recomputed (index t + 1; index 0 is the empty state).
                let mut all = vec![(0.0f32, 0.0f32); (seq_len + 1) * hd * hd];
                let mut st = vec![(0.0f32, 0.0f32); hd * hd];
                for t in 0..seq_len {
                    delta_step(&mut st, &lam, theta, v, s * seq_len + t, ld, w, h, hd);
                    all[(t + 1) * hd * hd..(t + 2) * hd * hd].copy_from_slice(&st);
                }
                let (mut dq, mut dk, mut dz) = (vec![0.0f32; seq_len * hd], vec![0.0f32; seq_len * hd], vec![0.0f32; seq_len]);
                let mut dv = vec![(0.0f32, 0.0f32); seq_len * hd];
                let mut dlam = vec![(0.0f64, 0.0f64); hd];
                // Adjoint of S_t carried from the later steps (conj(λ) G of step t + 1).
                let mut fut = vec![(0.0f32, 0.0f32); hd * hd];
                for t in (0..seq_len).rev() {
                    let r = s * seq_len + t;
                    let (fq, fk) = bayes_features(theta, r, ld, w, h, hd);
                    let kap: Vec<(f32, f32)> = fk.iter().map(|&(a, b)| (a * norm, b * norm)).collect();
                    let beta = sigmoid(theta[r * ld + 3 * w + h * hd]);
                    let cur = &all[(t + 1) * hd * hd..(t + 2) * hd * hd];
                    let prev = &all[t * hd * hd..(t + 1) * hd * hd];
                    let dn: Vec<(f32, f32)> = (0..hd).map(|j| (d_out[r * ld + h * hd + j], d_out[r * ld + 2 * w + h * hd + j])).collect();
                    // R = fut + φq dN^T;  dφq[m] = Σ_j S_t[m, j] conj(dN_j)
                    let mut big_r = fut.clone();
                    for m in 0..hd {
                        let (qr, qi) = fq[m];
                        let (mut gr, mut gi) = (0.0f32, 0.0f32);
                        for j in 0..hd {
                            let (nr, ni) = dn[j];
                            let i = m * hd + j;
                            big_r[i].0 += qr * nr - qi * ni;
                            big_r[i].1 += qr * ni + qi * nr;
                            let (sr, si) = cur[i];
                            gr += sr * nr + si * ni;
                            gi += si * nr - sr * ni;
                        }
                        dq[t * hd + m] = -gr * qi + gi * qr;
                    }
                    // S' = λ S_{t-1}; u = κ^H S'; e = v - u; w = κ^H R.
                    let sp: Vec<(f32, f32)> = (0..hd * hd).map(|i| { let ((lr, li), (pr, pi)) = (lam[i / hd], prev[i]); (lr * pr - li * pi, lr * pi + li * pr) }).collect();
                    let mut e = vec![(0.0f32, 0.0f32); hd];
                    let mut wv = vec![(0.0f32, 0.0f32); hd];
                    let mut d_beta = 0.0f32;
                    for j in 0..hd {
                        let (mut ur, mut ui, mut wr, mut wi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for m in 0..hd {
                            let (kr, ki) = kap[m];
                            let ((sr, si), (rr, ri)) = (sp[m * hd + j], big_r[m * hd + j]);
                            ur += kr * sr + ki * si;
                            ui += kr * si - ki * sr;
                            wr += kr * rr + ki * ri;
                            wi += kr * ri - ki * rr;
                        }
                        let (vr, vi) = (v[r * ld + h * hd + j], v[r * ld + 2 * w + h * hd + j]);
                        e[j] = (vr - ur, vi - ui);
                        wv[j] = (wr, wi);
                        // dv = β w, dβ = Re Σ_j conj(w_j) e_j
                        dv[t * hd + j] = (beta * wr, beta * wi);
                        d_beta += wr * e[j].0 + wi * e[j].1;
                    }
                    dz[t] = d_beta * beta * (1.0 - beta);
                    for m in 0..hd {
                        let (kr, ki) = kap[m];
                        let (lr, li) = lam[m];
                        let (mut gr, mut gi) = (0.0f32, 0.0f32);
                        for j in 0..hd {
                            let i = m * hd + j;
                            let ((rr, ri), (er, ei), (sr, si), (wr, wi)) = (big_r[i], e[j], sp[i], wv[j]);
                            // dκ[m] += β (R conj(e) − S' conj(w))
                            gr += beta * (rr * er + ri * ei - (sr * wr + si * wi));
                            gi += beta * (ri * er - rr * ei - (si * wr - sr * wi));
                            // G = R − β κ w;  dλ += G conj(S_{t-1});  fut = conj(λ) G
                            let gg = (rr - beta * (kr * wr - ki * wi), ri - beta * (kr * wi + ki * wr));
                            let (pr, pi) = prev[i];
                            dlam[m].0 += (gg.0 * pr + gg.1 * pi) as f64;
                            dlam[m].1 += (gg.1 * pr - gg.0 * pi) as f64;
                            fut[i] = (lr * gg.0 + li * gg.1, lr * gg.1 - li * gg.0);
                        }
                        // κ = φk / sqrt(hd): dθk = Re(conj(dφk) i φk)
                        let (fr, fi) = fk[m];
                        dk[t * hd + m] = norm * (-gr * fi + gi * fr);
                    }
                }
                (s, h, dq, dk, dz, dv, dlam)
            })
            .collect();
        for (s, h, dq, dk, dz, dv, dlam) in results {
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for m in 0..hd {
                    d_theta[r * ld + h * hd + m] = dq[t * hd + m];
                    d_theta[r * ld + w + h * hd + m] = dk[t * hd + m];
                    d_v[r * ld + h * hd + m] = dv[t * hd + m].0;
                    d_v[r * ld + 2 * w + h * hd + m] = dv[t * hd + m].1;
                }
                d_theta[r * ld + 3 * w + h * hd] = dz[t];
            }
            for (m, (gr, gi)) in dlam.into_iter().enumerate() {
                let c = h * hd + m;
                let (a, b) = (params[decay_off + c] as f64, params[decay_off + w + c] as f64);
                let rr = 1.0 / (1.0 + (-a).exp());
                let (er, ei) = (b.cos(), b.sin());
                grads[decay_off + c] += (rr * (1.0 - rr) * (gr * er + gi * ei)) as f32;
                grads[decay_off + w + c] += (rr * (gr * -ei + gi * er)) as f32;
            }
        }
    }

    fn bayes_gen_scan(&self, mode: u32, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Vec<f32>, decay_off: usize, out: &mut Vec<f32>, states: &mut Vec<f32>, _scratch: &mut Vec<f32>) {
        assert!(mode == 1 || mode == 2, "bayes_gen_scan: mode 1 (selective) or 2 (Kalman)");
        assert!(states.len() >= rows / seq_len * heads * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_gen_scan: states too small");
        let w = heads * hd;
        let results: Vec<(usize, usize, Vec<(f32, f32)>)> = (0..rows / seq_len * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let tr = gen_trace(mode, theta, v, ld, s, seq_len, w, h, hd, params, decay_off);
                let mut res = vec![(0.0f32, 0.0f32); seq_len * hd];
                for t in 0..seq_len {
                    let (fq, _) = bayes_features(theta, s * seq_len + t, ld, w, h, hd);
                    let st = &tr.s[(t + 1) * hd * hd..(t + 2) * hd * hd];
                    for j in 0..hd {
                        let (mut nr, mut ni) = (0.0f32, 0.0f32);
                        for m in 0..hd {
                            let ((qr, qi), (sr, si)) = (fq[m], st[m * hd + j]);
                            nr += qr * sr + qi * si;
                            ni += qr * si - qi * sr;
                        }
                        res[t * hd + j] = (nr, ni);
                    }
                }
                (s, h, res)
            })
            .collect();
        for (s, h, res) in results {
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for j in 0..hd {
                    out[r * ld + h * hd + j] = res[t * hd + j].0;
                    out[r * ld + 2 * w + h * hd + j] = res[t * hd + j].1;
                }
            }
        }
    }

    fn bayes_gen_scan_backward(&self, mode: u32, theta: &Vec<f32>, v: &Vec<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Vec<f32>, decay_off: usize, d_out: &Vec<f32>, states: &Vec<f32>, scratch: &mut Vec<f32>, d_theta: &mut Vec<f32>, d_v: &mut Vec<f32>, grads: &mut Vec<f32>) {
        let seqs = rows / seq_len;
        assert!(scratch.len() >= super::backend::bayes_scratch_len(seqs, heads, hd, seq_len, chunk), "bayes_gen_scan_backward: scratch too small");
        assert!(states.len() >= seqs * heads * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_gen_scan_backward: states too small");
        let (w, kalman, selective) = (heads * hd, mode == 2, mode == 1);
        let norm = 1.0 / (hd as f32).sqrt();
        // Per sequence and head: (column, value) pairs of dθ, dv, and the decay-parameter gradients (rows x hd).
        type Out = (usize, usize, Vec<(usize, f32)>, Vec<(f32, f32)>, Vec<f64>);
        let results: Vec<Out> = (0..seqs * heads)
            .into_par_iter()
            .map(|sh| {
                let (s, h) = (sh / heads, sh % heads);
                let tr = gen_trace(mode, theta, v, ld, s, seq_len, w, h, hd, params, decay_off);
                let mut dth: Vec<(usize, f32)> = Vec::new();
                let mut dv = vec![(0.0f32, 0.0f32); seq_len * hd];
                // Decay-parameter gradients: rows a, b, (g_a, g_b | q̃), per feature m.
                let mut dpar = vec![0.0f64; 4 * hd];
                let mut dlam_sum = vec![(0.0f64, 0.0f64); hd];
                let (mut drho, mut dq) = (vec![0.0f64; hd], vec![0.0f64; hd]);
                let mut dp_carry = vec![0.0f32; hd];
                let mut fut = vec![(0.0f32, 0.0f32); hd * hd];
                for t in (0..seq_len).rev() {
                    let r = s * seq_len + t;
                    let (fq, fk) = bayes_features(theta, r, ld, w, h, hd);
                    let kap: Vec<(f32, f32)> = fk.iter().map(|&(a, b)| (a * norm, b * norm)).collect();
                    let cur = &tr.s[(t + 1) * hd * hd..(t + 2) * hd * hd];
                    let prev = &tr.s[t * hd * hd..(t + 1) * hd * hd];
                    let lam = &tr.lam[t * hd..(t + 1) * hd];
                    let dn: Vec<(f32, f32)> = (0..hd).map(|j| (d_out[r * ld + h * hd + j], d_out[r * ld + 2 * w + h * hd + j])).collect();
                    // R = fut + φq dN^T;  dφq[m] = Σ_j S_t[m, j] conj(dN_j)
                    let mut big_r = fut.clone();
                    for m in 0..hd {
                        let (qr, qi) = fq[m];
                        let (mut gr, mut gi) = (0.0f32, 0.0f32);
                        for j in 0..hd {
                            let (nr, ni) = dn[j];
                            let i = m * hd + j;
                            big_r[i].0 += qr * nr - qi * ni;
                            big_r[i].1 += qr * ni + qi * nr;
                            let (sr, si) = cur[i];
                            gr += sr * nr + si * ni;
                            gi += si * nr - sr * ni;
                        }
                        dth.push((r * ld + h * hd + m, -gr * qi + gi * qr));
                    }
                    // Write gains γ (Kalman g = P'/D, else sqrt(hd) so that γ κ = φk) and δ (Kalman: e = v − κ^H S').
                    let gam: Vec<f32> = (0..hd).map(|m| if kalman { tr.pp[t * hd + m] / tr.d[t] } else { (hd as f32).sqrt() }).collect();
                    let delta = if kalman { 1.0f32 } else { 0.0 };
                    let sp: Vec<(f32, f32)> = (0..hd * hd).map(|i| { let ((lr, li), (pr, pi)) = (lam[i / hd], prev[i]); (lr * pr - li * pi, lr * pi + li * pr) }).collect();
                    let mut e = vec![(0.0f32, 0.0f32); hd];
                    let mut wv = vec![(0.0f32, 0.0f32); hd];
                    for j in 0..hd {
                        let (mut ur, mut ui, mut wr, mut wi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for m in 0..hd {
                            let (kr, ki) = kap[m];
                            let ((sr, si), (rr, ri)) = (sp[m * hd + j], big_r[m * hd + j]);
                            ur += kr * sr + ki * si;
                            ui += kr * si - ki * sr;
                            wr += gam[m] * (kr * rr + ki * ri);
                            wi += gam[m] * (kr * ri - ki * rr);
                        }
                        let (vr, vi) = (v[r * ld + h * hd + j], v[r * ld + 2 * w + h * hd + j]);
                        e[j] = (vr - delta * ur, vi - delta * ui);
                        wv[j] = (wr, wi);
                        dv[t * hd + j] = (wr, wi);
                    }
                    let mut dg = vec![0.0f32; hd];
                    for m in 0..hd {
                        let (kr, ki) = kap[m];
                        let (lr, li) = lam[m];
                        let (mut gr, mut gi, mut glr, mut gli) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for j in 0..hd {
                            let i = m * hd + j;
                            let ((rr, ri), (er, ei), (sr, si), (wr, wi)) = (big_r[i], e[j], sp[i], wv[j]);
                            // dκ += γ R conj(e) − δ S' conj(w);  dγ = Re(κ conj(R) e)
                            gr += gam[m] * (rr * er + ri * ei) - delta * (sr * wr + si * wi);
                            gi += gam[m] * (ri * er - rr * ei) - delta * (si * wr - sr * wi);
                            dg[m] += kr * (rr * er + ri * ei) - ki * (rr * ei - ri * er);
                            // G = R − δ κ w;  dλ += G conj(S_{t-1});  fut = conj(λ) G
                            let gg = (rr - delta * (kr * wr - ki * wi), ri - delta * (kr * wi + ki * wr));
                            let (pr, pi) = prev[i];
                            glr += gg.0 * pr + gg.1 * pi;
                            gli += gg.1 * pr - gg.0 * pi;
                            fut[i] = (lr * gg.0 + li * gg.1, lr * gg.1 - li * gg.0);
                        }
                        let (fr, fi) = fk[m];
                        dth.push((r * ld + w + h * hd + m, norm * (-gr * fi + gi * fr)));
                        let c = h * hd + m;
                        if selective {
                            let (_, pre, ang) = gen_lambda(mode, params, decay_off, theta, r, ld, w, c);
                            let rad = sigmoid(pre);
                            let dpre = rad * (1.0 - rad) * (glr * ang.cos() + gli * ang.sin());
                            let dang = rad * (-glr * ang.sin() + gli * ang.cos());
                            let (alpha, omega) = (theta[r * ld + 2 * w + c], theta[r * ld + 3 * w + c]);
                            dth.push((r * ld + 2 * w + c, dpre * params[decay_off + 2 * w + c]));
                            dth.push((r * ld + 3 * w + c, dang * params[decay_off + 3 * w + c]));
                            dpar[m] += dpre as f64;
                            dpar[hd + m] += dang as f64;
                            dpar[2 * hd + m] += (dpre * alpha) as f64;
                            dpar[3 * hd + m] += (dang * omega) as f64;
                        } else {
                            dlam_sum[m].0 += glr as f64;
                            dlam_sum[m].1 += gli as f64;
                        }
                    }
                    if kalman {
                        // Adjoint of the uncertainty: P = P' − P'²/(hd D), g = P'/D, D = mean P' + r, P' = ρ P_{t-1} + q.
                        let d = tr.d[t];
                        let hdf = hd as f32;
                        let pp = &tr.pp[t * hd..(t + 1) * hd];
                        let mut d_d = 0.0f32;
                        for m in 0..hd {
                            d_d += dp_carry[m] * pp[m] * pp[m] / (hdf * d * d) - dg[m] * pp[m] / (d * d);
                        }
                        let z = theta[r * ld + 3 * w + h * hd];
                        dth.push((r * ld + 3 * w + h * hd, d_d * sigmoid(z)));
                        for m in 0..hd {
                            let dpp = dp_carry[m] * (1.0 - 2.0 * pp[m] / (hdf * d)) + dg[m] / d + d_d / hdf;
                            let c = h * hd + m;
                            let rad = sigmoid(params[decay_off + c]);
                            drho[m] += (dpp * tr.pa[t * hd + m]) as f64;
                            dq[m] += dpp as f64;
                            dp_carry[m] = rad * rad * dpp;
                        }
                    }
                }
                for m in 0..hd {
                    let c = h * hd + m;
                    if !selective {
                        let (gr, gi) = dlam_sum[m];
                        let (a, b) = (params[decay_off + c] as f64, params[decay_off + w + c] as f64);
                        let rr = 1.0 / (1.0 + (-a).exp());
                        let (er, ei) = (b.cos(), b.sin());
                        dpar[m] += rr * (1.0 - rr) * (gr * er + gi * ei);
                        dpar[hd + m] += rr * (gr * -ei + gi * er);
                    }
                    if kalman {
                        let a = params[decay_off + c] as f64;
                        let rad = 1.0 / (1.0 + (-a).exp());
                        let eq = (params[decay_off + 2 * w + c] as f64).exp();
                        let q = (1.0 - rad * rad) * eq;
                        dpar[m] += (drho[m] - dq[m] * eq) * 2.0 * rad * rad * (1.0 - rad);
                        dpar[2 * hd + m] += dq[m] * q;
                    }
                }
                (s, h, dth, dv, dpar)
            })
            .collect();
        let rows_par = if selective { 4 } else if kalman { 3 } else { 2 };
        for (s, h, dth, dv, dpar) in results {
            for (i, g) in dth {
                d_theta[i] += g;
            }
            for t in 0..seq_len {
                let r = s * seq_len + t;
                for m in 0..hd {
                    d_v[r * ld + h * hd + m] = dv[t * hd + m].0;
                    d_v[r * ld + 2 * w + h * hd + m] = dv[t * hd + m].1;
                }
            }
            for row in 0..rows_par {
                for m in 0..hd {
                    grads[decay_off + row * w + h * hd + m] += dpar[row * hd + m] as f32;
                }
            }
        }
    }

    fn pyramid_build(&self, kh: &Vec<f32>, qkv: &Vec<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, params: &Vec<f32>, gate: Option<usize>, pk: &mut Vec<f32>, pv: &mut Vec<f32>) {
        for s in 0..rows / seq_len {
            let mut level = 1;
            while seq_len >> level > 0 {
                for b in 0..seq_len >> level {
                    pyramid_build_block(kh, qkv, pk, pv, seq_len, s, heads, hd, params, gate, level, b);
                }
                level += 1;
            }
        }
    }

    fn pyramid_attention(&self, qh: &Vec<f32>, kh: &Vec<f32>, qkv: &Vec<f32>, pk: &Vec<f32>, pv: &Vec<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &Vec<f32>, bias_off: usize, scale: f32, ext: PyramidExt, att: &mut Vec<f32>, lse: &mut Vec<f32>) {
        let w = heads * hd;
        let vh = &pyramid_vh(qkv, rows, heads, hd);
        att[..rows * 2 * w].par_chunks_mut(2 * w).zip(lse[..rows * heads].par_chunks_mut(heads)).enumerate().for_each(|(r, (out, lse_row))| {
            let (s, t) = (r / seq_len, r % seq_len);
            let q = &qh[r * 2 * w..(r + 1) * 2 * w];
            pyramid_query(kh, vh, pk, pv, seq_len, s, t, q, heads, hd, window, blocks, params, bias_off, scale, ext, out, lse_row);
        });
    }

    fn pyramid_attention_backward(&self, qh: &Vec<f32>, kh: &Vec<f32>, qkv: &Vec<f32>, pk: &Vec<f32>, pv: &Vec<f32>, lse: &Vec<f32>, _att: &Vec<f32>, d_att: &Vec<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &Vec<f32>, bias_off: usize, scale: f32, ext: PyramidExt, d_qh: &mut Vec<f32>, d_kh: &mut Vec<f32>, d_qkv: &mut Vec<f32>, d_pk: &mut Vec<f32>, d_pv: &mut Vec<f32>, grads: &mut Vec<f32>) {
        let w = heads * hd;
        let vh = &pyramid_vh(qkv, rows, heads, hd);
        let pg = PyrGrads::new(d_kh, d_qkv, d_pk, d_pv);
        let d_qh_ptr = PyrGrads { d_kh: d_qh.as_mut_ptr(), ..pg };
        // One task per (sequence, head); each returns its gradients of a_h, c_h and the correction strengths alpha.
        let partial: Vec<(usize, Vec<f32>)> = (0..rows / seq_len * heads).into_par_iter().map(|task| {
            let (s, h) = (task / heads, task % heads);
            let mut local = vec![0.0f32; 2 + PYRAMID_GATE_LEVELS];
            let p = Pyr { kh, vh, pk, pv, seq_len, w, heads, hd, s, h, scale, a: params[bias_off + h], c: params[bias_off + heads + h], params, corr: ext.correction };
            let mut dq = vec![0.0f32; 2 * hd];
            for t in 0..seq_len {
                let r = s * seq_len + t;
                let q = &qh[r * 2 * w + h * 2 * hd..r * 2 * w + (h + 1) * 2 * hd];
                let d_o: Vec<f32> = (0..2 * hd).map(|d| d_att[r * 2 * w + if d < hd { h * hd + d } else { w + h * hd + d - hd }]).collect();
                let cands = pyramid_select(&p, q, t, window, blocks, ext);
                let evals: Vec<PyrEval> = cands.iter().map(|&c| pyramid_eval(&p, q, c)).collect();
                let prob: Vec<f32> = evals.iter().map(|e| (e.logit - lse[r * heads + h]).exp()).collect();
                let dp: Vec<f32> = evals.iter().map(|e| dot(&d_o, &e.value)).collect();
                let mean: f32 = prob.iter().zip(&dp).map(|(a, b)| a * b).sum();
                dq.fill(0.0);
                for ((c, e), (&pc, &dpc)) in cands.iter().zip(&evals).zip(prob.iter().zip(&dp)) {
                    let ds = pc * (dpc - mean);
                    local[0] += ds * c.level as f32;
                    if c.level > 0 {
                        local[1] += ds;
                    }
                    if !c.detail {
                        dq.iter_mut().zip(e.key.iter()).for_each(|(g, k)| *g += scale * ds * k);
                        pyramid_add_grad(seq_len, s, w, h, hd, c.level, c.idx, false, q, scale * ds, pg);
                        pyramid_add_grad(seq_len, s, w, h, hd, c.level, c.idx, true, &d_o, pc, pg);
                        if let Some((alpha, _)) = e.alpha {
                            // + alpha ln cosh(u) in the score, + alpha tanh(u) D_v in the value, u = scale q . D_k.
                            let th = e.u.tanh();
                            let odv = dot(&d_o, &e.dv);
                            local[2 + c.level.min(PYRAMID_GATE_LEVELS) - 1] += ds * ln_cosh(e.u) + pc * th * odv;
                            let du = alpha * (ds * th + pc * (1.0 - th * th) * odv);
                            dq.iter_mut().zip(&e.dk).for_each(|(g, k)| *g += scale * du * k);
                            let (l, i) = (c.level - 1, 2 * c.idx);
                            for (child, sign) in [(i, 0.5f32), (i + 1, -0.5)] {
                                pyramid_add_grad(seq_len, s, w, h, hd, l, child, false, q, sign * scale * du, pg);
                                pyramid_add_grad(seq_len, s, w, h, hd, l, child, true, &d_o, sign * pc * alpha * th, pg);
                            }
                        }
                    } else {
                        // logit = bias + ln cosh(u), value = tanh(u) D_v, u = scale q . D_k.
                        let th = e.u.tanh();
                        let du = ds * th + pc * (1.0 - th * th) * dot(&d_o, &e.dv);
                        dq.iter_mut().zip(e.key.iter()).for_each(|(g, k)| *g += scale * du * k);
                        let (l, i) = (c.level - 1, 2 * c.idx);
                        for (child, sign) in [(i, 0.5f32), (i + 1, -0.5)] {
                            pyramid_add_grad(seq_len, s, w, h, hd, l, child, false, q, sign * scale * du, pg);
                            pyramid_add_grad(seq_len, s, w, h, hd, l, child, true, &d_o, sign * pc * th, pg);
                        }
                    }
                }
                // Safety: row r, head h of d_qh belongs to this task only.
                unsafe { std::ptr::copy_nonoverlapping(dq.as_ptr(), d_qh_ptr.first().add(r * 2 * w + h * 2 * hd), 2 * hd) };
            }
            (h, local)
        }).collect();
        for (h, local) in partial {
            grads[bias_off + h] += local[0];
            grads[bias_off + heads + h] += local[1];
            if let Some(off) = ext.correction {
                for l in 0..PYRAMID_GATE_LEVELS {
                    grads[off + l * heads + h] += local[2 + l];
                }
            }
        }
    }

    fn pyramid_build_backward(&self, kh: &Vec<f32>, qkv: &Vec<f32>, pk: &Vec<f32>, pv: &Vec<f32>, params: &Vec<f32>, gate: Option<usize>, rows: usize, seq_len: usize, heads: usize, hd: usize, d_pk: &mut Vec<f32>, d_pv: &mut Vec<f32>, d_kh: &mut Vec<f32>, d_qkv: &mut Vec<f32>, grads: &mut Vec<f32>) {
        let w = heads * hd;
        let top = (1..).take_while(|&l| seq_len >> l > 0).last().unwrap_or(0);
        for s in 0..rows / seq_len {
            for level in (1..=top).rev() {
                for b in 0..seq_len >> level {
                    let row = pyramid_row(seq_len, s, level, b);
                    for h in 0..heads {
                        let range = row * 2 * w + h * 2 * hd..row * 2 * w + (h + 1) * 2 * hd;
                        let (dak, dav) = (d_pk[range.clone()].to_vec(), d_pv[range].to_vec());
                        let (k1, v1) = pyramid_child(kh, qkv, pk, pv, seq_len, s, w, h, hd, level - 1, 2 * b);
                        let (k2, v2) = pyramid_child(kh, qkv, pk, pv, seq_len, s, w, h, hd, level - 1, 2 * b + 1);
                        let (g, u) = pyramid_gate_weight(params, gate, level, heads, h, hd, &k1, &k2);
                        // block = second + g (first - second): dz = (dA_k . (k1 - k2) + dA_v . (v1 - v2)) g (1 - g).
                        let dz = if gate.is_some() {
                            let dg: f32 = (0..2 * hd).map(|d| dak[d] * (k1[d] - k2[d]) + dav[d] * (v1[d] - v2[d])).sum();
                            dg * g * (1.0 - g)
                        } else {
                            0.0
                        };
                        let gu: Vec<f32> = (0..2 * hd).map(|d| if gate.is_some() { dz * params[u + d] } else { 0.0 }).collect();
                        if gate.is_some() {
                            for d in 0..2 * hd {
                                grads[u + d] += dz * (k1[d] - k2[d]);
                            }
                        }
                        let dk1: Vec<f32> = (0..2 * hd).map(|d| g * dak[d] + gu[d]).collect();
                        let dk2: Vec<f32> = (0..2 * hd).map(|d| (1.0 - g) * dak[d] - gu[d]).collect();
                        let dv1: Vec<f32> = dav.iter().map(|x| g * x).collect();
                        let dv2: Vec<f32> = dav.iter().map(|x| (1.0 - g) * x).collect();
                        let pg = PyrGrads::new(d_kh, d_qkv, d_pk, d_pv);
                        for (child, dk, dv) in [(2 * b, &dk1, &dv1), (2 * b + 1, &dk2, &dv2)] {
                            pyramid_add_grad(seq_len, s, w, h, hd, level - 1, child, false, dk, 1.0, pg);
                            pyramid_add_grad(seq_len, s, w, h, hd, level - 1, child, true, dv, 1.0, pg);
                        }
                    }
                }
            }
        }
    }

    fn group_member_logits(&self, x: &Vec<f32>, row_off: usize, rows: usize, w: usize, params: &Vec<f32>, emb_re: usize, emb_im: usize, bias: usize, groups: &Vec<u32>, group: usize, vocab: usize, logits: &mut Vec<f32>) {
        logits[..rows * group].par_chunks_mut(group).enumerate().for_each(|(r, l)| {
            let (gr, xrow) = (groups[row_off + r], row_off + r);
            if gr == IGNORE_TARGET {
                l.iter_mut().for_each(|v| *v = 0.0);
                return;
            }
            let xr = &x[xrow * 2 * w..(xrow + 1) * 2 * w];
            for (b, out) in l.iter_mut().enumerate() {
                let v = gr as usize * group + b;
                *out = if v >= vocab {
                    -1e30
                } else {
                    (0..w).map(|j| xr[j] * params[emb_re + v * w + j] + xr[w + j] * params[emb_im + v * w + j]).sum::<f32>() + params[bias + v]
                };
            }
        });
    }

    fn group_member_logits_backward(&self, d_logits: &Vec<f32>, x: &Vec<f32>, row_off: usize, rows: usize, w: usize, params: &Vec<f32>, emb_re: usize, emb_im: usize, bias: usize, groups: &Vec<u32>, group: usize, vocab: usize, dx: &mut Vec<f32>, grads: &mut Vec<f32>) {
        for r in 0..rows {
            let (ga, xr) = (groups[row_off + r], row_off + r);
            if ga == IGNORE_TARGET {
                continue;
            }
            for b in 0..group {
                let v = ga as usize * group + b;
                let g = d_logits[r * group + b];
                if v >= vocab || g == 0.0 {
                    continue;
                }
                for j in 0..w {
                    dx[xr * 2 * w + j] += g * params[emb_re + v * w + j];
                    dx[xr * 2 * w + w + j] += g * params[emb_im + v * w + j];
                    grads[emb_re + v * w + j] += g * x[xr * 2 * w + j];
                    grads[emb_im + v * w + j] += g * x[xr * 2 * w + w + j];
                }
                grads[bias + v] += g;
            }
        }
    }

    fn rms_norm(&self, x: &Vec<f32>, rows: usize, w: usize, eps: f32, params: &Vec<f32>, gamma_off: usize, y: &mut Vec<f32>, stats: &mut Vec<f32>) {
        let gamma = &params[gamma_off..gamma_off + w];
        let rstd: Vec<f32> = (0..rows).into_par_iter().map(|r| {
            let xr = &x[r * w..(r + 1) * w];
            (1.0 / ((xr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w as f64 + eps as f64).sqrt())) as f32
        }).collect();
        y[..rows * w].par_chunks_mut(w).enumerate().for_each(|(r, yr)| {
            for j in 0..w {
                yr[j] = x[r * w + j] * rstd[r] * gamma[j];
            }
        });
        stats[..rows].copy_from_slice(&rstd);
    }

    fn rms_norm_backward(&self, x: &Vec<f32>, stats: &Vec<f32>, dy: &Vec<f32>, rows: usize, w: usize, params: &Vec<f32>, gamma_off: usize, dx: &mut Vec<f32>, grads: &mut Vec<f32>, dgamma_off: usize) {
        let gamma = &params[gamma_off..gamma_off + w];
        dx[..rows * w].par_chunks_mut(w).enumerate().for_each(|(r, d)| {
            let (xr, g, rs) = (&x[r * w..(r + 1) * w], &dy[r * w..(r + 1) * w], stats[r] as f64);
            let s: f64 = (0..w).map(|j| (g[j] * gamma[j] * xr[j]) as f64).sum();
            for j in 0..w {
                d[j] = (rs * (g[j] * gamma[j]) as f64 - xr[j] as f64 * rs.powi(3) * s / w as f64) as f32;
            }
        });
        for j in 0..w {
            grads[dgamma_off + j] += (0..rows).map(|r| (dy[r * w + j] * x[r * w + j]) as f64 * stats[r] as f64).sum::<f64>() as f32;
        }
    }

    fn swiglu(&self, h: &Vec<f32>, rows: usize, hidden: usize, g: &mut Vec<f32>) {
        g[..rows * hidden].par_chunks_mut(hidden).enumerate().for_each(|(r, gr)| {
            for j in 0..hidden {
                gr[j] = silu(h[r * 2 * hidden + j]) * h[r * 2 * hidden + hidden + j];
            }
        });
    }

    fn swiglu_backward(&self, h: &Vec<f32>, dg: &Vec<f32>, rows: usize, hidden: usize, dh: &mut Vec<f32>) {
        dh[..rows * 2 * hidden].par_chunks_mut(2 * hidden).enumerate().for_each(|(r, d)| {
            for j in 0..hidden {
                let (a, b, g) = (h[r * 2 * hidden + j], h[r * 2 * hidden + hidden + j], dg[r * hidden + j]);
                d[j] = g * b * silu_derivative(a);
                d[hidden + j] = g * silu(a);
            }
        });
    }

    fn rope_rows(&self, src: &Vec<f32>, src_ld: usize, src_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, sign: f32, dst: &mut Vec<f32>, dst_ld: usize, dst_off: usize) {
        dst.par_chunks_mut(dst_ld).take(rows).enumerate().for_each(|(r, out)| {
            let s = &src[r * src_ld + src_off..];
            let position = r % seq_len;
            for i in 0..head_dim / 2 {
                let a = sign * rope.angle(position, i, head_dim);
                let (cos, sin) = (a.cos(), a.sin());
                for h in 0..heads {
                    let (e, o) = (s[h * head_dim + 2 * i], s[h * head_dim + 2 * i + 1]);
                    out[dst_off + h * head_dim + 2 * i] = e * cos - o * sin;
                    out[dst_off + h * head_dim + 2 * i + 1] = e * sin + o * cos;
                }
            }
        });
    }

    fn cross_entropy(&self, logits: &mut Vec<f32>, rows: usize, vocab: usize, targets: &Vec<u32>, t_off: usize, scale: f32) -> f64 {
        logits[..rows * vocab]
            .par_chunks_mut(vocab)
            .enumerate()
            .map(|(r, l)| {
                if targets[t_off + r] == IGNORE_TARGET {
                    l.iter_mut().for_each(|v| *v = 0.0);
                    return 0.0;
                }
                let target = targets[t_off + r] as usize;
                let max = l.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let sum: f64 = l.iter().map(|v| ((*v - max) as f64).exp()).sum();
                let loss = sum.ln() - (l[target] - max) as f64;
                for v in l.iter_mut() {
                    *v = ((((*v - max) as f64).exp() / sum) as f32) * scale;
                }
                l[target] -= scale;
                loss
            })
            .sum()
    }

    fn distill_cross_entropy(&self, logits: &mut Vec<f32>, teacher: &Vec<f32>, rows: usize, vocab: usize, targets: &Vec<u32>, t_off: usize, scale: f32, alpha: f32) -> f64 {
        logits[..rows * vocab]
            .par_chunks_mut(vocab)
            .enumerate()
            .map(|(r, l)| {
                if targets[t_off + r] == IGNORE_TARGET {
                    l.iter_mut().for_each(|v| *v = 0.0);
                    return 0.0;
                }
                let target = targets[t_off + r] as usize;
                let tl = &teacher[r * vocab..(r + 1) * vocab];
                let max = l.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let sum: f64 = l.iter().map(|v| ((*v - max) as f64).exp()).sum();
                let tmax = tl.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let tsum: f64 = tl.iter().map(|v| ((*v - tmax) as f64).exp()).sum();
                let loss = sum.ln() - (l[target] - max) as f64;
                for (v, t) in l.iter_mut().zip(tl) {
                    let p = ((*v - max) as f64).exp() / sum;
                    let q = ((*t - tmax) as f64).exp() / tsum;
                    *v = ((p - (1.0 - alpha as f64) * q) as f32) * scale;
                }
                l[target] -= alpha * scale;
                loss
            })
            .sum()
    }

    fn sibling(&self) -> Self {
        CpuBackend
    }

    fn embed(&self, params: &Vec<f32>, re_off: usize, im_off: usize, ids: &Vec<u32>, ids_off: usize, rows: usize, w: usize, out: &mut Vec<f32>) {
        out[..rows * 2 * w].par_chunks_mut(2 * w).enumerate().for_each(|(r, o)| {
            let id = ids[ids_off + r] as usize;
            o[..w].copy_from_slice(&params[re_off + id * w..re_off + (id + 1) * w]);
            o[w..].copy_from_slice(&params[im_off + id * w..im_off + (id + 1) * w]);
        });
    }

    fn embed_backward(&self, dx: &Vec<f32>, ids: &Vec<u32>, ids_off: usize, rows: usize, w: usize, grads: &mut Vec<f32>, re_off: usize, im_off: usize) {
        for r in 0..rows {
            let id = ids[ids_off + r] as usize;
            for j in 0..w {
                grads[re_off + id * w + j] += dx[r * 2 * w + j];
                grads[im_off + id * w + j] += dx[r * 2 * w + w + j];
            }
        }
    }

    fn adamw(&self, params: &mut Vec<f32>, grads: &Vec<f32>, m: &mut Vec<f32>, v: &mut Vec<f32>, len: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, grad_scale: f32, step: u64) {
        let (c1, c2) = (1.0 - beta1.powi(step as i32), 1.0 - beta2.powi(step as i32));
        params[..len].par_iter_mut().zip(m[..len].par_iter_mut()).zip(v[..len].par_iter_mut()).zip(&grads[..len]).for_each(|(((p, m), v), g)| {
            let g = g * grad_scale;
            *m = beta1 * *m + (1.0 - beta1) * g;
            *v = beta2 * *v + (1.0 - beta2) * g * g;
            // Decoupled weight decay, as candle's AdamW: p *= 1 - lr * wd, then the Adam step.
            *p *= 1.0 - lr * weight_decay;
            *p -= lr * (*m / c1) / ((*v / c2).sqrt() + eps);
        });
    }
}

#[cfg(test)]
mod gemv_tests {
    use super::*;

    /// The single-row path (`gemv`) against matrixmultiply, with and without transposed B, offsets and beta.
    #[test]
    fn single_row_gemm_matches_matrixmultiply() {
        let (k, n) = (300, 1000); // n * k above GEMV_PARALLEL; k not a multiple of 8, n not of the block
        assert!(n * k >= GEMV_PARALLEL);
        let value = |i: usize| ((i * 7919 % 1009) as f32 / 1009.0) - 0.5;
        let a: Vec<f32> = (0..k + 5).map(value).collect();
        let b: Vec<f32> = (0..n * k + 11).map(|i| value(i + 3)).collect();
        for trans_b in [false, true] {
            for beta in [0.0, 0.5] {
                let g = Gemm { alpha: 1.5, beta, ..Gemm::new(1, n, k, false, trans_b).offsets(5, 11, 3) };
                let c0: Vec<f32> = (0..n + 3).map(|i| value(i + 17)).collect();
                let mut fast = c0.clone();
                CpuBackend.gemm(&g, &a, &b, &mut fast);
                let mut reference = c0.clone();
                let (rsb, csb) = if trans_b { (1, g.ldb as isize) } else { (g.ldb as isize, 1) };
                unsafe { matrixmultiply::sgemm(1, k, n, g.alpha, a.as_ptr().add(5), k as isize, 1, b.as_ptr().add(11), rsb, csb, beta, reference.as_mut_ptr().add(3), n as isize, 1) };
                let worst = fast.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(worst < 1e-4, "trans_b {trans_b} beta {beta}: largest difference {worst}");
                assert_eq!(fast[..3], c0[..3], "entries before c_off must stay");
            }
        }
    }
}
