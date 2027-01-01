//! The operations the engine is built from. `cpu::CpuBackend` implements them in Rust (reference and tests),
//! `cuda::CudaBackend` with cuBLAS and own CUDA kernels. The model (forward pass and hand-written backward pass)
//! is written once against this trait.
//!
//! Layouts (all `f32`, row-major):
//! - a complex matrix with `rows` rows and `n` columns is stored *planar per row*: every row is
//!   `[re_0 .. re_{n-1} | im_0 .. im_{n-1}]` (2n floats). A complex product X W is then one real product
//!   `[Xr | Xi] · [[Wr, Wi], [-Wi, Wr]]` whose result is again planar (see `block` in `model.rs`).
//! - buffer offsets and leading dimensions are counted in floats.

/// Target id of a position that does not count in the loss (e.g. the question and context in fine-tuning).
/// Added to the row sums of the Hedgehog attention weights before normalizing.
pub const HEDGEHOG_EPS: f32 = 1e-6;
/// Floor of the student weights in the distillation loss (keeps -p / a bounded where φ gives almost no weight).
pub const DISTILL_FLOOR: f32 = 1e-6;

/// Steps between the state checkpoints of the GPU Bayes backward pass (must match BAYES_SUB in kernels.cu).
pub const BAYES_SUB: usize = 8;

/// Floats of the `scratch` buffer of `bayes_scan` / `bayes_scan_backward` (and the delta-rule variants): one chunk-state block (carried states and
/// adjoints), the checkpoints every BAYES_SUB steps and the states of one sub-chunk, per (sequence, head, chunk).
pub fn bayes_scratch_len(seqs: usize, heads: usize, hd: usize, seq_len: usize, chunk: usize) -> usize {
    let block = seqs * heads * seq_len.div_ceil(chunk) * hd * hd * 2;
    // The delta rule (bayes_delta_scan_backward) recomputes the states of one chunk per (sequence, head) instead.
    // bayes_gen_scan_backward: the same, plus P' (hd floats) and the denominator D per position of the Kalman variant.
    (block * (1 + chunk.div_ceil(BAYES_SUB) + BAYES_SUB)).max(seqs * heads * chunk * hd * hd * 2 + seqs * heads * seq_len * (hd + 1))
}

/// Pyramid attention: the candidates of the query at position `t` (0-based, keys 0..=t), as (level, first
/// position, positions) runs: level 0 the last `window` tokens one by one (one more if needed to start on an even
/// position), then on every level l >= 1 about `blocks` blocks of 2^l positions (one more if needed so that the
/// next level starts aligned), back to position 0. Every position 0..=t is covered exactly once; only complete
/// blocks are used. Returns (level, first block index, block count) per level; level 0 counts single tokens.
pub fn pyramid_levels(t: usize, window: usize, blocks: usize) -> Vec<(usize, usize, usize)> {
    let end = t + 1;
    let align_down = |x: usize, a: usize| x / a * a;
    let lo0 = align_down(end.saturating_sub(window.max(1)), 2);
    let mut out = vec![(0, lo0, end - lo0)];
    let (mut lo, mut level) = (lo0, 1);
    while lo > 0 {
        let size = 1usize << level;
        let next = align_down(lo.saturating_sub(blocks.max(1) * size), size * 2);
        out.push((level, next / size, (lo - next) / size));
        lo = next;
        level += 1;
    }
    out
}

/// Levels with their own learned content filter (`EngineConfig::pyramid_gate`); higher levels share the last one.
pub const PYRAMID_GATE_LEVELS: usize = 16;

/// Pyramid attention extensions (see `EngineConfig::pyramid_refine`, `pyramid_detail_heads` and
/// `pyramid_detail_correction`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PyramidExt {
    pub refine: usize,
    pub detail_heads: usize,
    /// Offset of the detail-correction strengths alpha (PYRAMID_GATE_LEVELS x heads) in the parameters.
    pub correction: Option<usize>,
}

/// Rows before level `level` (>= 1) in the per-sequence pyramid buffer: Σ_{i=1}^{level-1} floor(seq_len / 2^i).
pub fn pyramid_offset(seq_len: usize, level: usize) -> usize {
    (1..level).map(|i| seq_len >> i).sum()
}

pub const IGNORE_TARGET: u32 = u32::MAX;

/// Rotary position encoding: angle `position / base^(2i / head_dim)` of pair `i`, clamped to [-1, 1] in the RM model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub base: f32,
    pub clamp: bool,
}

impl Rope {
    pub fn angle(&self, position: usize, i: usize, head_dim: usize) -> f32 {
        let theta = position as f64 / (self.base as f64).powf(2.0 * i as f64 / head_dim as f64);
        (if self.clamp { theta.clamp(-1.0, 1.0) } else { theta }) as f32
    }
}

/// Batched, strided GEMM on row-major matrices:
/// `C_i = alpha * op(A_i) * op(B_i) + beta * C_i` for `i < batch`, with `A_i` starting at `a_off + i * stride_a`
/// (likewise B, C). `op(A)` is `m x k`, `op(B)` is `k x n`, `C` is `m x n`; `trans_*` transposes the stored matrix.
#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub trans_a: bool,
    pub trans_b: bool,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub a_off: usize,
    pub b_off: usize,
    pub c_off: usize,
    pub batch: usize,
    pub stride_a: usize,
    pub stride_b: usize,
    pub stride_c: usize,
    pub alpha: f32,
    pub beta: f32,
}

impl Gemm {
    /// A single product of contiguous matrices: C (m x n) = op(A) op(B), stored without padding.
    pub fn new(m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool) -> Self {
        Self {
            m,
            n,
            k,
            trans_a,
            trans_b,
            lda: if trans_a { m } else { k },
            ldb: if trans_b { k } else { n },
            ldc: n,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            alpha: 1.0,
            beta: 0.0,
        }
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// `beta = 1`: the product is added to C.
    pub fn accumulate(mut self) -> Self {
        self.beta = 1.0;
        self
    }

    pub fn ld(mut self, lda: usize, ldb: usize, ldc: usize) -> Self {
        (self.lda, self.ldb, self.ldc) = (lda, ldb, ldc);
        self
    }

    pub fn offsets(mut self, a_off: usize, b_off: usize, c_off: usize) -> Self {
        (self.a_off, self.b_off, self.c_off) = (a_off, b_off, c_off);
        self
    }

    pub fn batched(mut self, batch: usize, stride_a: usize, stride_b: usize, stride_c: usize) -> Self {
        (self.batch, self.stride_a, self.stride_b, self.stride_c) = (batch, stride_a, stride_b, stride_c);
        self
    }
}

pub trait Backend {
    /// A buffer of `f32` (host memory for the CPU, device memory for CUDA).
    type Buf;
    /// A buffer of `u32` token ids.
    type Ids;

    fn zeros(&self, len: usize) -> Self::Buf;
    fn upload(&self, data: &[f32]) -> Self::Buf;
    fn download(&self, buf: &Self::Buf) -> Vec<f32>;
    fn upload_ids(&self, ids: &[u32]) -> Self::Ids;
    fn len(&self, buf: &Self::Buf) -> usize;

    /// `buf[off .. off + len] = value`.
    fn fill(&self, buf: &mut Self::Buf, off: usize, len: usize, value: f32);
    /// `dst[dst_off ..][.. len] = src[src_off ..][.. len]`.
    fn copy(&self, src: &Self::Buf, src_off: usize, dst: &mut Self::Buf, dst_off: usize, len: usize);
    /// `dst[..len] += alpha * src[..len]`.
    fn axpy(&self, alpha: f32, src: &Self::Buf, dst: &mut Self::Buf, len: usize);
    /// `buf[..len] *= alpha`.
    fn scale(&self, buf: &mut Self::Buf, len: usize, alpha: f32);
    /// Sum of squares of `buf[..len]` (accumulated in f64 on the CPU, f32 per block on the GPU).
    fn sum_squares(&self, buf: &Self::Buf, len: usize) -> f64;
    /// Whether all values of `buf[..len]` are finite.
    fn all_finite(&self, buf: &Self::Buf, len: usize) -> bool;

    fn gemm(&self, g: &Gemm, a: &Self::Buf, b: &Self::Buf, c: &mut Self::Buf);

    /// Block matrix of a complex weight W (k x n) with Wr at `re_off`, Wi at `im_off` of `params`:
    /// `out` (2k x 2n) = [[Wr, Wi], [-Wi, Wr]].
    fn build_block(&self, params: &Self::Buf, re_off: usize, im_off: usize, k: usize, n: usize, out: &mut Self::Buf);
    /// Folds the gradient of a block matrix, G (2k x 2n) = [[G11, G12], [G21, G22]], into the gradients of
    /// Wr and Wi: `grads[re_off] += G11 + G22`, `grads[im_off] += G12 - G21`.
    fn fold_block_grad(&self, block_grad: &Self::Buf, k: usize, n: usize, grads: &mut Self::Buf, re_off: usize, im_off: usize);

    /// `y[r, :] += params[off .. off + cols]` for every row r of the `rows x cols` matrix y.
    fn add_row_vector(&self, y: &mut Self::Buf, rows: usize, cols: usize, params: &Self::Buf, off: usize);
    /// `grads[off + j] += sum_r dy[r, j]`.
    fn column_sums(&self, dy: &Self::Buf, rows: usize, cols: usize, grads: &mut Self::Buf, off: usize);

    /// Complex layer norm (real variance) of `rows` planar rows of width `w`. gamma and beta are planar vectors
    /// (2w floats each) at `gamma_off` / `beta_off` of `params`. `stats` receives (mean_re, mean_im, 1 / sigma)
    /// per row. Without `center` the mean is not subtracted (RMS norm of the complex values: x / rms(|x|), mean 0).
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(&self, x: &Self::Buf, rows: usize, w: usize, eps: f32, center: bool, params: &Self::Buf, gamma_off: usize, beta_off: usize, y: &mut Self::Buf, stats: &mut Self::Buf);
    /// Backward pass of `layer_norm`: writes `dx`, adds the gamma / beta gradients to `grads`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_backward(&self, x: &Self::Buf, stats: &Self::Buf, dy: &Self::Buf, rows: usize, w: usize, center: bool, params: &Self::Buf, gamma_off: usize, dx: &mut Self::Buf, grads: &mut Self::Buf, dgamma_off: usize, dbeta_off: usize);

    /// RoPE of the queries and keys: reads the planar complex columns `[re_off + c]` / `[im_off + c]`
    /// (c < heads * head_dim) of `src` (row stride `src_ld`), rotates the (even, odd) pairs of every head by the
    /// angle of the row's position (row % seq_len) and writes them *head-planar* to `dst` (row stride
    /// 2 * heads * head_dim, head h at `h * 2 * head_dim`: `[re | im]`).
    #[allow(clippy::too_many_arguments)]
    fn rope_to_heads(&self, src: &Self::Buf, src_ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut Self::Buf);
    /// Backward pass of `rope_to_heads`: rotates the head-planar gradient back and writes it to the planar
    /// columns of `dst` (other columns untouched).
    #[allow(clippy::too_many_arguments)]
    fn rope_from_heads(&self, src: &Self::Buf, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut Self::Buf, dst_ld: usize, re_off: usize, im_off: usize);

    /// Row-wise softmax of `groups` blocks of `t x t` scores, in place; key j is visible to query i when
    /// `i - window <= j <= i`, all other weights are 0.
    fn softmax_window(&self, s: &mut Self::Buf, groups: usize, t: usize, window: usize);
    /// Backward pass: turns `dp` (gradient of the weights P) into the gradient of the scores,
    /// `ds = P * (dp - rowsum(P * dp))`, in place.
    fn softmax_window_backward(&self, p: &Self::Buf, dp: &mut Self::Buf, groups: usize, t: usize);
    /// Band attention (EngineConfig::band_chunk): row-wise softmax of `rows` rows of `n` = 2 chunk scores, in place.
    /// Row r is query i = r % t; its column jj is key j = ks + jj with ks = (max(i / chunk, 1) - 1) chunk; key j is
    /// visible when `i - window <= j <= i`, all other weights are 0.
    fn softmax_band(&self, s: &mut Self::Buf, rows: usize, n: usize, t: usize, chunk: usize, window: usize);
    /// Backward pass of `softmax_band` (rows of length n): ds = P * (dp - rowsum(P * dp)), in place.
    fn softmax_band_backward(&self, p: &Self::Buf, dp: &mut Self::Buf, rows: usize, n: usize);
    /// Hedgehog weights: per row i of the `groups` t x t blocks of nonnegative scores A, A_ij / (Σ_j A_ij + eps)
    /// over the causal window (j in [i - window, i]), 0 elsewhere; `sums` (groups x t) receives Σ_j A_ij + eps.
    fn normalize_window(&self, s: &mut Self::Buf, groups: usize, t: usize, window: usize, eps: f32, sums: &mut Self::Buf);
    /// Backward pass of `normalize_window` in place: dA_ij = (dp_ij - Σ_k dp_ik p_ik) / sum_i inside the window.
    fn normalize_window_backward(&self, p: &Self::Buf, sums: &Self::Buf, dp: &mut Self::Buf, groups: usize, t: usize, window: usize);
    /// Distillation loss of attention weights: per row i of the `groups` t x t blocks, the KL divergence
    /// Σ_j p_ij ln(p_ij / (a_ij + DISTILL_FLOOR)) of the student weights `a` from the teacher weights `p` over the causal
    /// window; returns the sum over the rows and writes d_a_ij = -scale p_ij / (a_ij + DISTILL_FLOOR) (0 outside).
    fn attention_distill(&self, p: &Self::Buf, a: &Self::Buf, groups: usize, t: usize, window: usize, scale: f32, d_a: &mut Self::Buf) -> f64;
    /// Hedgehog feature map: for every row and head, u = `u`[row, h·2hd .. (h+1)·2hd] (rows of heads·2hd floats),
    /// `phi`[row, h·4hd ..] = [softmax(u) | softmax(-u)] (rows of heads·4hd floats).
    fn hedgehog_features(&self, u: &Self::Buf, rows: usize, heads: usize, hd: usize, phi: &mut Self::Buf);
    /// Backward pass of `hedgehog_features`: writes `d_u` from `phi` and its gradient `d_phi`.
    fn hedgehog_features_backward(&self, phi: &Self::Buf, d_phi: &Self::Buf, rows: usize, heads: usize, hd: usize, d_u: &mut Self::Buf);

    /// Attention residual: `y = x`, `y_re += beta * att` (att is real, `rows x w`; the imaginary part passes).
    fn attention_residual(&self, x: &Self::Buf, att: &Self::Buf, rows: usize, w: usize, beta: f32, y: &mut Self::Buf);
    /// `out = beta * dy_re` (`rows x w`): the gradient of the attention output.
    fn real_part_scaled(&self, dy: &Self::Buf, rows: usize, w: usize, beta: f32, out: &mut Self::Buf);

    /// Gated unit on planar rows `[ar | br | ai | bi]` (each `hidden` wide): `g = a * split_silu(b)`, planar
    /// `rows x hidden`.
    fn gated(&self, h: &Self::Buf, rows: usize, hidden: usize, g: &mut Self::Buf);
    fn gated_backward(&self, h: &Self::Buf, dg: &Self::Buf, rows: usize, hidden: usize, dh: &mut Self::Buf);

    /// `y = x + beta * leaky_relu(o)` on planar rows (the complex leaky ReLU scales the whole value by `slope`
    /// where `re(o) <= 0`).
    #[allow(clippy::too_many_arguments)]
    fn leaky_residual(&self, o: &Self::Buf, x: &Self::Buf, rows: usize, w: usize, beta: f32, slope: f32, y: &mut Self::Buf);
    /// `d_o = beta * leaky_relu'(o) * dy`.
    #[allow(clippy::too_many_arguments)]
    fn leaky_residual_backward(&self, o: &Self::Buf, dy: &Self::Buf, rows: usize, w: usize, beta: f32, slope: f32, d_o: &mut Self::Buf);

    /// RMS norm of `rows` real rows of width `w`: `y = x / rms(x) * gamma` (gamma at `gamma_off`, w floats);
    /// `stats[r]` = 1 / rms of row r.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm(&self, x: &Self::Buf, rows: usize, w: usize, eps: f32, params: &Self::Buf, gamma_off: usize, y: &mut Self::Buf, stats: &mut Self::Buf);
    /// Backward pass of `rms_norm`: writes `dx`, adds the gamma gradient to `grads[dgamma_off ..]`.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_backward(&self, x: &Self::Buf, stats: &Self::Buf, dy: &Self::Buf, rows: usize, w: usize, params: &Self::Buf, gamma_off: usize, dx: &mut Self::Buf, grads: &mut Self::Buf, dgamma_off: usize);
    /// SwiGLU on real rows `[a | b]` (each `hidden` wide): `g = silu(a) * b`, `rows x hidden`.
    fn swiglu(&self, h: &Self::Buf, rows: usize, hidden: usize, g: &mut Self::Buf);
    fn swiglu_backward(&self, h: &Self::Buf, dg: &Self::Buf, rows: usize, hidden: usize, dh: &mut Self::Buf);
    /// Real RoPE: rotates the (even, odd) pairs of the `heads * head_dim` columns at `src_off` of every row of `src`
    /// (row stride `src_ld`) by `sign` times the angle of the row's position (row % seq_len) and writes them to the
    /// columns at `dst_off` of `dst` (row stride `dst_ld`). `sign` -1 is the backward pass.
    #[allow(clippy::too_many_arguments)]
    fn rope_rows(&self, src: &Self::Buf, src_ld: usize, src_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, sign: f32, dst: &mut Self::Buf, dst_ld: usize, dst_off: usize);

    /// Causal dilated wavelet convolution of complex values: for every row r (position t = r % seq_len) and
    /// channel j < w, `z[r, j] = sum_s g[r, s] sum_k c[s, k, j] * v[r - k 2^s, j]` over `scales` scales and `taps`
    /// taps, terms reaching before the start of the sequence left out. v and z are complex with the real part at
    /// column `re_off + j` and the imaginary part at `im_off + j` of rows of stride `ld` (the same for src and dst);
    /// the taps c are planar in `params` (`taps_re` / `taps_im`, each scales x taps x w). The scale gates
    /// `g[r, s] = 2 sigmoid(a[r, s])` come from the pre-activations `a[r * gate_ld + s]` of `gates = Some((a, gate_ld))`
    /// (selective mixer); `None`: g = 1.
    #[allow(clippy::too_many_arguments)]
    fn wavelet_conv(&self, v: &Self::Buf, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Self::Buf, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&Self::Buf, usize)>, z: &mut Self::Buf);
    /// Input gradient of `wavelet_conv`: `dv[r, j] = sum_s sum_k g[r + k 2^s, s] dz[r + k 2^s, j] conj(c[s, k, j])`
    /// (within the sequence); writes the v columns of `dv` (same layout).
    #[allow(clippy::too_many_arguments)]
    fn wavelet_conv_backward_input(&self, dz: &Self::Buf, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Self::Buf, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&Self::Buf, usize)>, dv: &mut Self::Buf);
    /// Tap gradient of `wavelet_conv`: `grads[c[s, k, j]] += sum_r g[r, s] dz[r, j] conj(v[r - k 2^s, j])`.
    #[allow(clippy::too_many_arguments)]
    fn wavelet_conv_backward_taps(&self, dz: &Self::Buf, v: &Self::Buf, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, scales: usize, taps: usize, gates: Option<(&Self::Buf, usize)>, grads: &mut Self::Buf, taps_re: usize, taps_im: usize);
    /// Gate gradient of `wavelet_conv`: `d_gates[r * gate_ld + s] = g'(a) sum_j Re(dz[r, j] conj(y_s[r, j]))` with
    /// `y_s = sum_k c[s, k] v[r - k 2^s]` and `g' = g (1 - g / 2)`; other columns of `d_gates` untouched.
    #[allow(clippy::too_many_arguments)]
    fn wavelet_conv_backward_gates(&self, dz: &Self::Buf, v: &Self::Buf, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &Self::Buf, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: (&Self::Buf, usize), d_gates: &mut Self::Buf);

    /// Norm of the complex heads (QK norm): `x` and `y` head-planar (row stride 2 heads hd, head h at h 2 hd:
    /// `[re | im]`); every head vector is divided by its RMS (`sqrt(mean_j |x_j|^2 + eps)`, no mean subtracted) and,
    /// with `scale = Some(off)`, multiplied by the complex scalar `c_h = params[off + h] + i params[off + heads + h]`.
    /// `stats[r * heads + h]` = 1 / RMS.
    #[allow(clippy::too_many_arguments)]
    fn head_norm(&self, x: &Self::Buf, rows: usize, heads: usize, hd: usize, eps: f32, params: &Self::Buf, scale: Option<usize>, y: &mut Self::Buf, stats: &mut Self::Buf);
    /// Backward pass of `head_norm`: writes `dx`; with a scale, `grads[off + h] (+ i grads[off + heads + h]) +=
    /// sum dy conj(x_hat)`.
    #[allow(clippy::too_many_arguments)]
    fn head_norm_backward(&self, x: &Self::Buf, stats: &Self::Buf, dy: &Self::Buf, rows: usize, heads: usize, hd: usize, params: &Self::Buf, scale: Option<usize>, dx: &mut Self::Buf, grads: &mut Self::Buf);

    /// Position phase of complex values, in place: the value at columns `re_off + c` / `im_off + c` (c = h hd + j <
    /// heads hd) of row r (stride `ld`) is multiplied by `exp(i sign (r % seq_len) base^(-j / hd))`. `sign` -1 undoes
    /// sign +1 (and is its backward pass).
    #[allow(clippy::too_many_arguments)]
    fn phase_rotate(&self, buf: &mut Self::Buf, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, base: f32, sign: f32);

    /// Bayes recurrence (complex linear attention with forgetting), per sequence and head h, over the rows of a
    /// sequence (t = r % seq_len), with w = heads hd and c = h hd + m, j < hd:
    ///   φq_t[m] = exp(i θ[t, c]),  φk_t[m] = exp(i θ[t, w + c])           (θ real, row stride `ld`)
    ///   λ_m = sigmoid(a_c) exp(i b_c)                                      (a = params[decay_off + c], b = params[decay_off + w + c])
    ///   S_t[m, j] = λ_m S_{t-1}[m, j] + φk_t[m] v_t[j]                     (v: re col h hd + j, im col 2w + h hd + j)
    ///   N_t[j]   = Σ_m conj(φq_t[m]) S_t[m, j]                              (written to `out`, same columns as v)
    /// GPU: the sequence is cut into chunks of `chunk` positions that run in parallel (local scans, then the chunk
    /// states carried over the chunks, then the contribution of the carried state); `states` keeps the state at the
    /// start of every chunk for the backward pass (sequences x heads x ceil(seq_len / chunk) x hd x hd x 2 floats),
    /// `scratch` holds `bayes_scratch_len` floats. The CPU computes the plain recurrence and ignores both.
    #[allow(clippy::too_many_arguments)]
    fn bayes_scan(&self, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, out: &mut Self::Buf, states: &mut Self::Buf, scratch: &mut Self::Buf);
    /// Backward pass of `bayes_scan` for the gradient `d_out` (columns of `out`): writes dθ (the columns of θ) into
    /// `d_theta` and dv (the v columns) into `d_v` (other columns untouched), adds the decay gradients to `grads`.
    /// `scratch`: `bayes_scratch_len` floats.
    #[allow(clippy::too_many_arguments)]
    fn bayes_scan_backward(&self, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, d_out: &Self::Buf, states: &Self::Buf, scratch: &mut Self::Buf, d_theta: &mut Self::Buf, d_v: &mut Self::Buf, grads: &mut Self::Buf);

    /// Bayes recurrence with the delta rule (Gated DeltaNet style, complex): as `bayes_scan`, but the state is
    /// overwritten at the key instead of summed up, with unit keys κ_t = φk_t / sqrt(hd) and a write strength
    /// β_t = sigmoid(θ[t, 3w + h hd]) (the imaginary part of the first θk column of the head):
    ///   S' = λ ⊙ S_{t-1},  u_j = Σ_m conj(κ[m]) S'[m, j]  (what the memory holds at κ),
    ///   S_t[m, j] = S'[m, j] + β κ[m] (v_t[j] − u_j)        (= (I − β κ κ^H) S' + β κ v^T),
    ///   N_t[j] = Σ_m conj(φq_t[m]) S_t[m, j].
    /// With β = 1 the value at key κ is replaced. GPU: one sequential scan per sequence and head (the value
    /// columns are independent), the state at the start of every chunk kept in `states` for the backward pass.
    #[allow(clippy::too_many_arguments)]
    fn bayes_delta_scan(&self, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, out: &mut Self::Buf, states: &mut Self::Buf, scratch: &mut Self::Buf);
    /// Backward pass of `bayes_delta_scan`: writes dθ (θq, θk and the β column) into `d_theta`, dv into `d_v`, adds
    /// the decay gradients to `grads`. `scratch`: `bayes_scratch_len` floats.
    #[allow(clippy::too_many_arguments)]
    fn bayes_delta_scan_backward(&self, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, d_out: &Self::Buf, states: &Self::Buf, scratch: &mut Self::Buf, d_theta: &mut Self::Buf, d_v: &mut Self::Buf, grads: &mut Self::Buf);

    /// Generalized Bayes recurrence (`mode` 1 = selective, 2 = Kalman; see `BayesVariant`), one scan per sequence
    /// and head like `bayes_delta_scan`. With the unit key κ = φk / sqrt(hd) and the decay parameters
    /// a, b, (g_a, g_b | q̃) = rows of params[decay_off..] (each w long, feature c = h hd + m):
    ///   selective: λ_t = sigmoid(a + g_a Im θ[t, 2w + c]) e^{i (b + g_b Im θ[t, 3w + c])},
    ///              S_t = λ_t S_{t-1} + φk_t v_t^T                                 (the plain sum, per-token decay)
    ///   Kalman:    λ = sigmoid(a) e^{ib}, ρ = |λ|², q = (1 − ρ) e^{q̃}, P_{-1} = 1,
    ///              P' = ρ P + q, D = mean_m P' + softplus(θ[t, 3w + h hd]), g = P' / D,
    ///              S' = λ S_{t-1}, e = v − κ^H S', S_t = S' + g κ e^T, P = P' − P'² / (hd D)
    ///   N_t[j] = Σ_m conj(φq_t[m]) S_t[m, j] (written to `out`). `states`: the state at the start of every chunk.
    #[allow(clippy::too_many_arguments)]
    fn bayes_gen_scan(&self, mode: u32, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, out: &mut Self::Buf, states: &mut Self::Buf, scratch: &mut Self::Buf);
    /// Backward pass of `bayes_gen_scan`: writes dθ (θq, θk and the Im columns the mode reads) into `d_theta`, dv
    /// into `d_v`, adds the decay-parameter gradients to `grads`. `scratch`: `bayes_scratch_len` floats.
    #[allow(clippy::too_many_arguments)]
    fn bayes_gen_scan_backward(&self, mode: u32, theta: &Self::Buf, v: &Self::Buf, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &Self::Buf, decay_off: usize, d_out: &Self::Buf, states: &Self::Buf, scratch: &mut Self::Buf, d_theta: &mut Self::Buf, d_v: &mut Self::Buf, grads: &mut Self::Buf);

    /// Pyramid attention, build: the Haar pyramid of keys and values per sequence and head. Level 0 are the keys
    /// `kh` (head-planar rows: per head [re(hd) | im(hd)]) and the values in `qkv` (re at column 2w + h hd + d, im
    /// at 5w + h hd + d, row stride 6w); level l >= 1 block b = mean of blocks 2b and 2b + 1 of level l - 1, stored
    /// head-planar in `pk` / `pv` at row s seq_len + pyramid_offset(seq_len, l) + b (rows x 2w floats each).
    #[allow(clippy::too_many_arguments)]
    /// With `gate` (offset of the filter u, `EngineConfig::pyramid_gate`): block = g first + (1 - g) second half,
    /// g = sigmoid(u_{l,h} . (k_first - k_second)), for keys and values; without it g = 1/2.
    fn pyramid_build(&self, kh: &Self::Buf, qkv: &Self::Buf, rows: usize, seq_len: usize, heads: usize, hd: usize, params: &Self::Buf, gate: Option<usize>, pk: &mut Self::Buf, pv: &mut Self::Buf);
    /// Pyramid attention: for every row (position t) and head, one softmax over the candidates of
    /// `pyramid_levels(t, window, blocks)`: score = scale Re(q conj(key)) + bias(level), bias(l) = (ln 2 + a_h) l +
    /// c_h [l > 0] with a = params[bias_off + h], c = params[bias_off + heads + h]; output Σ p value written to
    /// `att` (rows x 2w: re at h hd + d, im at w + h hd + d). `lse` (rows x heads) keeps the log-sum-exp.
    #[allow(clippy::too_many_arguments)]
    fn pyramid_attention(&self, qh: &Self::Buf, kh: &Self::Buf, qkv: &Self::Buf, pk: &Self::Buf, pv: &Self::Buf, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &Self::Buf, bias_off: usize, scale: f32, ext: PyramidExt, att: &mut Self::Buf, lse: &mut Self::Buf);
    /// Backward pass of `pyramid_attention` for `d_att`: writes d_qh, ADDS the key and value gradients to `d_kh`
    /// (level 0 keys), `d_qkv` (level 0 values, V columns) and `d_pk` / `d_pv` (levels >= 1), adds the bias
    /// gradients to `grads`. `d_kh`, `d_pk`, `d_pv` and the V columns of `d_qkv` must start at zero. `att` is the
    /// output of `pyramid_attention` (the GPU kernel uses Σ p dp = d_att . att per row and head).
    #[allow(clippy::too_many_arguments)]
    fn pyramid_attention_backward(&self, qh: &Self::Buf, kh: &Self::Buf, qkv: &Self::Buf, pk: &Self::Buf, pv: &Self::Buf, lse: &Self::Buf, att: &Self::Buf, d_att: &Self::Buf, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &Self::Buf, bias_off: usize, scale: f32, ext: PyramidExt, d_qh: &mut Self::Buf, d_kh: &mut Self::Buf, d_qkv: &mut Self::Buf, d_pk: &mut Self::Buf, d_pv: &mut Self::Buf, grads: &mut Self::Buf);
    /// Backward pass of `pyramid_build`: pushes the gradients of every level >= 1 down to its two halves (from the top
    /// level), so that level 0 ends up in `d_kh` and the V columns of `d_qkv` (added). Overwrites `d_pk` / `d_pv`.
    /// With `gate`, the filter gradients are added to `grads` (kh, qkv, pk, pv: the forward inputs and pyramid).
    #[allow(clippy::too_many_arguments)]
    fn pyramid_build_backward(&self, kh: &Self::Buf, qkv: &Self::Buf, pk: &Self::Buf, pv: &Self::Buf, params: &Self::Buf, gate: Option<usize>, rows: usize, seq_len: usize, heads: usize, hd: usize, d_pk: &mut Self::Buf, d_pv: &mut Self::Buf, d_kh: &mut Self::Buf, d_qkv: &mut Self::Buf, grads: &mut Self::Buf);

    /// Factorized output, second factor: for rows r < `rows` (x row and group id at row_off + r; logits row r) with
    /// group a = groups[row_off + r] (IGNORE_TARGET: row of zeros),
    /// `logits[r, b] = x_re · Er[v] + x_im · Ei[v] + bias[v]` for v = a group + b < vocab (b < group; −1e30 for
    /// v ≥ vocab). x: planar rows (2w).
    #[allow(clippy::too_many_arguments)]
    fn group_member_logits(&self, x: &Self::Buf, row_off: usize, rows: usize, w: usize, params: &Self::Buf, emb_re: usize, emb_im: usize, bias: usize, groups: &Self::Ids, group: usize, vocab: usize, logits: &mut Self::Buf);
    /// Backward pass of `group_member_logits` for the logit gradient `d_logits`: adds dx to `dx` and the embedding
    /// and bias gradients to `grads`.
    #[allow(clippy::too_many_arguments)]
    fn group_member_logits_backward(&self, d_logits: &Self::Buf, x: &Self::Buf, row_off: usize, rows: usize, w: usize, params: &Self::Buf, emb_re: usize, emb_im: usize, bias: usize, groups: &Self::Ids, group: usize, vocab: usize, dx: &mut Self::Buf, grads: &mut Self::Buf);

    /// Softmax cross-entropy of `rows x vocab` logits against `targets[t_off ..]`: returns the summed loss and
    /// replaces the logits by `scale * (softmax - onehot)` (the gradient of `scale * loss`). Rows whose target is
    /// `IGNORE_TARGET` add no loss and get a zero gradient.
    fn cross_entropy(&self, logits: &mut Self::Buf, rows: usize, vocab: usize, targets: &Self::Ids, t_off: usize, scale: f32) -> f64;
    /// Distillation loss against a teacher's logits `teacher` (rows x vocab, same layout): the gradient of
    /// `scale * (alpha CE(target) + (1 - alpha) KL(q || p))` with p = softmax(logits), q = softmax(teacher), i.e.
    /// `scale * (p - alpha onehot - (1 - alpha) q)`, replaces the logits. Returns the summed cross-entropy of the
    /// targets (the language-model loss, comparable with `cross_entropy`). Ignored rows get a zero gradient.
    #[allow(clippy::too_many_arguments)]
    fn distill_cross_entropy(&self, logits: &mut Self::Buf, teacher: &Self::Buf, rows: usize, vocab: usize, targets: &Self::Ids, t_off: usize, scale: f32, alpha: f32) -> f64;
    /// A second backend on the same device and stream (buffers of both can be mixed; the teacher of a distillation
    /// runs on it).
    fn sibling(&self) -> Self
    where
        Self: Sized;

    /// Embedding lookup: planar rows from the tables Er (`re_off`) and Ei (`im_off`), each `vocab x w`.
    #[allow(clippy::too_many_arguments)]
    fn embed(&self, params: &Self::Buf, re_off: usize, im_off: usize, ids: &Self::Ids, ids_off: usize, rows: usize, w: usize, out: &mut Self::Buf);
    /// Backward pass: adds the planar rows of `dx` to the gradient rows of their tokens.
    #[allow(clippy::too_many_arguments)]
    fn embed_backward(&self, dx: &Self::Buf, ids: &Self::Ids, ids_off: usize, rows: usize, w: usize, grads: &mut Self::Buf, re_off: usize, im_off: usize);

    /// AdamW step on `params[..len]` with the gradients `grads` and the moments `m`, `v`
    /// (`grad_scale` multiplies the gradients first; `step` counts from 1 for the bias correction).
    #[allow(clippy::too_many_arguments)]
    fn adamw(&self, params: &mut Self::Buf, grads: &Self::Buf, m: &mut Self::Buf, v: &mut Self::Buf, len: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, grad_scale: f32, step: u64);
}
