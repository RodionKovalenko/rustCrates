//! The model: parameter layout, initialization, forward pass and hand-written backward pass.
//!
//! All parameters live in one flat buffer (`params`), their gradients in a second one of the same layout (`grads`),
//! so that clipping and AdamW are single passes. Complex weights W (k x n) are two segments Wr, Wi; a complex
//! product uses the block matrix W' = [[Wr, Wi], [-Wi, Wr]] (2k x 2n), rebuilt from the parameters after every
//! update (`refresh_blocks`):
//!
//!   forward   Y' = X' W'          with X' = [Xr | Xi] (planar rows), Y' = [Yr | Yi]
//!   backward  dX' = dY' W'^T,  G = X'^T dY'  ->  dWr = G11 + G22, dWi = G12 - G21
//!
//! Gradients are dL/d(real part) + i dL/d(imaginary part) throughout (the convention of the RM layers).

use rand::{Rng, RngExt, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::backend::{bayes_scratch_len, Backend, Gemm, Rope, DISTILL_FLOOR, HEDGEHOG_EPS, IGNORE_TARGET};
use crate::neural_networks::network_layers::wavelet_network::decompose_in_wavelet_2d_levels;

pub mod real;
pub mod decode;

/// Scales (dilations 1, 2, 4, ... 2^(scales - 1)) and taps per scale of the wavelet mixer: reach
/// (taps - 1) 2^(scales - 1) + 1 = 449 positions.
pub const WAVELET_SCALES: usize = 7;
pub const WAVELET_TAPS: usize = 8;

/// Where the causal complex wavelet mixer goes. The mixer: [v | g] = h Wvg, z = sum over scales of the causal
/// dilated convolution of v (complex taps per channel, initialized as Morlet wavelets), u = z * split_silu(g),
/// out = u Wo (h: the normed layer input, shared with the attention).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum WaveletMixer {
    #[default]
    None,
    /// Odd layers have the mixer instead of the attention.
    Hybrid,
    /// Every layer has the mixer as a second branch next to the attention.
    Parallel,
    /// Two mixer layers per attention layer: attention only in layers 2, 5, 8, ... (counted from 0).
    Hybrid2,
}

/// Where the Bayes recurrence replaces the attention (`bayes_layers`). The Bayes layer: [θq | θk] = Re(h Wθ),
/// [v | g] = h Wvg, φ = exp(iθ) (complex Fourier features), S_t = λ ⊙ S_{t-1} + φk_t ⊗ v_t (complex decay λ per
/// feature), N_t = φq_t^H S_t, u = N ⊙ split_silu(g), y = RMSNorm(u) (complex γ, β), out = y Wo. No T x T matrix.
/// How the Bayes state is updated (`BayesVariant`, see `Backend::bayes_gen_scan`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BayesVariant {
    /// The plain sum with fixed decays (or the delta rule with `bayes_delta`).
    #[default]
    Sum,
    /// Selective: the memory |λ| and the rotation arg λ of every feature depend on the token,
    /// λ_t = sigmoid(a + g_a Im θq_t) e^{i (b + g_b Im θk_t)} with gains g_a, g_b per feature that start at 0.
    Selective,
    /// Kalman: every feature carries an uncertainty P (prediction P' = |λ|² P + q, q = (1 − |λ|²) e^{q̃}); the
    /// token writes at the unit key κ with the gain g = P' / (mean P' + r_t), r_t = softplus(Im of the first θk
    /// column of the head): S = λ S + g κ (v − κ^H λ S), P = P' (1 − g / hd).
    Kalman,
}

impl BayesVariant {
    /// Mode argument of `Backend::bayes_gen_scan`.
    pub fn mode(self) -> u32 {
        match self {
            BayesVariant::Sum => 0,
            BayesVariant::Selective => 1,
            BayesVariant::Kalman => 2,
        }
    }

    /// Rows of the decay parameters [rows, w]: a, b (+ g_a, g_b selective; + q̃ Kalman).
    pub fn decay_rows(self) -> usize {
        match self {
            BayesVariant::Sum => 2,
            BayesVariant::Selective => 4,
            BayesVariant::Kalman => 3,
        }
    }
}

fn is_sum(v: &BayesVariant) -> bool {
    *v == BayesVariant::Sum
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BayesLayers {
    #[default]
    None,
    /// Attention in the even layers, Bayes recurrence in the odd ones (like the hybrid wavelet mixer).
    Hybrid,
    /// Attention only in layers L/2 − 1 and L − 1 (5 and 11 of 12), Bayes recurrence elsewhere.
    TwoAttention,
    /// No attention: Bayes recurrence in every layer.
    NoAttention,
    /// The three mixers in turn: attention in layers l % 3 == 0, the wavelet mixer in l % 3 == 1, the Bayes
    /// recurrence in l % 3 == 2 (every layer with its own feed-forward block).
    Triple,
}

/// Base of the channel frequencies base^(-j / head_dim) of the value phase (`value_phase`).
pub const VALUE_PHASE_BASE: f32 = 10000.0;


/// Size of the raw token vectors that the wavelet decomposition compresses to the model width.
pub const EMBEDDING_DIM_ORIGINAL: usize = 512;
pub const NORM_EPSILON: f32 = 1e-8;
pub const LEAKY_SLOPE: f32 = 0.01;

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EngineConfig {
    pub vocab_size: usize,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn_hidden: usize,
    /// Each token attends to itself and the `window` tokens before it.
    pub window: usize,
    /// Training sequence length (tokens per sample).
    pub seq_len: usize,
    /// Attention weights the complex values (real and imaginary part of V) and writes into both halves of the
    /// residual stream; false: only Re(V), written into the real half (the RM model).
    #[serde(default)]
    pub complex_values: bool,
    /// Plain residuals `x + attention`, `x + feed-forward` and a layer norm before the head; false: residuals scaled
    /// by `residual_beta` and a leaky ReLU on the feed-forward output (the RM model).
    #[serde(default)]
    pub standard_residual: bool,
    /// RoPE with base 10000 and unclamped angles; false: base 1250 with angles clamped to [-1, 1] (the RM model,
    /// where pair i cannot tell positions beyond 1250^(2i/head_dim) apart).
    #[serde(default)]
    pub standard_rope: bool,
    /// Real-valued control model (`model::real`): RMSNorm, attention with output projection, SwiGLU, no complex
    /// numbers; `width` and `ffn_hidden` are real sizes.
    /// Attention scores as the Hermitian product Re(q conj(k)) of the rotated complex queries and keys instead of
    /// ComplexToLinear projections to real vectors.
    #[serde(default)]
    pub hermitian_scores: bool,
    /// Complex output projection Wo (w x w) of the attention before the residual (needs `complex_values`).
    #[serde(default)]
    pub attention_output: bool,
    /// Norms divide by the RMS of the complex values without subtracting the mean (complex RMS norm).
    #[serde(default)]
    pub rms_norm: bool,
    /// Output projections (Wo, W2) initialized smaller by 1 / sqrt(2 layers), as in GPT-2.
    #[serde(default)]
    pub scaled_init: bool,
    /// Logits Re<x, e_v> of the final complex state with the embedding of token v (weight tying; no ComplexToLinear
    /// and no separate head matrix).
    #[serde(default)]
    pub tied_head: bool,
    /// Causal complex wavelet mixer (`WaveletMixer`): in place of every second attention or next to every attention.
    #[serde(default)]
    pub wavelet_mixer: WaveletMixer,
    /// QK norm: the rotated complex queries and keys of every head are divided by their RMS; the queries are then
    /// multiplied by a learned complex scalar per head (temperature and phase of the Hermitian score). Needs
    /// `hermitian_scores`.
    #[serde(default)]
    pub qk_norm: bool,
    /// Value phase: V of position s is multiplied by exp(i s f_j), the attention output of position t by
    /// exp(-i t f_j) (f_j = VALUE_PHASE_BASE^(-j / head_dim) per channel j of a head), so that every weighted value
    /// carries its relative distance t - s as a phase. Needs `complex_values`.
    #[serde(default)]
    pub value_phase: bool,
    /// Selective wavelet mixer: the scales are weighted per token by gates 2 sigmoid(Re(h Wsel)) (Wsel complex,
    /// w x scales, initialized 0: all gates 1 at the start).
    #[serde(default)]
    pub selective_mixer: bool,
    /// Learned similarity in place of softmax (Hedgehog, Zhang et al., ICLR 2024): per head a feature map
    /// φ(x) = [softmax(u) | softmax(-u)], u = [Re | Im](x W_h) with complex W_h (hd x hd, separate for q and k,
    /// initialized to the identity); attention weights φ(q_i)·φ(k_j) / Σ_j φ(q_i)·φ(k_j) over the causal window.
    /// A kernel φ(q)·φ(k) can also be summed as a running state (linear in the context length). Needs
    /// `hermitian_scores`.
    #[serde(default)]
    pub hedgehog: bool,
    /// Bayes recurrence (`BayesLayers`) in place of attention layers; excludes the wavelet mixer.
    #[serde(default)]
    pub bayes_layers: BayesLayers,
    /// Bayes layers with the delta rule (Gated DeltaNet style, see `Backend::bayes_delta_scan`): the state is
    /// overwritten at the (unit) key κ = φk / sqrt(hd) with strength β = sigmoid(Im of the first θk column of the
    /// head) instead of summed up, so that old associations can be replaced. Same parameters as without.
    #[serde(default)]
    pub bayes_delta: bool,
    /// Update rule of the Bayes state (selective decays or Kalman gains); excludes `bayes_delta`.
    #[serde(default, skip_serializing_if = "is_sum")]
    pub bayes_variant: BayesVariant,
    /// Pyramid attention in place of the full softmax attention (0: off): every query sees the last `window`
    /// tokens one by one and, further back, about `pyramid_blocks` blocks per level of a Haar pyramid of keys and
    /// values (blocks of 2, 4, 8, ... tokens), one softmax over all of them (see `Backend::pyramid_attention`).
    /// Cost per query ~ window + pyramid_blocks log2(T / window); no T x T matrix; no parameters that depend on T.
    #[serde(default)]
    pub pyramid_blocks: usize,
    /// Factorized output: token v = (group a, member b), P(v | x) = P(a | x) · P(b | a, x) with A ≈ B ≈ sqrt(V):
    /// group logits Re<x, G_a> + c_a, member logits Re<x, e_v> + b_v over the members of the group only (needs
    /// `tied_head`).
    #[serde(default)]
    pub factorized_head: bool,
    /// Torus output (documentation section 12c): token v = coordinates (k1, k2, k3), each one of K = ceil(V^(1/3))
    /// positions (K = 37 for the GPT-NeoX vocabulary, coordinates from a clustering of trained embeddings in
    /// `tokenizers/torus_gptneox.bin`), P(v | x) = P(k1 | x) P(k2 | k1, x) P(k3 | k1, k2, x); every factor is a small
    /// SwiGLU layer (hidden 2w) on x plus a learned vector of the earlier coordinates, then K logits. Replaces the
    /// V-way softmax (about half the training cost).
    #[serde(default)]
    pub torus_head: bool,
    /// Hybrid torus output: the F most frequent tokens get their own class in the first factor (predicted directly);
    /// only the other tokens go over the torus, as class F + k1 and then P(k2 | k1), P(k3 | k1, k2). Places from
    /// `tokenizers/torus_gptneox_f2048.bin` (context clustering, `kaggle/torus_coords_context.py`) for F = 2048.
    #[serde(default)]
    pub torus_frequent: usize,
    /// Hidden width of the first torus factor in units of w (0: 2 w like the other factors).
    #[serde(default)]
    pub torus_first_scale: usize,
    /// Compute windowed attention as the full T x T matrix (as before the band kernel); only for comparisons.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dense_attention: bool,
    /// Pyramid attention, adaptive refinement (0: off): per query and head, `pyramid_refine` times the block of
    /// level >= 1 whose two halves carry the most softmax mass (block score corrected by its Haar detail:
    /// log(e^{s(left)} + e^{s(right)})) is replaced by its two halves, so that a block that hides a matching token
    /// is opened down to that token. CPU only for now.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pyramid_refine: usize,
    /// Pyramid attention: the last `pyramid_detail_heads` heads see the blocks through their Haar details instead of
    /// their means: score bias(l) + ln cosh(u), value tanh(u) D_v with u = scale Re(q conj D_k), D = (left - right) / 2
    /// (the softmax over +D and -D: the half that fits the query). CPU only for now.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pyramid_detail_heads: usize,
    /// Pyramid attention: learned content filter per level and head instead of the Haar mean: block = g left +
    /// (1 - g) right with g = sigmoid(u_{l,h} . (k_left - k_right)), u = 0 at the start (= Haar). CPU only for now.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pyramid_gate: bool,
    /// Pyramid attention: every block-mean candidate of level >= 1 keeps its mean and adds its Haar detail as a
    /// correction with a learned strength alpha per level and head (0 at the start = plain pyramid): score
    /// + alpha ln cosh(u), value + alpha tanh(u) D_v, u = scale Re(q conj D_k); alpha = 1 on level 1 is exactly the
    /// softmax over the two tokens. CPU and tiled CUDA kernels.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pyramid_detail_correction: bool,
    #[serde(default)]
    pub real: bool,
    /// Real model: key/value heads of grouped-query attention (0 = `heads`; `heads` must be a multiple).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub kv_heads: usize,
    /// Real model: size of a head (0 = width / heads), e.g. 128 at width 1024 with 16 heads in Qwen3.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub head_size: usize,
    /// Base of the rotary frequencies (0 = the default of `standard_rope`), e.g. 1e6 in Qwen3.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub rope_base: f32,
    /// Tokenizer file the model was trained with (empty: the GPT-NeoX tokenizer of the project).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tokenizer: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        // New models: full attention over the sequence, complex values, plain residuals (checkpoints without these
        // fields keep the RM behaviour, see the serde defaults).
        Self { vocab_size: 50282, width: 256, layers: 12, heads: 4, ffn_hidden: 1024, window: 512, seq_len: 512, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: false, attention_output: false, rms_norm: false, scaled_init: false, tied_head: false, wavelet_mixer: WaveletMixer::None, qk_norm: false, value_phase: false, selective_mixer: false, hedgehog: false, bayes_layers: BayesLayers::None, bayes_delta: false, bayes_variant: BayesVariant::Sum, pyramid_blocks: 0, factorized_head: false, torus_head: false, torus_frequent: 0, torus_first_scale: 0, dense_attention: false, pyramid_refine: 0, pyramid_detail_heads: 0, pyramid_gate: false, pyramid_detail_correction: false, real: false, kv_heads: 0, head_size: 0, rope_base: 0.0, tokenizer: String::new() }
    }
}

impl EngineConfig {
    /// Residual scale: 1 / (3 * layers)^(1/4) in the RM model, 1 with plain residuals.
    pub fn residual_beta(&self) -> f32 {
        if self.standard_residual {
            return 1.0;
        }
        (1.0 / (3.0 * self.layers as f64).powf(0.25)) as f32
    }

    pub fn rope(&self) -> Rope {
        if self.rope_base > 0.0 {
            return Rope { base: self.rope_base, clamp: false };
        }
        if self.standard_rope { Rope { base: 10000.0, clamp: false } } else { Rope { base: super::ROPE_BASE as f32, clamp: true } }
    }

    /// Makes the tokenizer of this model the one used for encoding and decoding (before the first use).
    pub fn select_tokenizer(&self) -> Result<(), String> {
        if self.tokenizer.is_empty() {
            return Ok(());
        }
        crate::neural_networks::utils::tokenizer::use_tokenizer(&self.tokenizer)
    }

    /// The pyramid extensions of this configuration (refinement, detail heads; the correction offset is per layer).
    pub fn pyramid_ext(&self) -> super::backend::PyramidExt {
        super::backend::PyramidExt { refine: self.pyramid_refine, detail_heads: self.pyramid_detail_heads, correction: None }
    }

    /// Features per position of the final hidden states (2w planar complex, w real).
    /// Whether layer `l` has an attention / a wavelet mixer.
    /// Band attention: with hermitian scores and a window shorter than the sequence, the scores are computed in
    /// chunks of `window` queries against the 2 window keys before and at them (T x 2W instead of T x T); the result
    /// is the same windowed softmax attention. The last chunk may be shorter. Returns the chunk length (= window).
    pub fn band_chunk(&self) -> Option<usize> {
        let (t, w) = (self.seq_len, self.window);
        (self.hermitian_scores && !self.hedgehog && self.pyramid_blocks == 0 && !self.dense_attention && w > 0 && w < t).then_some(w)
    }

    /// Columns of one attention weight row: 2 window with band attention, otherwise T.
    pub fn attention_columns(&self) -> usize {
        self.band_chunk().map_or(self.seq_len, |c| 2 * c)
    }

    pub fn layer_has_attention(&self, l: usize) -> bool {
        match self.bayes_layers {
            BayesLayers::None => {}
            BayesLayers::Hybrid => return l % 2 == 0,
            BayesLayers::TwoAttention => return l + 1 == self.layers / 2 || l + 1 == self.layers,
            BayesLayers::NoAttention => return false,
            BayesLayers::Triple => return l % 3 == 0,
        }
        match self.wavelet_mixer {
            WaveletMixer::Hybrid => l % 2 == 0,
            WaveletMixer::Hybrid2 => l % 3 == 2,
            WaveletMixer::None | WaveletMixer::Parallel => true,
        }
    }

    pub fn layer_has_mixer(&self, l: usize) -> bool {
        if self.bayes_layers == BayesLayers::Triple {
            return l % 3 == 1;
        }
        match self.wavelet_mixer {
            WaveletMixer::None => false,
            WaveletMixer::Hybrid => l % 2 == 1,
            WaveletMixer::Parallel => true,
            WaveletMixer::Hybrid2 => l % 3 != 2,
        }
    }

    /// Whether layer `l` has a Bayes recurrence (every layer without attention when `bayes_layers` is set).
    pub fn layer_has_bayes(&self, l: usize) -> bool {
        match self.bayes_layers {
            BayesLayers::None => false,
            BayesLayers::Triple => l % 3 == 2,
            _ => !self.layer_has_attention(l),
        }
    }

    /// Positions per chunk of the Bayes recurrence (the chunks run in parallel on the GPU).
    pub fn bayes_chunk(&self) -> usize {
        if self.seq_len >= 256 { 64 } else { 16 }
    }

    /// Factorized output: (groups A, members per group B), B = ceil(sqrt(V)), A = ceil(V / B).
    /// Positions per torus coordinate: the smallest K with K^3 >= V (minus the frequent tokens).
    pub fn torus_k(&self) -> usize {
        assert!(self.torus_frequent < self.vocab_size, "torus_frequent {} must be below the vocabulary size {}", self.torus_frequent, self.vocab_size);
        let n = self.vocab_size - self.torus_frequent;
        let mut k = (n as f64).cbrt().floor().max(1.0) as usize;
        while k * k * k < n {
            k += 1;
        }
        k
    }

    /// Torus coordinates (k1, k2, k3) of token v: the clustering of `tokenizers/torus_gptneox.bin` for the GPT-NeoX
    /// vocabulary, otherwise the base-K digits of v.
    pub fn torus_coordinates(&self, v: u32) -> (u32, u32, u32) {
        let k = self.torus_k() as u32;
        if self.vocab_size == TORUS_GPTNEOX.len() / 3 && self.tokenizer.is_empty() {
            let c = &TORUS_GPTNEOX[3 * v as usize..3 * v as usize + 3];
            (c[0] as u32, c[1] as u32, c[2] as u32)
        } else {
            (v / (k * k), (v / k) % k, v % k)
        }
    }

    /// Place of token v in the torus output: its own class of the first factor (frequent token) or coordinates.
    /// For the GPT-NeoX vocabulary with F = 2048 from `tokenizers/torus_gptneox_f2048.bin`, otherwise tokens
    /// 0..F are the frequent ones and the others get the base-K digits of v - F.
    pub fn torus_place(&self, v: u32) -> TorusPlace {
        let f = self.torus_frequent as u32;
        if f == 0 {
            let (k1, k2, k3) = self.torus_coordinates(v);
            return TorusPlace::Rare(k1, k2, k3);
        }
        if f == TORUS_F2048_FREQUENT && self.vocab_size == TORUS_GPTNEOX_F2048.len() / 4 && self.tokenizer.is_empty() {
            let e = &TORUS_GPTNEOX_F2048[4 * v as usize..4 * v as usize + 4];
            let first = u16::from_le_bytes([e[0], e[1]]) as u32;
            return if first < f { TorusPlace::Frequent(first) } else { TorusPlace::Rare(first - f, e[2] as u32, e[3] as u32) };
        }
        if v < f {
            return TorusPlace::Frequent(v);
        }
        let (k, r) = (self.torus_k() as u32, v - f);
        TorusPlace::Rare(r / (k * k), (r / k) % k, r % k)
    }

    pub fn output_groups(&self) -> (usize, usize) {
        let b = (self.vocab_size as f64).sqrt().ceil() as usize;
        (self.vocab_size.div_ceil(b), b)
    }

    pub fn hidden_features(&self) -> usize {
        if self.real { self.width } else { 2 * self.width }
    }

    /// Columns of the attention output per row: w (Re(V) only) or 2w (planar complex).
    pub fn attention_width(&self) -> usize {
        if self.complex_values { 2 * self.width } else { self.width }
    }

    /// Named architectures for comparison runs: `rm` (pretraining runs 1-3), `rm-pos` (+ full attention window and
    /// standard RoPE), `complex-v` (+ complex values), `new` (+ plain residuals = the default).
    pub fn preset(name: &str) -> Option<Self> {
        let rm = Self::rm();
        match name {
            "rm" => Some(rm),
            "rm-pos" => Some(Self { window: rm.seq_len, standard_rope: true, ..rm }),
            "complex-v" => Some(Self { window: rm.seq_len, standard_rope: true, complex_values: true, ..rm }),
            "new" => Some(Self::default()),
            "herm" => Some(Self { hermitian_scores: true, ..Self::default() }),
            "wo" => Some(Self { attention_output: true, ..Self::default() }),
            "herm-wo" => Some(Self { hermitian_scores: true, attention_output: true, ..Self::default() }),
            "herm-wo-init" => Some(Self { hermitian_scores: true, attention_output: true, scaled_init: true, ..Self::default() }),
            "herm-wo-rms" => Some(Self { hermitian_scores: true, attention_output: true, rms_norm: true, ..Self::default() }),
            "herm-wo-tied" => Some(Self { hermitian_scores: true, attention_output: true, tied_head: true, ..Self::default() }),
            "herm-wo-wav-hybrid" => Some(Self { hermitian_scores: true, attention_output: true, wavelet_mixer: WaveletMixer::Hybrid, ..Self::default() }),
            "herm-wo-wav-parallel" => Some(Self { hermitian_scores: true, attention_output: true, wavelet_mixer: WaveletMixer::Parallel, ..Self::default() }),
            "herm-wo-all" => Some(Self { hermitian_scores: true, attention_output: true, scaled_init: true, rms_norm: true, tied_head: true, ..Self::default() }),
            "herm-wo-all-wav-hybrid" => Some(Self { wavelet_mixer: WaveletMixer::Hybrid, ..Self::preset("herm-wo-all").unwrap() }),
            // Round 3, each on herm-wo-all-wav-hybrid: QK norm, value phase, selective mixer, two mixers per attention.
            "herm-wo-all-wav-hybrid-qknorm" => Some(Self { qk_norm: true, ..Self::preset("herm-wo-all-wav-hybrid").unwrap() }),
            "herm-wo-all-wav-hybrid-vphase" => Some(Self { value_phase: true, ..Self::preset("herm-wo-all-wav-hybrid").unwrap() }),
            "herm-wo-all-wav-hybrid-selective" => Some(Self { selective_mixer: true, ..Self::preset("herm-wo-all-wav-hybrid").unwrap() }),
            "herm-wo-all-wav-hybrid2" => Some(Self { wavelet_mixer: WaveletMixer::Hybrid2, ..Self::preset("herm-wo-all").unwrap() }),
            // Round 4: the winners of round 3 together (QK norm, selective mixer, two mixers per attention).
            "herm-wo-all-wav-hybrid-hh" => Some(Self { hedgehog: true, ..Self::preset("herm-wo-all-wav-hybrid").unwrap() }),
            "herm-wo-all-wav-hybrid2-qk-sel" => Some(Self { qk_norm: true, selective_mixer: true, ..Self::preset("herm-wo-all-wav-hybrid2").unwrap() }),
            // Round 5, the Bayes models (complex Fourier features, complex damped recurrence, Hermitian readout and
            // normalization) against herm-wo-all-wav-hybrid: Bayes recurrence in place of the wavelet mixer; with only
            // two attention layers and the factorized output; without attention and with the factorized output.
            "bayes-hybrid" => Some(Self { bayes_layers: BayesLayers::Hybrid, ..Self::preset("herm-wo-all").unwrap() }),
            "bayes-2attn" => Some(Self { bayes_layers: BayesLayers::TwoAttention, factorized_head: true, ..Self::preset("herm-wo-all").unwrap() }),
            // Round 8: attention, wavelet mixer and Bayes recurrence in turn (4 layers each); with a local attention
            // window of 64 positions (the sharp heads of the distillation diagnosis attend within ~5-35 positions).
            "bayes-triple" => Some(Self { bayes_layers: BayesLayers::Triple, ..Self::preset("herm-wo-all").unwrap() }),
            // Student of a Qwen3 teacher (distillation): bayes-triple with twice the layers (the wavelet mixer needs a width of
            // 512 / 2^k) and the Qwen3 vocabulary
            // (151936 rows; the tokenizer comes from the shards / the teacher).
            "bayes-triple-qwen" => Some(Self { vocab_size: 151936, layers: 24, window: 512, seq_len: 512, ..Self::preset("bayes-triple").unwrap() }),
            // Round 10: the Bayes layers of bayes-triple with the delta rule (overwrite instead of sum).
            "bayes-triple-delta" => Some(Self { bayes_delta: true, ..Self::preset("bayes-triple").unwrap() }),
            // Round 14: selective decays (memory and rotation per token) / Kalman gains (uncertainty per feature).
            "bayes-triple-sel" => Some(Self { bayes_variant: BayesVariant::Selective, ..Self::preset("bayes-triple").unwrap() }),
            "bayes-triple-kalman" => Some(Self { bayes_variant: BayesVariant::Kalman, ..Self::preset("bayes-triple").unwrap() }),
            // Round 11: bayes-triple with pyramid attention (64 tokens exact, then 32 blocks per level).
            "bayes-triple-pyramid" => Some(Self { window: 64, pyramid_blocks: 32, ..Self::preset("bayes-triple").unwrap() }),
            // The pyramid model with the delta rule in its Bayes layers.
            "bayes-triple-pyramid-delta-torus" => Some(Self { torus_head: true, ..Self::preset("bayes-triple-pyramid-delta").unwrap() }),
            // Hybrid torus (12c, second version): 2048 frequent tokens direct, context-clustered torus places for the
            // rest, first factor twice as wide (hidden 4 w).
            // Round 13: pyramid with the exact window of bayes-triple (512 tokens) plus blocks for everything further back.
            "bayes-triple-pyramid512" => Some(Self { window: 512, ..Self::preset("bayes-triple-pyramid").unwrap() }),
            // Round 13: the best base model of round 12 (window 512, no delta) with the hybrid torus output.
            "bayes-triple-torus2" => Some(Self { torus_head: true, torus_frequent: TORUS_F2048_FREQUENT as usize, torus_first_scale: 4, ..Self::preset("bayes-triple").unwrap() }),
            "bayes-triple-pyramid-delta-torus2" => Some(Self { torus_frequent: TORUS_F2048_FREQUENT as usize, torus_first_scale: 4, ..Self::preset("bayes-triple-pyramid-delta-torus").unwrap() }),
            "bayes-triple-pyramid-delta" => Some(Self { bayes_delta: true, ..Self::preset("bayes-triple-pyramid").unwrap() }),
            // Round 14: the pyramid with adaptive refinement, with Haar-detail heads, with a learned content filter.
            "bayes-triple-pyramid-refine" => Some(Self { pyramid_refine: 16, ..Self::preset("bayes-triple-pyramid-delta").unwrap() }),
            "bayes-triple-pyramid-detail" => Some(Self { pyramid_detail_heads: 2, ..Self::preset("bayes-triple-pyramid-delta").unwrap() }),
            "bayes-triple-pyramid-gate" => Some(Self { pyramid_gate: true, ..Self::preset("bayes-triple-pyramid-delta").unwrap() }),
            "bayes-triple-pyramid512-delta-corr" => Some(Self { bayes_delta: true, ..Self::preset("bayes-triple-pyramid512-corr").unwrap() }),
            "bayes-triple-pyramid512-corr" => Some(Self { pyramid_detail_correction: true, ..Self::preset("bayes-triple-pyramid512").unwrap() }),
            "bayes-triple-pyramid-corr" => Some(Self { pyramid_detail_correction: true, ..Self::preset("bayes-triple-pyramid-delta").unwrap() }),
            "bayes-triple-local" => Some(Self { window: 64, ..Self::preset("bayes-triple").unwrap() }),
            "bayes-noattn" => Some(Self { bayes_layers: BayesLayers::NoAttention, factorized_head: true, ..Self::preset("herm-wo-all").unwrap() }),
            // Real transformer with about the parameters of the complex model (21 M in the layers, 63 M in total).
            "real" => Some(Self { width: 384, heads: 6, ffn_hidden: 1024, complex_values: false, real: true, ..Self::default() }),
            // Shape of Qwen3-0.6B (`qwen_import` sets the sizes of the imported model; engine-gpu-check uses the flags).
            "qwen3" => Some(Self { vocab_size: 151936, width: 1024, layers: 28, heads: 16, kv_heads: 8, head_size: 128, ffn_hidden: 3072, complex_values: false, real: true, qk_norm: true, tied_head: true, rope_base: 1e6, ..Self::default() }),
            _ => None,
        }
    }

    /// The RM model's architecture (the checkpoints of the pretraining runs 1 to 3).
    pub fn rm() -> Self {
        Self { window: 256, complex_values: false, standard_residual: false, standard_rope: false, real: false, ..Self::default() }
    }

    pub fn head_dim(&self) -> usize {
        if self.head_size > 0 { self.head_size } else { self.width / self.heads }
    }

    /// Key/value heads (grouped-query attention of the real model; `heads` otherwise).
    pub fn kv_head_count(&self) -> usize {
        if self.kv_heads > 0 { self.kv_heads } else { self.heads }
    }

    pub fn wavelet_levels(&self) -> i32 {
        assert!(EMBEDDING_DIM_ORIGINAL % self.width == 0 && (EMBEDDING_DIM_ORIGINAL / self.width).is_power_of_two(), "width must be 512 / 2^k");
        (EMBEDDING_DIM_ORIGINAL / self.width).trailing_zeros() as i32
    }
}

/// A named segment of the parameter buffer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    pub name: String,
    pub offset: usize,
    pub shape: Vec<usize>,
}

impl Segment {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Offsets of a complex layer norm: gamma (re then im, 2w) and beta (2w).
#[derive(Clone, Copy, Debug, Default)]
pub struct NormOffsets {
    pub gamma: usize,
    pub beta: usize,
}

/// Offsets of a complex weight (re and im segments, each k x n).
#[derive(Clone, Copy, Debug)]
pub struct ComplexWeight {
    pub re: usize,
    pub im: usize,
    pub k: usize,
    pub n: usize,
}

#[derive(Clone, Debug)]
pub struct LayerOffsets {
    pub attention_norm: NormOffsets,
    /// Q, K and V of all heads: w x 3w, columns [q heads | k heads | v heads] (None: a mixer-only layer).
    pub wqkv: Option<ComplexWeight>,
    /// ComplexToLinear of the queries / keys, per head a (2 head_dim x head_dim) block [W1; W2].
    /// (0 with Hermitian scores: no such parameters.)
    pub ctl_q: usize,
    pub ctl_k: usize,
    /// Attention output projection (w x w), with `attention_output`.
    pub wo: Option<ComplexWeight>,
    /// Complex query scale per head of the QK norm: [re (heads) | im (heads)].
    pub qk_scale: Option<usize>,
    /// Hedgehog feature maps (hd x hd complex): queries of heads 0..heads, then keys (empty without `hedgehog`).
    pub hedgehog: Vec<ComplexWeight>,
    /// Wavelet mixer of the layer.
    pub mixer: Option<MixerOffsets>,
    /// Bayes recurrence of the layer.
    pub bayes: Option<BayesOffsets>,
    /// Pyramid attention: level bias per head, [a (heads) | c (heads)], bias(l) = (ln 2 + a) l + c [l > 0].
    pub pyramid_bias: Option<usize>,
    /// Pyramid content filter u (PYRAMID_GATE_LEVELS x heads x 2 head_dim), see `EngineConfig::pyramid_gate`.
    pub pyramid_gate: Option<usize>,
    /// Pyramid detail-correction strengths alpha (PYRAMID_GATE_LEVELS x heads), `EngineConfig::pyramid_detail_correction`.
    pub pyramid_corr: Option<usize>,
    pub ffn_norm: NormOffsets,
    pub w1: ComplexWeight,
    /// Planar bias (re then im).
    pub b1: usize,
    pub w2: ComplexWeight,
    pub b2: usize,
}

/// Parameters of a Bayes recurrence layer.
#[derive(Clone, Copy, Debug)]
pub struct BayesOffsets {
    /// w x 2w: [θq | θk] (only the real part of h Wθ is used; feature m of head h at column h hd + m).
    pub wtheta: ComplexWeight,
    /// w x 2w: [v | g].
    pub wvg: ComplexWeight,
    /// Decay per feature: logits of |λ| (w), then angles (w).
    pub decay: usize,
    /// RMS norm of the gated readout.
    pub norm: NormOffsets,
    /// Output projection, w x w.
    pub wo: ComplexWeight,
}

/// Place of a token in the torus output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TorusPlace {
    /// Own class of the first factor (hybrid torus).
    Frequent(u32),
    /// Coordinates (k1, k2, k3); the first factor's class is F + k1.
    Rare(u32, u32, u32),
}

/// One factor of the torus output: logits = swiglu(x A + [Ca | Cb][cond]) B + bias, cond = the earlier coordinates.
#[derive(Clone, Copy, Debug)]
pub struct TorusLevel {
    /// Conditioning vectors (conds x hidden each for the two SwiGLU halves), A (2w x 2 hidden), B (hidden x k),
    /// bias (k); k = K (F + K for the first factor of the hybrid torus).
    pub hidden: usize,
    pub k: usize,
    pub cond_a: usize,
    pub cond_b: usize,
    pub a: usize,
    pub b: usize,
    pub bias: usize,
    pub conds: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TorusOffsets {
    /// Torus positions K, frequent tokens F, and the largest factor hidden width and output count.
    pub k: usize,
    pub frequent: usize,
    pub hidden: usize,
    pub max_k: usize,
    pub levels: [TorusLevel; 3],
}

/// Group table of the factorized output.
#[derive(Clone, Copy, Debug)]
pub struct GroupOffsets {
    /// Group embeddings G (A x w, re and im) and group biases (A).
    pub re: usize,
    pub im: usize,
    pub bias: usize,
    pub count: usize,
    pub size: usize,
}

/// Parameters of a wavelet mixer.
#[derive(Clone, Copy, Debug)]
pub struct MixerOffsets {
    /// w x 2w: [v | g].
    pub wvg: ComplexWeight,
    /// Taps (scales x taps x w each).
    pub taps_re: usize,
    pub taps_im: usize,
    /// Output projection, w x w.
    pub wo: ComplexWeight,
    /// Scale gates of the selective mixer, w x scales (only the real part of h Wsel is used).
    pub wsel: Option<ComplexWeight>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub segments: Vec<Segment>,
    pub total: usize,
    pub embedding_re: usize,
    pub embedding_im: usize,
    pub input_norm: NormOffsets,
    pub layers: Vec<LayerOffsets>,
    /// Layer norm before the head (plain residuals only).
    pub final_norm: Option<NormOffsets>,
    /// ComplexToLinear before the head: (2w x w) = [W1; W2].
    pub ctl: usize,
    /// Layers and final RMS norm gamma of the real model (empty / 0 for the complex model).
    pub real_layers: Vec<real::RealLayerOffsets>,
    pub real_final_gamma: usize,
    pub head: usize,
    pub head_bias: usize,
    /// Factorized output (with `factorized_head`).
    pub groups: Option<GroupOffsets>,
    /// Torus output (with `torus_head`).
    pub torus: Option<TorusOffsets>,
}

impl Layout {
    pub fn new(c: &EngineConfig) -> Self {
        if c.real {
            return real::real_layout(c);
        }
        let mut segments = Vec::new();
        let mut total = 0;
        let mut add = |name: String, shape: Vec<usize>| -> usize {
            let offset = total;
            total += shape.iter().product::<usize>();
            segments.push(Segment { name, offset, shape });
            offset
        };
        let (w, hd, hf) = (c.width, c.head_dim(), c.ffn_hidden);
        let norm = |add: &mut dyn FnMut(String, Vec<usize>) -> usize, prefix: &str| -> NormOffsets {
            let gamma = add(format!("{prefix}.gamma.re"), vec![w]);
            add(format!("{prefix}.gamma.im"), vec![w]);
            let beta = add(format!("{prefix}.beta.re"), vec![w]);
            add(format!("{prefix}.beta.im"), vec![w]);
            NormOffsets { gamma, beta }
        };
        let complex = |add: &mut dyn FnMut(String, Vec<usize>) -> usize, name: &str, k: usize, n: usize| -> ComplexWeight {
            let re = add(format!("{name}.re"), vec![k, n]);
            let im = add(format!("{name}.im"), vec![k, n]);
            ComplexWeight { re, im, k, n }
        };
        let embedding_re = add("embedding.re".into(), vec![c.vocab_size, w]);
        let embedding_im = add("embedding.im".into(), vec![c.vocab_size, w]);
        let input_norm = norm(&mut add, "input_norm");
        let mut layers = Vec::new();
        for l in 0..c.layers {
            let attention_norm = norm(&mut add, &format!("layer{l}.attention.norm"));
            let attention = c.layer_has_attention(l);
            let wqkv = attention.then(|| complex(&mut add, &format!("layer{l}.attention.wqkv"), w, 3 * w));
            let (ctl_q, ctl_k) = if c.hermitian_scores || !attention {
                (0, 0)
            } else {
                (add(format!("layer{l}.attention.ctl_q"), vec![c.heads, 2 * hd, hd]), add(format!("layer{l}.attention.ctl_k"), vec![c.heads, 2 * hd, hd]))
            };
            assert!(!c.attention_output || c.complex_values, "attention_output needs complex_values");
            let wo = (c.attention_output && attention).then(|| complex(&mut add, &format!("layer{l}.attention.wo"), w, w));
            assert!(!c.qk_norm || c.hermitian_scores, "qk_norm needs hermitian_scores");
            assert!(!c.value_phase || c.complex_values, "value_phase needs complex_values");
            assert!(!c.selective_mixer || c.wavelet_mixer != WaveletMixer::None, "selective_mixer needs a wavelet mixer");
            let qk_scale = (c.qk_norm && attention).then(|| add(format!("layer{l}.attention.qk_scale"), vec![2, c.heads]));
            assert!(c.pyramid_blocks == 0 || (c.hermitian_scores && c.complex_values && !c.hedgehog && !c.value_phase), "pyramid attention needs hermitian_scores and complex_values, no hedgehog or value_phase");
            let pyramid_bias = (c.pyramid_blocks > 0 && attention).then(|| add(format!("layer{l}.attention.pyramid_bias"), vec![2, c.heads]));
            assert!(c.pyramid_blocks > 0 || (c.pyramid_refine == 0 && c.pyramid_detail_heads == 0 && !c.pyramid_gate && !c.pyramid_detail_correction), "pyramid_refine / pyramid_detail_heads / pyramid_gate need pyramid attention");
            assert!(c.pyramid_detail_heads < c.heads, "pyramid_detail_heads must leave at least one head with block means");
            let pyramid_gate = (c.pyramid_gate && pyramid_bias.is_some()).then(|| add(format!("layer{l}.attention.pyramid_gate"), vec![super::backend::PYRAMID_GATE_LEVELS, c.heads, 2 * hd]));
            let pyramid_corr = (c.pyramid_detail_correction && pyramid_bias.is_some()).then(|| add(format!("layer{l}.attention.pyramid_corr"), vec![super::backend::PYRAMID_GATE_LEVELS, c.heads]));
            assert!(!c.hedgehog || c.hermitian_scores, "hedgehog needs hermitian_scores");
            let hedgehog: Vec<ComplexWeight> = if c.hedgehog && attention {
                ["q", "k"].iter().flat_map(|part| (0..c.heads).map(move |h| (part, h))).map(|(part, h)| complex(&mut add, &format!("layer{l}.attention.phi_{part}{h}"), hd, hd)).collect()
            } else {
                Vec::new()
            };
            assert!(c.wavelet_mixer == WaveletMixer::None || (c.complex_values && c.standard_residual), "the wavelet mixer needs complex_values and standard_residual");
            let mixer = c.layer_has_mixer(l).then(|| {
                let wvg = complex(&mut add, &format!("layer{l}.mixer.wvg"), w, 2 * w);
                let taps_re = add(format!("layer{l}.mixer.taps.re"), vec![WAVELET_SCALES, WAVELET_TAPS, w]);
                let taps_im = add(format!("layer{l}.mixer.taps.im"), vec![WAVELET_SCALES, WAVELET_TAPS, w]);
                let wo = complex(&mut add, &format!("layer{l}.mixer.wo"), w, w);
                let wsel = c.selective_mixer.then(|| complex(&mut add, &format!("layer{l}.mixer.wsel"), w, WAVELET_SCALES));
                MixerOffsets { wvg, taps_re, taps_im, wo, wsel }
            });
            assert!(c.bayes_layers == BayesLayers::None || (c.complex_values && c.standard_residual && c.wavelet_mixer == WaveletMixer::None), "bayes_layers needs complex_values, standard_residual and no wavelet mixer");
            assert!(c.bayes_variant == BayesVariant::Sum || !c.bayes_delta, "bayes_variant excludes bayes_delta");
            let bayes = c.layer_has_bayes(l).then(|| {
                let wtheta = complex(&mut add, &format!("layer{l}.bayes.wtheta"), w, 2 * w);
                let wvg = complex(&mut add, &format!("layer{l}.bayes.wvg"), w, 2 * w);
                let decay = add(format!("layer{l}.bayes.decay"), vec![c.bayes_variant.decay_rows(), w]);
                let norm = norm(&mut add, &format!("layer{l}.bayes.norm"));
                let wo = complex(&mut add, &format!("layer{l}.bayes.wo"), w, w);
                BayesOffsets { wtheta, wvg, decay, norm, wo }
            });
            let ffn_norm = norm(&mut add, &format!("layer{l}.ffn.norm"));
            let w1 = complex(&mut add, &format!("layer{l}.ffn.w_1"), w, 2 * hf);
            let b1 = add(format!("layer{l}.ffn.b_1.re"), vec![2 * hf]);
            add(format!("layer{l}.ffn.b_1.im"), vec![2 * hf]);
            let w2 = complex(&mut add, &format!("layer{l}.ffn.w_2"), hf, w);
            let b2 = add(format!("layer{l}.ffn.b_2.re"), vec![w]);
            add(format!("layer{l}.ffn.b_2.im"), vec![w]);
            layers.push(LayerOffsets { attention_norm, wqkv, ctl_q, ctl_k, wo, qk_scale, hedgehog, mixer, bayes, pyramid_bias, pyramid_gate, pyramid_corr, ffn_norm, w1, b1, w2, b2 });
        }
        let final_norm = c.standard_residual.then(|| norm(&mut add, "final_norm"));
        let (ctl, head) = if c.tied_head || c.torus_head { (0, 0) } else { (add("ctl".into(), vec![2 * w, w]), add("head".into(), vec![w, c.vocab_size])) };
        let head_bias = add("head_bias".into(), vec![c.vocab_size]);
        assert!(!c.factorized_head || c.tied_head, "factorized_head needs tied_head");
        let groups = c.factorized_head.then(|| {
            let (count, size) = c.output_groups();
            let re = add("groups.re".into(), vec![count, w]);
            let im = add("groups.im".into(), vec![count, w]);
            let bias = add("groups.bias".into(), vec![count]);
            GroupOffsets { re, im, bias, count, size }
        });
        assert!(!(c.torus_head && c.factorized_head), "torus_head and factorized_head exclude each other");
        let torus = c.torus_head.then(|| {
            let (k, frequent) = (c.torus_k(), c.torus_frequent);
            let first_hidden = if c.torus_first_scale > 0 { c.torus_first_scale * w } else { 2 * w };
            let conds = [1, k, k * k];
            let levels = conds.iter().enumerate().map(|(i, &conds)| {
                let (hidden, outputs) = if i == 0 { (first_hidden, frequent + k) } else { (2 * w, k) };
                TorusLevel {
                    hidden,
                    k: outputs,
                    cond_a: add(format!("torus{i}.cond_a"), vec![conds, hidden]),
                    cond_b: add(format!("torus{i}.cond_b"), vec![conds, hidden]),
                    a: add(format!("torus{i}.a"), vec![2 * w, 2 * hidden]),
                    b: add(format!("torus{i}.b"), vec![hidden, outputs]),
                    bias: add(format!("torus{i}.bias"), vec![outputs]),
                    conds,
                }
            });
            let levels: Vec<TorusLevel> = levels.collect();
            let hidden = levels.iter().map(|lv| lv.hidden).max().unwrap();
            let max_k = levels.iter().map(|lv| lv.k).max().unwrap();
            TorusOffsets { k, frequent, hidden, max_k, levels: [levels[0], levels[1], levels[2]] }
        });
        Self { segments, total, embedding_re, embedding_im, input_norm, layers, final_norm, ctl, head, head_bias, real_layers: Vec::new(), real_final_gamma: 0, groups, torus }
    }

    pub fn segment(&self, name: &str) -> Option<&Segment> {
        self.segments.iter().find(|s| s.name == name)
    }

    /// Real parameters in total and in the transformer layers.
    pub fn parameter_counts(&self) -> (usize, usize) {
        (self.total, self.segments.iter().filter(|s| s.name.starts_with("layer")).map(|s| s.len()).sum())
    }
}

/// Uniform Xavier values (as `xavier_init` of the RM model).
fn xavier(fan_in: usize, fan_out: usize, values: &mut [f32], rng: &mut impl Rng) {
    let limit = (6.0 / (fan_in + fan_out) as f64).sqrt();
    values.iter_mut().for_each(|v| *v = rng.random_range(-limit..limit) as f32);
}

fn raw_token_vector(seed: u64) -> Vec<f64> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..EMBEDDING_DIM_ORIGINAL).map(|_| rng.random_range(-0.4..0.5)).collect()
}

/// Wavelet-initialized embedding table (the decomposition is linear: raw vectors times the decomposition of the
/// unit vectors), as `wavelet_embedding_table` of the candle model.
pub fn wavelet_embedding_table(vocab_size: usize, levels: i32, width: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let basis: Vec<Vec<(f64, f64)>> = (0..EMBEDDING_DIM_ORIGINAL)
        .into_par_iter()
        .map(|i| {
            let mut unit = vec![0.0; EMBEDDING_DIM_ORIGINAL];
            unit[i] = 1.0;
            let decomposed = decompose_in_wavelet_2d_levels(&unit, levels);
            assert_eq!(decomposed[0][0].len(), width, "wavelet decomposition gave {} values, expected {}", decomposed[0][0].len(), width);
            decomposed[0][0].iter().map(|c| (c.re as f64, c.im as f64)).collect()
        })
        .collect();
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..vocab_size)
        .into_par_iter()
        .map(|token| {
            let raw = raw_token_vector(seed ^ (token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut row = vec![(0.0f64, 0.0f64); width];
            for (x, b) in raw.iter().zip(&basis) {
                for (r, c) in row.iter_mut().zip(b) {
                    r.0 += x * c.0;
                    r.1 += x * c.1;
                }
            }
            (row.iter().map(|v| v.0 as f32).collect(), row.iter().map(|v| v.1 as f32).collect())
        })
        .collect();
    (rows.iter().flat_map(|r| r.0.clone()).collect(), rows.iter().flat_map(|r| r.1.clone()).collect())
}

/// Initial parameters (as the candle model: wavelet embedding, Xavier weights, biases like `initialize_bias`,
/// norms gamma = 1, beta = 0, head bias 0).
/// Parameters of `to` from a trained model of the configuration `from`: every segment of `from` is copied to the
/// segment of the same name (which must exist with the same size); the segments only `to` has (e.g. the Hedgehog
/// feature maps) keep their initial values.
pub fn transfer_parameters(from: &EngineConfig, params: &[f32], to: &EngineConfig, seed: u64) -> Result<Vec<f32>, String> {
    let (old, new) = (Layout::new(from), Layout::new(to));
    if params.len() != old.total {
        return Err(format!("{} parameters, but the configuration has {}", params.len(), old.total));
    }
    let mut out = initial_parameters(to, &new, seed);
    for seg in &old.segments {
        let target = new.segment(&seg.name).filter(|t| t.len() == seg.len()).ok_or_else(|| format!("segment {} has no counterpart of the same size", seg.name))?;
        out[target.offset..target.offset + seg.len()].copy_from_slice(&params[seg.offset..seg.offset + seg.len()]);
    }
    Ok(out)
}

pub fn initial_parameters(c: &EngineConfig, layout: &Layout, seed: u64) -> Vec<f32> {
    if c.real {
        return real::real_initial_parameters(c, layout, seed);
    }
    let mut p = vec![0.0f32; layout.total];
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let (w, hd, hf) = (c.width, c.head_dim(), c.ffn_hidden);
    let (er, ei) = wavelet_embedding_table(c.vocab_size, c.wavelet_levels(), w, seed);
    p[layout.embedding_re..layout.embedding_re + er.len()].copy_from_slice(&er);
    p[layout.embedding_im..layout.embedding_im + ei.len()].copy_from_slice(&ei);
    let set_norm = |p: &mut [f32], n: NormOffsets| p[n.gamma..n.gamma + w].fill(1.0);
    set_norm(&mut p, layout.input_norm);
    if let Some(n) = layout.final_norm {
        set_norm(&mut p, n);
    }
    for l in &layout.layers {
        set_norm(&mut p, l.attention_norm);
        set_norm(&mut p, l.ffn_norm);
        // Every head's Q, K, V is a w x head_dim Xavier matrix (fan-in w, fan-out head_dim).
        for part in l.wqkv.iter().flat_map(|q| [q.re, q.im]) {
            for v in p[part..part + w * 3 * w].iter_mut() {
                *v = rng.random_range(-((6.0 / (w + hd) as f64).sqrt())..(6.0 / (w + hd) as f64).sqrt()) as f32;
            }
        }
        if let Some(m) = l.mixer {
            for weight in [m.wvg, m.wo] {
                xavier(weight.k, weight.n, &mut p[weight.re..weight.re + weight.k * weight.n], &mut rng);
                xavier(weight.k, weight.n, &mut p[weight.im..weight.im + weight.k * weight.n], &mut rng);
            }
            if c.scaled_init {
                let factor = (1.0 / (2.0 * c.layers as f64).sqrt()) as f32;
                p[m.wo.re..m.wo.re + w * w].iter_mut().for_each(|v| *v *= factor);
                p[m.wo.im..m.wo.im + w * w].iter_mut().for_each(|v| *v *= factor);
            }
            // Morlet taps: Gaussian envelope over the taps, channel j oscillating at frequency pi j / w, the sum over
            // scales and taps normalized to about 1.
            let sigma = WAVELET_TAPS as f64 / 2.5;
            let envelope: Vec<f64> = (0..WAVELET_TAPS).map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp()).collect();
            let norm = WAVELET_SCALES as f64 * envelope.iter().sum::<f64>();
            for s in 0..WAVELET_SCALES {
                for (k, e) in envelope.iter().enumerate() {
                    for j in 0..w {
                        let omega = std::f64::consts::PI * j as f64 / w as f64;
                        let idx = (s * WAVELET_TAPS + k) * w + j;
                        p[m.taps_re + idx] = (e * (omega * k as f64).cos() / norm) as f32;
                        p[m.taps_im + idx] = (-e * (omega * k as f64).sin() / norm) as f32;
                    }
                }
            }
        }
        if !c.hermitian_scores && l.wqkv.is_some() {
            xavier(hd, hd, &mut p[l.ctl_q..l.ctl_q + c.heads * 2 * hd * hd], &mut rng);
            xavier(hd, hd, &mut p[l.ctl_k..l.ctl_k + c.heads * 2 * hd * hd], &mut rng);
        }
        for phi in &l.hedgehog {
            // W = I: u = [Re | Im](x) at the start.
            for m in 0..hd {
                p[phi.re + m * hd + m] = 1.0;
            }
        }
        if let Some(off) = l.qk_scale {
            // c_h = 1 (the selective mixer's Wsel stays 0: all gates 1).
            p[off..off + c.heads].fill(1.0);
        }
        if let Some(wo) = l.wo {
            xavier(w, w, &mut p[wo.re..wo.re + w * w], &mut rng);
            xavier(w, w, &mut p[wo.im..wo.im + w * w], &mut rng);
        }
        for (weight, bias, bias_len) in [(l.w1, l.b1, 2 * hf), (l.w2, l.b2, w)] {
            xavier(weight.k, weight.n, &mut p[weight.re..weight.re + weight.k * weight.n], &mut rng);
            xavier(weight.k, weight.n, &mut p[weight.im..weight.im + weight.k * weight.n], &mut rng);
            // initialize_bias: Xavier with fan_in = fan_out = rows of the layer.
            xavier(weight.k, weight.k, &mut p[bias..bias + 2 * bias_len], &mut rng);
        }
        if let Some(bo) = l.bayes {
            for weight in [bo.wtheta, bo.wvg, bo.wo] {
                xavier(weight.k, weight.n, &mut p[weight.re..weight.re + weight.k * weight.n], &mut rng);
                xavier(weight.k, weight.n, &mut p[weight.im..weight.im + weight.k * weight.n], &mut rng);
            }
            set_norm(&mut p, bo.norm);
            // Decay: |λ| from 0.9 to 0.999 over the features of a head (memories of ~10 to ~1000 tokens), angle
            // 10000^(-m/hd) rad per token (as the RoPE frequencies).
            for h in 0..c.heads {
                for m in 0..hd {
                    let r = 1.0 - 0.1 * 0.01f64.powf(m as f64 / (hd.max(2) - 1) as f64);
                    p[bo.decay + h * hd + m] = (r / (1.0 - r)).ln() as f32;
                    p[bo.decay + w + h * hd + m] = 10000f64.powf(-(m as f64) / hd as f64) as f32;
                }
            }
            if c.scaled_init {
                let factor = (1.0 / (2.0 * c.layers as f64).sqrt()) as f32;
                p[bo.wo.re..bo.wo.re + w * w].iter_mut().for_each(|v| *v *= factor);
                p[bo.wo.im..bo.wo.im + w * w].iter_mut().for_each(|v| *v *= factor);
            }
        }
        if c.scaled_init {
            let factor = (1.0 / (2.0 * c.layers as f64).sqrt()) as f32;
            for weight in l.wo.iter().chain([&l.w2]) {
                p[weight.re..weight.re + weight.k * weight.n].iter_mut().for_each(|v| *v *= factor);
                p[weight.im..weight.im + weight.k * weight.n].iter_mut().for_each(|v| *v *= factor);
            }
        }
    }
    if let Some(g) = layout.groups {
        // Group embedding = mean of its members' embeddings.
        for a in 0..g.count {
            let members: Vec<usize> = (a * g.size..((a + 1) * g.size).min(c.vocab_size)).collect();
            for j in 0..w {
                for (table, emb) in [(g.re, layout.embedding_re), (g.im, layout.embedding_im)] {
                    p[table + a * w + j] = members.iter().map(|v| p[emb + v * w + j]).sum::<f32>() / members.len() as f32;
                }
            }
        }
    }
    if let Some(t) = layout.torus {
        for lv in t.levels {
            xavier(2 * w, 2 * lv.hidden, &mut p[lv.a..lv.a + 2 * w * 2 * lv.hidden], &mut rng);
            xavier(lv.hidden, lv.k, &mut p[lv.b..lv.b + lv.hidden * lv.k], &mut rng);
        }
    }
    if !c.tied_head && !c.torus_head {
        xavier(w, w, &mut p[layout.ctl..layout.ctl + 2 * w * w], &mut rng);
        xavier(w, c.vocab_size, &mut p[layout.head..layout.head + w * c.vocab_size], &mut rng);
    }
    p
}

/// Activations of one layer kept for the backward pass.
struct LayerActivations<B: Backend> {
    input: B::Buf,
    h1: B::Buf,
    stats1: B::Buf,
    qkv: B::Buf,
    qh: B::Buf,
    kh: B::Buf,
    /// Rotated queries / keys before the QK norm and their 1 / RMS per head (with `qk_norm`).
    qraw: B::Buf,
    kraw: B::Buf,
    stats_q: B::Buf,
    stats_k: B::Buf,
    qr: B::Buf,
    kr: B::Buf,
    probs: B::Buf,
    /// Pyramid attention: key and value pyramids (levels >= 1, head-planar) and the log-sum-exp per row and head.
    pk: B::Buf,
    pv: B::Buf,
    lse: B::Buf,
    /// Hedgehog: φ(q), φ(k) (rows x heads·4hd) and the row sums of φ(q_i)·φ(k_j) over the window (plus eps).
    phq: B::Buf,
    phk: B::Buf,
    hsum: B::Buf,
    att: B::Buf,
    /// Attention output after Wo (with `attention_output`).
    att_o: B::Buf,
    /// Wavelet mixer: [vr | gr | vi | gi] = h Wvg, the same with z in place of v, u = z * silu(g), u Wo.
    vg: B::Buf,
    cg: B::Buf,
    /// Gate pre-activations of the selective mixer, planar rows [re | im] of `WAVELET_SCALES` (only re is used).
    sel: B::Buf,
    /// Bayes layer: [θq | θk] planar (only re used), RMS norm of the gated readout and its stats, chunk states.
    theta: B::Buf,
    bnorm: B::Buf,
    bstats: B::Buf,
    states: B::Buf,
    u: B::Buf,
    mix_o: B::Buf,
    mid: B::Buf,
    h2: B::Buf,
    stats2: B::Buf,
    hidden: B::Buf,
    gated: B::Buf,
    out: B::Buf,
}

/// Buffers for one micro-batch size (`rows` = batch * seq_len token positions).
/// Distillation diagnostics of one attention head (means over the rows of the given windows).
#[derive(Clone, Debug, Default)]
pub struct HeadDistillStats {
    pub layer: usize,
    pub head: usize,
    /// KL divergence of the Hedgehog weights from the softmax weights.
    pub kl: f64,
    /// Entropy (nats) of the softmax (teacher) and Hedgehog (student) weights.
    pub teacher_entropy: f64,
    pub student_entropy: f64,
    /// Largest weight of a row.
    pub teacher_max: f64,
    pub student_max: f64,
    /// Mean distance i - j of the attended positions.
    pub teacher_distance: f64,
    pub student_distance: f64,
}

/// Adds the statistics of the rows of the t x t blocks `p` (teacher) and `a` (student) of one layer to `stats`
/// (one entry per head; blocks ordered sample x head; sums, divided by the row count by the caller).
fn add_head_stats(p: &[f32], a: &[f32], batch: usize, heads: usize, t: usize, window: usize, stats: &mut [HeadDistillStats]) {
    let entropy = |r: &[f32]| -r.iter().filter(|v| **v > 0.0).map(|v| *v as f64 * (*v as f64).ln()).sum::<f64>();
    let max = |r: &[f32]| r.iter().fold(0.0f32, |m, v| m.max(*v)) as f64;
    for s in 0..batch {
        for (h, st) in stats.iter_mut().enumerate().take(heads) {
            for i in 0..t {
                let off = ((s * heads + h) * t + i) * t;
                let (pr, ar) = (&p[off..off + t], &a[off..off + t]);
                let first = i.saturating_sub(window);
                let distance = |r: &[f32]| (first..=i).map(|j| r[j] as f64 * (i - j) as f64).sum::<f64>();
                st.kl += (first..=i).filter(|&j| pr[j] > 0.0).map(|j| pr[j] as f64 * (pr[j] as f64 / (ar[j] + DISTILL_FLOOR) as f64).ln()).sum::<f64>();
                st.teacher_entropy += entropy(pr);
                st.student_entropy += entropy(ar);
                st.teacher_max += max(pr);
                st.student_max += max(ar);
                st.teacher_distance += distance(pr);
                st.student_distance += distance(ar);
            }
        }
    }
}

/// Output buffers of `Model::hedgehog_backward`.
struct HedgehogGrads<'a, B: Backend> {
    d_phq: &'a mut B::Buf,
    d_phk: &'a mut B::Buf,
    d_hu: &'a mut B::Buf,
    block_grad: &'a mut B::Buf,
    grads: &'a mut B::Buf,
    d_qh: &'a mut B::Buf,
    d_kh: &'a mut B::Buf,
}

struct Workspace<B: Backend> {
    rows: usize,
    batch: usize,
    embedded: B::Buf,
    stats0: B::Buf,
    layers: Vec<LayerActivations<B>>,
    final_x: B::Buf,
    /// Layer norm of `final_x` (plain residuals) and its statistics.
    final_normed: B::Buf,
    stats_final: B::Buf,
    real: B::Buf,
    d_real: B::Buf,
    logits: B::Buf,
    /// Torus output: SwiGLU input [a | b] and output of one chunk, and their gradients.
    torus_h: B::Buf,
    torus_g: B::Buf,
    torus_dg: B::Buf,
    torus_dh: B::Buf,
    // backward temporaries
    dx: B::Buf,
    dtmp: B::Buf,
    d_out: B::Buf,
    d_gated: B::Buf,
    /// Shared FFN activations of the current layer (only with Model::recompute_ffn; otherwise per layer).
    ffn_hidden: B::Buf,
    ffn_gated: B::Buf,
    d_hidden: B::Buf,
    d_att: B::Buf,
    /// Gradient of the attention output after Wo.
    d_o: B::Buf,
    d_mo: B::Buf,
    d_u: B::Buf,
    d_cg: B::Buf,
    d_vg: B::Buf,
    d_probs: B::Buf,
    /// Pyramid attention: gradients of the key and value pyramids.
    d_pk: B::Buf,
    d_pv: B::Buf,
    d_qkv: B::Buf,
    d_qr: B::Buf,
    d_kr: B::Buf,
    d_qh: B::Buf,
    d_kh: B::Buf,
    /// QK norm backward: gradient of the rotated queries / keys before the norm.
    d_hn: B::Buf,
    /// Selective mixer: gradient of the gate pre-activations and its contribution to dh.
    d_sel: B::Buf,
    d_sel_h: B::Buf,
    /// Bayes backward: dθ, d(norm output), d(input h) from Wθ, recompute scratch.
    d_theta: B::Buf,
    d_bnorm: B::Buf,
    d_bh: B::Buf,
    /// Hedgehog: u = [Re | Im](x W_h) of one of q / k, its gradient, and the gradients of φ(q), φ(k).
    hu: B::Buf,
    d_hu: B::Buf,
    d_phq: B::Buf,
    d_phk: B::Buf,
    /// Hedgehog weights of one layer during distillation (batch x heads x t x t).
    hprobs: B::Buf,
    bayes_scratch: B::Buf,
}

/// One torus factor on `rows` rows of `x` from row `x_row`: h = x A + [Ca | Cb][cond] (rows x 2 hidden),
/// g = swiglu(h), logits = g B + bias (rows x k).
#[allow(clippy::too_many_arguments)]
fn torus_level_forward<B: Backend>(b: &B, params: &B::Buf, lv: &TorusLevel, w: usize, x: &B::Buf, x_row: usize, rows: usize, cond: &B::Ids, cond_off: usize, h: &mut B::Buf, g: &mut B::Buf, logits: &mut B::Buf) {
    b.embed(params, lv.cond_a, lv.cond_b, cond, cond_off, rows, lv.hidden, h);
    b.gemm(&Gemm::new(rows, 2 * lv.hidden, 2 * w, false, false).offsets(x_row * 2 * w, lv.a, 0).accumulate(), x, params, h);
    b.swiglu(h, rows, lv.hidden, g);
    b.gemm(&Gemm::new(rows, lv.k, lv.hidden, false, false).offsets(0, lv.b, 0), g, params, logits);
    b.add_row_vector(logits, rows, lv.k, params, lv.bias);
}

/// First key of the band of query chunk k (chunks of `cs` positions): the chunk before (the first chunk: 0), so
/// the 2 cs keys from there cover every key within the window `cs` of the chunk's queries.
/// (first key, queries, keys) of chunk k of a sequence of length t; at the end both can be fewer than cs and 2 cs.
/// Weight columns past the keys are never written by the GEMMs; the band softmax sets them to 0 (they lie after i).
fn band_shape(k: usize, cs: usize, t: usize) -> (usize, usize, usize) {
    let ks = k.max(1).saturating_sub(1) * cs;
    (ks, cs.min(t - k * cs), (2 * cs).min(t - ks))
}

/// Torus coordinates of the GPT-NeoX vocabulary (u8 triples per token id, `kaggle/torus_coords.py`).
static TORUS_GPTNEOX: &[u8] = include_bytes!("../tokenizers/torus_gptneox.bin");
/// Hybrid torus places of the GPT-NeoX vocabulary for F = 2048 (u16 first-factor class, u8 k2, u8 k3 per token id,
/// `kaggle/torus_coords_context.py`).
static TORUS_GPTNEOX_F2048: &[u8] = include_bytes!("../tokenizers/torus_gptneox_f2048.bin");
pub const TORUS_F2048_FREQUENT: u32 = 2048;

/// Token positions per head chunk: the logits of a chunk (`chunk x vocab`) are the largest buffer.
pub const HEAD_CHUNK: usize = 1024;

/// Generation computes the context length rounded up to a multiple of this (fewer workspace reallocations).
const CONTEXT_BUCKET: usize = if cfg!(test) { 4 } else { 64 };

/// Block matrices [[Wr, Wi], [-Wi, Wr]] of a layer's complex weights.
struct LayerBlocks<B: Backend> {
    wqkv: Option<B::Buf>,
    w1: B::Buf,
    w2: B::Buf,
    wo: Option<B::Buf>,
    wvg: Option<B::Buf>,
    mixer_wo: Option<B::Buf>,
    wsel: Option<B::Buf>,
    /// Bayes layer: Wθ, Wvg, Wo.
    bayes: Option<[B::Buf; 3]>,
    /// Hedgehog feature maps (as `LayerOffsets::hedgehog`).
    hedgehog: Vec<B::Buf>,
}

pub struct Model<B: Backend> {
    pub config: EngineConfig,
    pub layout: Layout,
    pub backend: B,
    pub params: B::Buf,
    pub grads: B::Buf,
    /// Block matrices of the complex weights, per layer.
    blocks: Vec<LayerBlocks<B>>,
    /// Gradient of one block matrix (the largest one).
    block_grad: B::Buf,
    workspace: Option<Workspace<B>>,
    real_ws: Option<real::RealWorkspace<B>>,
    /// Distillation of the Hedgehog feature maps (needs `hedgehog`): the attention layers keep the softmax of the
    /// Hermitian scores (teacher), `forward_backward` returns the mean KL divergence of the Hedgehog weights from
    /// the softmax weights and adds only the gradients of the feature maps. Not part of the saved configuration.
    pub distill: bool,
    /// Keep no FFN hidden activations per layer: one shared buffer, recomputed in the backward pass (one more
    /// GEMM per layer, about 6 hf floats less per token and layer). For long sequences (see train.rs).
    pub recompute_ffn: bool,
    /// Weights of the cached decoding in f16 or int8 (model/decode.rs, `set_decode_precision`); None: f32 params.
    decode_weights: Option<Box<decode::QuantizedWeights>>,
    /// Knowledge distillation: a teacher (real model, e.g. imported Qwen3, same vocabulary) whose next-token
    /// distribution q the training passes also fit: loss alpha CE + (1 - alpha) KL(q || p) (tied head only).
    /// Validation (`backward` false) stays the plain cross-entropy. Not part of the saved configuration.
    pub teacher: Option<Box<Model<B>>>,
    pub teacher_alpha: f32,
}

impl<B: Backend> Model<B> {
    pub fn new(backend: B, config: EngineConfig, seed: u64) -> Self {
        let layout = Layout::new(&config);
        let params = initial_parameters(&config, &layout, seed);
        Self::from_parameters(backend, config, &params)
    }

    pub fn from_parameters(backend: B, config: EngineConfig, params: &[f32]) -> Self {
        let layout = Layout::new(&config);
        assert_eq!(params.len(), layout.total, "parameter count does not match the configuration");
        let params = backend.upload(params);
        let grads = backend.zeros(layout.total);
        let block = |c: &ComplexWeight| backend.zeros(4 * c.k * c.n);
        let blocks = layout
            .layers
            .iter()
            .map(|l| LayerBlocks {
                wqkv: l.wqkv.as_ref().map(block),
                w1: block(&l.w1),
                w2: block(&l.w2),
                wo: l.wo.as_ref().map(block),
                wvg: l.mixer.as_ref().map(|m| block(&m.wvg)),
                mixer_wo: l.mixer.as_ref().map(|m| block(&m.wo)),
                wsel: l.mixer.as_ref().and_then(|m| m.wsel.as_ref()).map(block),
                bayes: l.bayes.as_ref().map(|bo| [block(&bo.wtheta), block(&bo.wvg), block(&bo.wo)]),
                hedgehog: l.hedgehog.iter().map(block).collect(),
            })
            .collect();
        let largest = layout.layers.iter().flat_map(Self::block_weights).map(|c| 4 * c.k * c.n).max().unwrap_or(1);
        let block_grad = backend.zeros(largest);
        let mut model = Self { config, layout, backend, params, grads, blocks, block_grad, workspace: None, real_ws: None, distill: false, recompute_ffn: false, decode_weights: None, teacher: None, teacher_alpha: 0.5 };
        model.refresh_blocks();
        model
    }

    /// The complex weights of a layer that use block matrices.
    fn block_weights(l: &LayerOffsets) -> Vec<ComplexWeight> {
        let mut weights = vec![l.w1, l.w2];
        weights.extend(l.wqkv);
        weights.extend(l.wo);
        if let Some(m) = l.mixer {
            weights.extend([m.wvg, m.wo]);
            weights.extend(m.wsel);
        }
        if let Some(bo) = l.bayes {
            weights.extend([bo.wtheta, bo.wvg, bo.wo]);
        }
        weights.extend(l.hedgehog.iter().copied());
        weights
    }

    /// Rebuilds the block matrices from the parameters (after every parameter update).
    pub fn refresh_blocks(&mut self) {
        let b = &self.backend;
        for (l, blocks) in self.layout.layers.iter().zip(self.blocks.iter_mut()) {
            let build = |weight: &ComplexWeight, block: &mut B::Buf| b.build_block(&self.params, weight.re, weight.im, weight.k, weight.n, block);
            build(&l.w1, &mut blocks.w1);
            build(&l.w2, &mut blocks.w2);
            if let (Some(wt), Some(bl)) = (&l.wqkv, &mut blocks.wqkv) {
                build(wt, bl);
            }
            if let (Some(wt), Some(bl)) = (&l.wo, &mut blocks.wo) {
                build(wt, bl);
            }
            if let (Some(m), Some(bl)) = (&l.mixer, &mut blocks.wvg) {
                build(&m.wvg, bl);
            }
            if let (Some(m), Some(bl)) = (&l.mixer, &mut blocks.mixer_wo) {
                build(&m.wo, bl);
            }
            if let (Some(wt), Some(bl)) = (l.mixer.as_ref().and_then(|m| m.wsel.as_ref()), &mut blocks.wsel) {
                build(wt, bl);
            }
            if let (Some(bo), Some(bl)) = (&l.bayes, &mut blocks.bayes) {
                build(&bo.wtheta, &mut bl[0]);
                build(&bo.wvg, &mut bl[1]);
                build(&bo.wo, &mut bl[2]);
            }
            for (wt, bl) in l.hedgehog.iter().zip(blocks.hedgehog.iter_mut()) {
                build(wt, bl);
            }
        }
    }

    pub fn zero_grads(&mut self) {
        let len = self.layout.total;
        self.backend.fill(&mut self.grads, 0, len, 0.0);
    }

    fn workspace(&mut self, batch: usize) -> Workspace<B> {
        let rows = batch * self.config.seq_len;
        if let Some(ws) = self.workspace.take() {
            if ws.rows == rows && (!self.distill || self.backend.len(&ws.hprobs) > 1) && (self.backend.len(&ws.ffn_hidden) > 1) == self.recompute_ffn {
                return ws;
            }
        }
        let b = &self.backend;
        let c = &self.config;
        let (w, hf, t) = (c.width, c.ffn_hidden, c.seq_len);
        let z = |len: usize| b.zeros(len.max(1));
        let bayes = c.bayes_layers != BayesLayers::None;
        let mixer = c.wavelet_mixer != WaveletMixer::None || bayes;
        let hd = c.head_dim();
        let bayes_chunk = c.bayes_chunk();
        // Each layer only gets the buffers of its own parts (attention, wavelet mixer, Bayes recurrence): in the
        // mixed models (e.g. bayes-triple) a layer has one of them, and the activations of all layers are kept for
        // the backward pass, so this is about a quarter of the memory per token.
        let layers = (0..c.layers)
            .map(|l| {
                // The real-valued residual (attention_residual) reads att in every layer.
                let attention = c.layer_has_attention(l) || !c.complex_values;
                let bayes = c.layer_has_bayes(l);
                let mixer = c.layer_has_mixer(l) || bayes;
                LayerActivations {
                input: z(rows * 2 * w),
                h1: z(rows * 2 * w),
                stats1: z(rows * 3),
                qkv: z(if attention { rows * 6 * w } else { 1 }),
                qh: z(if attention { rows * 2 * w } else { 1 }),
                kh: z(if attention { rows * 2 * w } else { 1 }),
                qraw: z(if attention && c.qk_norm { rows * 2 * w } else { 1 }),
                kraw: z(if attention && c.qk_norm { rows * 2 * w } else { 1 }),
                stats_q: z(if attention && c.qk_norm { rows * c.heads } else { 1 }),
                stats_k: z(if attention && c.qk_norm { rows * c.heads } else { 1 }),
                qr: z(if attention { rows * w } else { 1 }),
                kr: z(if attention { rows * w } else { 1 }),
                probs: z(if c.layer_has_attention(l) && c.pyramid_blocks == 0 { batch * c.heads * t * c.attention_columns() } else { 1 }),
                pk: z(if c.layer_has_attention(l) && c.pyramid_blocks > 0 { rows * 2 * w } else { 1 }),
                pv: z(if c.layer_has_attention(l) && c.pyramid_blocks > 0 { rows * 2 * w } else { 1 }),
                lse: z(if c.layer_has_attention(l) && c.pyramid_blocks > 0 { rows * c.heads } else { 1 }),
                phq: z(if c.hedgehog && c.layer_has_attention(l) { rows * 4 * w } else { 1 }),
                phk: z(if c.hedgehog && c.layer_has_attention(l) { rows * 4 * w } else { 1 }),
                hsum: z(if c.hedgehog && c.layer_has_attention(l) { batch * c.heads * t } else { 1 }),
                att: z(if attention { rows * c.attention_width() } else { 1 }),
                att_o: z(if attention && c.attention_output { rows * 2 * w } else { 1 }),
                vg: z(if mixer { rows * 4 * w } else { 1 }),
                cg: z(if mixer { rows * 4 * w } else { 1 }),
                sel: z(if mixer && c.selective_mixer { rows * 2 * WAVELET_SCALES } else { 1 }),
                theta: z(if bayes { rows * 4 * w } else { 1 }),
                bnorm: z(if bayes { rows * 2 * w } else { 1 }),
                bstats: z(if bayes { rows * 3 } else { 1 }),
                states: z(if bayes { batch * c.heads * hd * t.div_ceil(bayes_chunk) * hd * 2 } else { 1 }),
                u: z(if mixer { rows * 2 * w } else { 1 }),
                mix_o: z(if mixer { rows * 2 * w } else { 1 }),
                mid: z(rows * 2 * w),
                h2: z(rows * 2 * w),
                stats2: z(rows * 3),
                hidden: z(if self.recompute_ffn { 1 } else { rows * 4 * hf }),
                gated: z(if self.recompute_ffn { 1 } else { rows * 2 * hf }),
                out: z(rows * 2 * w),
            }
            })
            .collect();
        let chunk = HEAD_CHUNK.min(rows);
        Workspace {
            rows,
            batch,
            embedded: z(rows * 2 * w),
            stats0: z(rows * 3),
            layers,
            final_x: z(rows * 2 * w),
            final_normed: z(if c.standard_residual { rows * 2 * w } else { 1 }),
            stats_final: z(if c.standard_residual { rows * 3 } else { 1 }),
            real: z(rows * w),
            d_real: z(rows * w),
            logits: z(chunk * self.layout.torus.map_or(c.vocab_size, |t| t.max_k)),
            torus_h: z(self.layout.torus.map_or(1, |t| chunk * 2 * t.hidden)),
            torus_g: z(self.layout.torus.map_or(1, |t| chunk * t.hidden)),
            torus_dg: z(self.layout.torus.map_or(1, |t| chunk * t.hidden)),
            torus_dh: z(self.layout.torus.map_or(1, |t| chunk * 2 * t.hidden)),
            dx: z(rows * 2 * w),
            dtmp: z(rows * 2 * w),
            d_out: z(rows * 2 * w),
            d_gated: z(rows * 2 * hf),
            ffn_hidden: z(if self.recompute_ffn { rows * 4 * hf } else { 1 }),
            ffn_gated: z(if self.recompute_ffn { rows * 2 * hf } else { 1 }),
            d_hidden: z(rows * 4 * hf),
            d_att: z(rows * c.attention_width()),
            d_o: z(if c.attention_output { rows * 2 * w } else { 1 }),
            d_mo: z(if mixer { rows * 2 * w } else { 1 }),
            d_u: z(if mixer { rows * 2 * w } else { 1 }),
            d_cg: z(if mixer { rows * 4 * w } else { 1 }),
            d_vg: z(if mixer { rows * 4 * w } else { 1 }),
            d_probs: z(if c.pyramid_blocks == 0 { batch * c.heads * t * c.attention_columns() } else { 1 }),
            d_pk: z(if c.pyramid_blocks > 0 { rows * 2 * w } else { 1 }),
            d_pv: z(if c.pyramid_blocks > 0 { rows * 2 * w } else { 1 }),
            d_qkv: z(rows * 6 * w),
            d_qr: z(rows * w),
            d_kr: z(rows * w),
            d_qh: z(rows * 2 * w),
            d_kh: z(rows * 2 * w),
            d_hn: z(if c.qk_norm { rows * 2 * w } else { 1 }),
            d_sel: z(if c.selective_mixer { rows * 2 * WAVELET_SCALES } else { 1 }),
            d_sel_h: z(if c.selective_mixer { rows * 2 * w } else { 1 }),
            d_theta: z(if bayes { rows * 4 * w } else { 1 }),
            d_bnorm: z(if bayes { rows * 2 * w } else { 1 }),
            d_bh: z(if bayes { rows * 2 * w } else { 1 }),
            hu: z(if c.hedgehog { rows * 2 * w } else { 1 }),
            d_hu: z(if c.hedgehog { rows * 2 * w } else { 1 }),
            d_phq: z(if c.hedgehog { rows * 4 * w } else { 1 }),
            d_phk: z(if c.hedgehog { rows * 4 * w } else { 1 }),
            hprobs: z(if c.hedgehog && self.distill { batch * c.heads * t * t } else { 1 }),
            bayes_scratch: z(if bayes { bayes_scratch_len(batch, c.heads, hd, t, bayes_chunk) } else { 1 }),
        }
    }

    /// Mean next-token loss of `windows` (batch x (seq_len + 1) token ids). With `backward`, adds
    /// `grad_scale * d(mean loss)` to `grads` (several micro-batches can be accumulated).
    pub fn forward_backward(&mut self, windows: &[u32], backward: bool, grad_scale: f32) -> f64 {
        let t = self.config.seq_len;
        assert_eq!(windows.len() % (t + 1), 0, "windows must be batch x (seq_len + 1) ids");
        let batch = windows.len() / (t + 1);
        let mut inputs = Vec::with_capacity(batch * t);
        let mut targets = Vec::with_capacity(batch * t);
        for wdw in windows.chunks(t + 1) {
            inputs.extend_from_slice(&wdw[..t]);
            targets.extend_from_slice(&wdw[1..]);
        }
        self.forward_backward_targets(&inputs, &targets, backward, grad_scale)
    }

    /// Mean loss over the counted positions: `inputs` and `targets` are batch x seq_len ids, a target of
    /// `IGNORE_TARGET` does not count (fine-tuning: only the answer). With `backward`, adds
    /// `grad_scale * d(mean loss)` to `grads`. Without any counted position the loss is 0 and nothing is added.
    pub fn forward_backward_targets(&mut self, inputs: &[u32], targets: &[u32], backward: bool, grad_scale: f32) -> f64 {
        let t = self.config.seq_len;
        assert!(inputs.len() == targets.len() && inputs.len() % t == 0, "inputs and targets must be batch x seq_len ids");
        let counted = targets.iter().filter(|&&id| id != IGNORE_TARGET).count();
        if counted == 0 {
            return 0.0;
        }
        let batch = inputs.len() / t;
        if self.config.real {
            return self.real_forward_backward(inputs, targets, backward, grad_scale, counted);
        }
        let factor_ids = self.config.factorized_head.then(|| {
            // Target v = (group v / B, member v % B).
            let (_, size) = self.config.output_groups();
            let split = |f: &dyn Fn(u32) -> u32| targets.iter().map(|&v| if v == IGNORE_TARGET { IGNORE_TARGET } else { f(v) }).collect::<Vec<u32>>();
            (self.backend.upload_ids(&split(&|v| v / size as u32)), self.backend.upload_ids(&split(&|v| v % size as u32)))
        });
        let torus_ids = self.config.torus_head.then(|| {
            // Per factor: conditioning ids (0 | k1 | k1 K + k2) and target ids (F + k1 | k2 | k3); a frequent token
            // only has the target of the first factor (its own class).
            let (k, f) = (self.config.torus_k() as u32, self.config.torus_frequent as u32);
            let mut ids: [Vec<u32>; 6] = Default::default();
            for &v in targets {
                let (c, t) = if v == IGNORE_TARGET {
                    ([0, 0, 0], [IGNORE_TARGET; 3])
                } else {
                    match self.config.torus_place(v) {
                        TorusPlace::Frequent(i) => ([0, 0, 0], [i, IGNORE_TARGET, IGNORE_TARGET]),
                        TorusPlace::Rare(k1, k2, k3) => ([0, k1, k1 * k + k2], [f + k1, k2, k3]),
                    }
                };
                for i in 0..3 {
                    ids[i].push(c[i]);
                    ids[3 + i].push(t[i]);
                }
            }
            ids.map(|v| self.backend.upload_ids(&v))
        });
        if backward {
            if let Some(teacher) = self.teacher.as_mut() {
                assert!(self.config.tied_head && !self.config.torus_head && !self.config.factorized_head, "distillation from a teacher needs the tied full-softmax head");
                assert_eq!(teacher.config.vocab_size, self.config.vocab_size, "teacher and student need the same vocabulary");
                teacher.config.seq_len = t;
                teacher.config.window = teacher.config.window.max(t);
                teacher.teacher_forward(inputs);
            }
        }
        let inputs = self.backend.upload_ids(inputs);
        let targets = self.backend.upload_ids(targets);
        let mut ws = self.workspace(batch);
        if self.distill {
            let loss = self.distill_pass(&mut ws, &inputs, backward, grad_scale, None);
            self.workspace = Some(ws);
            return loss;
        }
        self.forward(&mut ws, &inputs);
        let loss = match (&factor_ids, &torus_ids) {
            (Some((groups, members)), _) => self.factorized_head(&mut ws, groups, members, backward, grad_scale, counted),
            (_, Some(ids)) => self.torus_head(&mut ws, ids, backward, grad_scale, counted),
            _ => self.head(&mut ws, &targets, backward, grad_scale, counted),
        };
        if backward {
            self.backward(&mut ws, &inputs);
        }
        self.workspace = Some(ws);
        loss
    }

    /// Distillation diagnostics per attention layer and head on `windows` (batch x (seq_len + 1) ids; needs
    /// `distill`): KL divergence and the shape (entropy, largest weight, mean distance) of teacher and student weights.
    pub fn distill_report(&mut self, windows: &[u32]) -> Vec<HeadDistillStats> {
        assert!(self.distill, "distill_report needs the distillation mode");
        let t = self.config.seq_len;
        let inputs: Vec<u32> = windows.chunks(t + 1).flat_map(|w| w[..t].iter().copied()).collect();
        let ids = self.backend.upload_ids(&inputs);
        let mut ws = self.workspace(inputs.len() / t);
        let mut stats = Vec::new();
        self.distill_pass(&mut ws, &ids, false, 1.0, Some(&mut stats));
        self.workspace = Some(ws);
        stats
    }

    /// Final hidden states (the head input: after the final layer norm if the model has one) of `inputs`
    /// (batch x seq_len ids), `rows x 2w` planar; the activations stay for `backward_hidden`.
    pub fn forward_hidden(&mut self, inputs: &[u32]) -> Vec<f32> {
        let t = self.config.seq_len;
        assert!(!inputs.is_empty() && inputs.len() % t == 0, "inputs must be batch x seq_len ids");
        if self.config.real {
            return self.real_forward_hidden(inputs);
        }
        let ids = self.backend.upload_ids(inputs);
        let mut ws = self.workspace(inputs.len() / t);
        self.forward(&mut ws, &ids);
        let x = if self.layout.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let mut hidden = self.backend.download(x);
        hidden.truncate(ws.rows * 2 * self.config.width);
        self.workspace = Some(ws);
        hidden
    }

    /// Adds to `grads` the parameter gradient for the gradient `d_hidden` of the hidden states of the last
    /// `forward_hidden` call (same `inputs`).
    pub fn backward_hidden(&mut self, inputs: &[u32], d_hidden: &[f32]) {
        if self.config.real {
            return self.real_backward_hidden(inputs, d_hidden);
        }
        let mut ws = self.workspace.take().expect("backward_hidden needs a forward_hidden first");
        assert_eq!(d_hidden.len(), ws.rows * 2 * self.config.width, "d_hidden must have the shape of the hidden states");
        let ids = self.backend.upload_ids(inputs);
        ws.dx = self.backend.upload(d_hidden);
        self.backward(&mut ws, &ids);
        self.workspace = Some(ws);
    }

    /// Logits of the token after `context` (inference, no gradients). Uses the last `seq_len` ids; a shorter context
    /// is padded at the end, which does not change the logits at its last position because attention is causal.
    /// Only the context length rounded up to `CONTEXT_BUCKET` is computed (positions start at 0 either way).
    pub fn next_token_logits(&mut self, context: &[u32]) -> Vec<f32> {
        let full = self.config.seq_len;
        let context = &context[context.len().saturating_sub(full)..];
        let last = *context.last().expect("context must not be empty");
        let t = context.len().div_ceil(CONTEXT_BUCKET).saturating_mul(CONTEXT_BUCKET).min(full);
        let mut ids = context.to_vec();
        ids.resize(t, last);
        if self.config.real {
            return self.real_next_token_logits(&ids, t, context.len() - 1);
        }
        let inputs = self.backend.upload_ids(&ids);
        self.config.seq_len = t;
        let mut ws = self.workspace(1);
        self.forward(&mut ws, &inputs);
        self.config.seq_len = full;
        let position = context.len() - 1;
        let x = if self.layout.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let logits = self.row_logits(x, position, &mut ws.logits, &mut ws.real);
        self.workspace = Some(ws);
        logits
    }

    /// Logits (or log-probabilities with a factorized or torus head) of the final hidden row `position` of `x`;
    /// `logits` holds at least `vocab_size` floats, `real` at least `width`.
    fn row_logits(&self, x: &B::Buf, position: usize, logits_buf: &mut B::Buf, real: &mut B::Buf) -> Vec<f32> {
        let (b, l, w, v) = (&self.backend, &self.layout, self.config.width, self.config.vocab_size);
        if self.config.torus_head {
            return self.torus_log_probs(x, position);
        }
        if self.config.tied_head {
            // Re<x, e_v> = x_re . Er_v + x_im . Ei_v
            b.gemm(&Gemm::new(1, v, w, false, true).ld(2 * w, w, v).offsets(position * 2 * w, l.embedding_re, 0), x, &self.params, logits_buf);
            b.gemm(&Gemm::new(1, v, w, false, true).ld(2 * w, w, v).offsets(position * 2 * w + w, l.embedding_im, 0).accumulate(), x, &self.params, logits_buf);
        } else {
            b.gemm(&Gemm::new(1, w, 2 * w, false, false).offsets(position * 2 * w, l.ctl, 0), x, &self.params, real);
            b.gemm(&Gemm::new(1, v, w, false, false).offsets(0, l.head, 0), real, &self.params, logits_buf);
        }
        b.add_row_vector(logits_buf, 1, v, &self.params, l.head_bias);
        let mut logits = b.download(logits_buf);
        logits.truncate(v);
        if let Some(g) = l.groups {
            // log P(v) = log P(a) + log P(b | a): group log-softmax plus the log-softmax within each group.
            b.gemm(&Gemm::new(1, g.count, w, false, true).ld(2 * w, w, g.count).offsets(position * 2 * w, g.re, 0), x, &self.params, logits_buf);
            b.gemm(&Gemm::new(1, g.count, w, false, true).ld(2 * w, w, g.count).offsets(position * 2 * w + w, g.im, 0).accumulate(), x, &self.params, logits_buf);
            b.add_row_vector(logits_buf, 1, g.count, &self.params, g.bias);
            let mut group_logits = b.download(logits_buf);
            group_logits.truncate(g.count);
            let log_softmax = |values: &mut [f32]| {
                let max = values.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x)) as f64;
                let log_sum = values.iter().map(|x| (*x as f64 - max).exp()).sum::<f64>().ln() + max;
                values.iter_mut().for_each(|x| *x = (*x as f64 - log_sum) as f32);
            };
            log_softmax(&mut group_logits);
            for (a, members) in logits.chunks_mut(g.size).enumerate() {
                log_softmax(members);
                members.iter_mut().for_each(|x| *x += group_logits[a]);
            }
        }
        logits
    }

    fn forward(&self, ws: &mut Workspace<B>, inputs: &B::Ids) {
        let (b, c, l) = (&self.backend, &self.config, &self.layout);
        let (rows, w) = (ws.rows, c.width);
        b.embed(&self.params, l.embedding_re, l.embedding_im, inputs, 0, rows, w, &mut ws.embedded);
        let first = &mut ws.layers[0].input;
        b.layer_norm(&ws.embedded, rows, w, NORM_EPSILON, !c.rms_norm, &self.params, l.input_norm.gamma, l.input_norm.beta, first, &mut ws.stats0);
        let beta = c.residual_beta();
        for i in 0..c.layers {
            self.layer_forward(ws, i);
            self.layer_output(ws, i, beta);
        }
        if let Some(n) = l.final_norm {
            b.layer_norm(&ws.final_x, rows, w, NORM_EPSILON, !c.rms_norm, &self.params, n.gamma, n.beta, &mut ws.final_normed, &mut ws.stats_final);
        }
    }

    /// Layer output y = mid + beta leaky(o) (or mid + o): the input of the next layer (or of the head).
    fn layer_output(&self, ws: &mut Workspace<B>, i: usize, beta: f32) {
        let (b, c) = (&self.backend, &self.config);
        let (rows, w) = (ws.rows, c.width);
        let (head, tail) = ws.layers.split_at_mut(i + 1);
        let next = if i + 1 < c.layers { &mut tail[0].input } else { &mut ws.final_x };
        if c.standard_residual {
            b.copy(&head[i].mid, 0, next, 0, rows * 2 * w);
            b.axpy(1.0, &head[i].out, next, rows * 2 * w);
        } else {
            b.leaky_residual(&head[i].out, &head[i].mid, rows, w, beta, LEAKY_SLOPE, next);
        }
    }

    /// Distillation pass (`distill`): the teacher forward pass up to the last attention layer; in every attention
    /// layer the Hedgehog weights of the same queries and keys, their KL divergence from the softmax weights and,
    /// with `backward`, `grad_scale * d(mean KL)` added to the gradients of the feature maps (nothing else).
    /// Returns the mean KL divergence per attention row (over layers, heads and positions).
    fn distill_pass(&mut self, ws: &mut Workspace<B>, inputs: &B::Ids, backward: bool, grad_scale: f32, mut report: Option<&mut Vec<HeadDistillStats>>) -> f64 {
        let c = self.config.clone();
        assert!(c.hedgehog, "distillation needs a model with hedgehog feature maps");
        let (rows, batch, w, t, heads) = (ws.rows, ws.batch, c.width, c.seq_len, c.heads);
        let attention: Vec<usize> = (0..c.layers).filter(|&l| c.layer_has_attention(l)).collect();
        let count = (attention.len() * batch * heads * t) as f64;
        let scale = (grad_scale as f64 / count) as f32;
        let l = &self.layout;
        self.backend.embed(&self.params, l.embedding_re, l.embedding_im, inputs, 0, rows, w, &mut ws.embedded);
        self.backend.layer_norm(&ws.embedded, rows, w, NORM_EPSILON, !c.rms_norm, &self.params, l.input_norm.gamma, l.input_norm.beta, &mut ws.layers[0].input, &mut ws.stats0);
        let mut loss = 0.0;
        let last = attention.last().copied().unwrap_or(0);
        for i in 0..=last {
            self.layer_forward(ws, i);
            if c.layer_has_attention(i) {
                let b = &self.backend;
                let blk = &self.blocks[i];
                let a = &mut ws.layers[i];
                Self::hedgehog_scores(b, &c, blk, rows, batch, &a.qh, &a.kh, &mut ws.hu, &mut a.phq, &mut a.phk, &mut ws.hprobs);
                b.normalize_window(&mut ws.hprobs, batch * heads, t, c.window, HEDGEHOG_EPS, &mut a.hsum);
                loss += b.attention_distill(&a.probs, &ws.hprobs, batch * heads, t, c.window, scale, &mut ws.d_probs);
                if let Some(stats) = report.as_deref_mut() {
                    let mut layer: Vec<HeadDistillStats> = (0..heads).map(|head| HeadDistillStats { layer: i, head, ..Default::default() }).collect();
                    add_head_stats(&b.download(&a.probs), &b.download(&ws.hprobs), batch, heads, t, c.window, &mut layer);
                    let rows = (batch * t) as f64;
                    for st in &mut layer {
                        for v in [&mut st.kl, &mut st.teacher_entropy, &mut st.student_entropy, &mut st.teacher_max, &mut st.student_max, &mut st.teacher_distance, &mut st.student_distance] {
                            *v /= rows;
                        }
                    }
                    stats.extend(layer);
                }
                if backward {
                    b.normalize_window_backward(&ws.hprobs, &a.hsum, &mut ws.d_probs, batch * heads, t, c.window);
                    let bufs = HedgehogGrads { d_phq: &mut ws.d_phq, d_phk: &mut ws.d_phk, d_hu: &mut ws.d_hu, block_grad: &mut self.block_grad, grads: &mut self.grads, d_qh: &mut ws.d_qh, d_kh: &mut ws.d_kh };
                    Self::hedgehog_backward(b, &c, &self.layout.layers[i], blk, rows, batch, &a.qh, &a.kh, &a.phq, &a.phk, &ws.d_probs, bufs);
                }
            }
            if i < last {
                self.layer_output(ws, i, c.residual_beta());
            }
        }
        loss / count
    }

    /// Hedgehog scores φ(q_i)·φ(k_j) of all heads (unnormalized, batch x heads x t x t in `scores`): per head
    /// u = [Re | Im](x W_h), φ = [softmax(u) | softmax(-u)] (in `phq`, `phk`).
    #[allow(clippy::too_many_arguments)]
    fn hedgehog_scores(b: &B, c: &EngineConfig, blk: &LayerBlocks<B>, rows: usize, batch: usize, qh: &B::Buf, kh: &B::Buf, hu: &mut B::Buf, phq: &mut B::Buf, phk: &mut B::Buf, scores: &mut B::Buf) {
        let (w, t, heads, hd) = (c.width, c.seq_len, c.heads, c.head_dim());
        for (src, phi, base) in [(qh, &mut *phq, 0), (kh, &mut *phk, heads)] {
            for h in 0..heads {
                let g = Gemm::new(rows, 2 * hd, 2 * hd, false, false).ld(2 * w, 2 * hd, 2 * w).offsets(h * 2 * hd, 0, h * 2 * hd);
                b.gemm(&g, src, &blk.hedgehog[base + h], hu);
            }
            b.hedgehog_features(hu, rows, heads, hd, phi);
        }
        for s in 0..batch {
            let g = Gemm::new(t, t, 4 * hd, false, true).ld(4 * w, 4 * w, t).offsets(s * t * 4 * w, s * t * 4 * w, s * heads * t * t).batched(heads, 4 * hd, 4 * hd, t * t);
            b.gemm(&g, phq, phk, scores);
        }
    }

    /// Backward pass of `hedgehog_scores` from d(scores): dφ(q) = dS φ(k), dφ(k) = dS^T φ(q), then through the
    /// feature maps to d[qr | qi], d[kr | ki] (written) and the gradients of W_h (added).
    #[allow(clippy::too_many_arguments)]
    fn hedgehog_backward(b: &B, c: &EngineConfig, lo: &LayerOffsets, blk: &LayerBlocks<B>, rows: usize, batch: usize, qh: &B::Buf, kh: &B::Buf, phq: &B::Buf, phk: &B::Buf, d_scores: &B::Buf, g: HedgehogGrads<B>) {
        let (w, t, heads, hd) = (c.width, c.seq_len, c.heads, c.head_dim());
        for s in 0..batch {
            let gm = Gemm::new(t, 4 * hd, t, false, false).ld(t, 4 * w, 4 * w).offsets(s * heads * t * t, s * t * 4 * w, s * t * 4 * w).batched(heads, t * t, 4 * hd, 4 * hd);
            b.gemm(&gm, d_scores, phk, g.d_phq);
            let gm = Gemm::new(t, 4 * hd, t, true, false).ld(t, 4 * w, 4 * w).offsets(s * heads * t * t, s * t * 4 * w, s * t * 4 * w).batched(heads, t * t, 4 * hd, 4 * hd);
            b.gemm(&gm, d_scores, phq, g.d_phk);
        }
        for (x, phi, d_phi, d_x, base) in [(qh, phq, &*g.d_phq, g.d_qh, 0), (kh, phk, &*g.d_phk, g.d_kh, heads)] {
            b.hedgehog_features_backward(phi, d_phi, rows, heads, hd, g.d_hu);
            for h in 0..heads {
                let weight = lo.hedgehog[base + h];
                let gm = Gemm::new(2 * hd, 2 * hd, rows, true, false).ld(2 * w, 2 * w, 2 * hd).offsets(h * 2 * hd, h * 2 * hd, 0);
                b.gemm(&gm, x, g.d_hu, g.block_grad);
                b.fold_block_grad(g.block_grad, hd, hd, g.grads, weight.re, weight.im);
                let gm = Gemm::new(rows, 2 * hd, 2 * hd, false, true).ld(2 * w, 2 * hd, 2 * w).offsets(h * 2 * hd, 0, h * 2 * hd);
                b.gemm(&gm, g.d_hu, &blk.hedgehog[base + h], d_x);
            }
        }
    }

    /// One layer up to the feed-forward pre-activation o = g W2 + b2 (in `out`); `forward` adds the residual.
    fn layer_forward(&self, ws: &mut Workspace<B>, i: usize) {
        let (b, c) = (&self.backend, &self.config);
        let lo = &self.layout.layers[i];
        let blk = &self.blocks[i];
        let (w1, w2) = (&blk.w1, &blk.w2);
        let (rows, batch, w, t, heads, hd, hf) = (ws.rows, ws.batch, c.width, c.seq_len, c.heads, c.head_dim(), c.ffn_hidden);
        let beta = c.residual_beta();
        let a = &mut ws.layers[i];

        // Attention.
        b.layer_norm(&a.input, rows, w, NORM_EPSILON, !c.rms_norm, &self.params, lo.attention_norm.gamma, lo.attention_norm.beta, &mut a.h1, &mut a.stats1);
        if let Some(wqkv) = &blk.wqkv {
            b.gemm(&Gemm::new(rows, 6 * w, 2 * w, false, false), &a.h1, wqkv, &mut a.qkv);
            if c.qk_norm {
                // Rotate, then divide every head by its RMS (rotations keep the RMS); the queries get the scale c_h.
                b.rope_to_heads(&a.qkv, 6 * w, 0, 3 * w, rows, t, heads, hd, c.rope(), &mut a.qraw);
                b.rope_to_heads(&a.qkv, 6 * w, w, 4 * w, rows, t, heads, hd, c.rope(), &mut a.kraw);
                b.head_norm(&a.qraw, rows, heads, hd, NORM_EPSILON, &self.params, lo.qk_scale, &mut a.qh, &mut a.stats_q);
                b.head_norm(&a.kraw, rows, heads, hd, NORM_EPSILON, &self.params, None, &mut a.kh, &mut a.stats_k);
            } else {
                b.rope_to_heads(&a.qkv, 6 * w, 0, 3 * w, rows, t, heads, hd, c.rope(), &mut a.qh);
                b.rope_to_heads(&a.qkv, 6 * w, w, 4 * w, rows, t, heads, hd, c.rope(), &mut a.kh);
            }
            if c.value_phase {
                // V_s *= exp(i s f_j) (in place: the attention and its backward pass use the rotated values).
                b.phase_rotate(&mut a.qkv, 6 * w, 2 * w, 5 * w, rows, t, heads, hd, VALUE_PHASE_BASE, 1.0);
            }
            // In distillation the attention keeps the softmax (teacher); the Hedgehog weights are computed beside it.
            let hedgehog = c.hedgehog && !self.distill;
            if let Some(bias) = lo.pyramid_bias {
                // Pyramid attention: Haar pyramid of keys and values, one softmax over the candidates of every row.
                let scale = 1.0 / ((2.0 * hd as f64).sqrt() + 1e-12) as f32;
                b.pyramid_build(&a.kh, &a.qkv, rows, t, heads, hd, &self.params, lo.pyramid_gate, &mut a.pk, &mut a.pv);
                b.pyramid_attention(&a.qh, &a.kh, &a.qkv, &a.pk, &a.pv, rows, t, heads, hd, c.window, c.pyramid_blocks, &self.params, bias, scale, super::backend::PyramidExt { correction: lo.pyramid_corr, ..c.pyramid_ext() }, &mut a.att, &mut a.lse);
            } else if hedgehog {
                Self::hedgehog_scores(b, c, blk, rows, batch, &a.qh, &a.kh, &mut ws.hu, &mut a.phq, &mut a.phk, &mut a.probs);
            } else if c.hermitian_scores {
                // Re(q conj(k)) = [qr | qi] . [kr | ki]: the head-planar rows (2hd per head) directly.
                let scale = 1.0 / ((2.0 * hd as f64).sqrt() + 1e-12) as f32;
                if let Some(cs) = c.band_chunk() {
                    // Band: the queries of chunk k against the keys from band_shape(k) (at most 2 cs columns).
                    let n = 2 * cs;
                    for s in 0..batch {
                        for k in 0..t.div_ceil(cs) {
                            let (ks, q, nk) = band_shape(k, cs, t);
                            let g = Gemm::new(q, nk, 2 * hd, false, true).ld(2 * w, 2 * w, n).offsets((s * t + k * cs) * 2 * w, (s * t + ks) * 2 * w, (s * heads * t + k * cs) * n).batched(heads, 2 * hd, 2 * hd, t * n).alpha(scale);
                            b.gemm(&g, &a.qh, &a.kh, &mut a.probs);
                        }
                    }
                } else {
                    for s in 0..batch {
                        let g = Gemm::new(t, t, 2 * hd, false, true).ld(2 * w, 2 * w, t).offsets(s * t * 2 * w, s * t * 2 * w, s * heads * t * t).batched(heads, 2 * hd, 2 * hd, t * t).alpha(scale);
                        b.gemm(&g, &a.qh, &a.kh, &mut a.probs);
                    }
                }
            } else {
                // ComplexToLinear per head: [Qr_h | Qi_h] (rows x 2hd) times [W1; W2] (2hd x hd).
                let ctl = |ctl_off: usize| Gemm::new(rows, hd, 2 * hd, false, false).ld(2 * w, hd, w).offsets(0, ctl_off, 0).batched(heads, 2 * hd, 2 * hd * hd, hd);
                b.gemm(&ctl(lo.ctl_q), &a.qh, &self.params, &mut a.qr);
                b.gemm(&ctl(lo.ctl_k), &a.kh, &self.params, &mut a.kr);
                let scale = 1.0 / ((hd as f64).sqrt() + 1e-12) as f32;
                for s in 0..batch {
                    // Scores of all heads of sample s: q_h k_h^T (t x t).
                    let g = Gemm::new(t, t, hd, false, true).ld(w, w, t).offsets(s * t * w, s * t * w, s * heads * t * t).batched(heads, hd, hd, t * t).alpha(scale);
                    b.gemm(&g, &a.qr, &a.kr, &mut a.probs);
                }
            }
            if lo.pyramid_bias.is_some() {
                // Output already in att.
            } else if hedgehog {
                b.normalize_window(&mut a.probs, batch * heads, t, c.window, HEDGEHOG_EPS, &mut a.hsum);
            } else if let Some(cs) = c.band_chunk() {
                b.softmax_band(&mut a.probs, batch * heads * t, 2 * cs, t, cs, c.window);
            } else {
                b.softmax_window(&mut a.probs, batch * heads, t, c.window);
            }
            let aw = c.attention_width();
            if let (Some(cs), None) = (c.band_chunk(), lo.pyramid_bias) {
                let n = 2 * cs;
                for s in 0..batch {
                    for k in 0..t.div_ceil(cs) {
                        let (ks, q, nk) = band_shape(k, cs, t);
                        for part in 0..aw / w {
                            let g = Gemm::new(q, hd, nk, false, false).ld(n, 6 * w, aw).offsets((s * heads * t + k * cs) * n, (s * t + ks) * 6 * w + 2 * w + part * 3 * w, (s * t + k * cs) * aw + part * w).batched(heads, t * n, hd, hd);
                            b.gemm(&g, &a.probs, &a.qkv, &mut a.att);
                        }
                    }
                }
            }
            for s in 0..if lo.pyramid_bias.is_some() || c.band_chunk().is_some() { 0 } else { batch } {
                // Weighted values: Re(V) at columns 2w + h hd of qkv (and Im(V) at 5w + h hd with complex values).
                for part in 0..aw / w {
                    let g = Gemm::new(t, hd, t, false, false).ld(t, 6 * w, aw).offsets(s * heads * t * t, s * t * 6 * w + 2 * w + part * 3 * w, s * t * aw + part * w).batched(heads, t * t, hd, hd);
                    b.gemm(&g, &a.probs, &a.qkv, &mut a.att);
                }
            }
            if c.value_phase {
                // out_t *= exp(-i t f_j): every value now carries the phase of its distance t - s.
                b.phase_rotate(&mut a.att, 2 * w, 0, w, rows, t, heads, hd, VALUE_PHASE_BASE, -1.0);
            }
            if let Some(wo) = &blk.wo {
                b.gemm(&Gemm::new(rows, 2 * w, 2 * w, false, false), &a.att, wo, &mut a.att_o);
            }
        }
        // mid = input + beta (attention output, Wo applied if present) + beta (mixer output).
        if c.complex_values {
            b.copy(&a.input, 0, &mut a.mid, 0, rows * 2 * w);
            if blk.wqkv.is_some() {
                b.axpy(beta, if blk.wo.is_some() { &a.att_o } else { &a.att }, &mut a.mid, rows * 2 * w);
            }
        } else {
            b.attention_residual(&a.input, &a.att, rows, w, beta, &mut a.mid);
        }
        if let (Some(m), Some(wvg), Some(mixer_wo)) = (&lo.mixer, &blk.wvg, &blk.mixer_wo) {
            // [v | g] = h Wvg as planar rows [vr | gr | vi | gi]; z = wavelet conv of v in place of v; u = z * silu(g).
            b.gemm(&Gemm::new(rows, 4 * w, 2 * w, false, false), &a.h1, wvg, &mut a.vg);
            b.copy(&a.vg, 0, &mut a.cg, 0, rows * 4 * w);
            if let Some(wsel) = &blk.wsel {
                // Gate pre-activations Re(h Wsel) per scale (planar rows; the imaginary part is not used).
                b.gemm(&Gemm::new(rows, 2 * WAVELET_SCALES, 2 * w, false, false), &a.h1, wsel, &mut a.sel);
            }
            let gates = blk.wsel.is_some().then_some((&a.sel, 2 * WAVELET_SCALES));
            b.wavelet_conv(&a.vg, 4 * w, 0, 2 * w, rows, t, w, &self.params, m.taps_re, m.taps_im, WAVELET_SCALES, WAVELET_TAPS, gates, &mut a.cg);
            b.gated(&a.cg, rows, w, &mut a.u);
            b.gemm(&Gemm::new(rows, 2 * w, 2 * w, false, false), &a.u, mixer_wo, &mut a.mix_o);
            b.axpy(beta, &a.mix_o, &mut a.mid, rows * 2 * w);
        }
        if let (Some(bo), Some([wtheta, wvg, bwo])) = (&lo.bayes, &blk.bayes) {
            // [θq | θk] = Re(h Wθ), [v | g] = h Wvg; N = Bayes recurrence of v in place of v; u = N * silu(g);
            // y = RMSNorm(u); out = y Wo.
            b.gemm(&Gemm::new(rows, 4 * w, 2 * w, false, false), &a.h1, wtheta, &mut a.theta);
            b.gemm(&Gemm::new(rows, 4 * w, 2 * w, false, false), &a.h1, wvg, &mut a.vg);
            b.copy(&a.vg, 0, &mut a.cg, 0, rows * 4 * w);
            if c.bayes_variant != BayesVariant::Sum {
                b.bayes_gen_scan(c.bayes_variant.mode(), &a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &mut a.cg, &mut a.states, &mut ws.bayes_scratch);
            } else if c.bayes_delta {
                b.bayes_delta_scan(&a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &mut a.cg, &mut a.states, &mut ws.bayes_scratch);
            } else {
                b.bayes_scan(&a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &mut a.cg, &mut a.states, &mut ws.bayes_scratch);
            }
            b.gated(&a.cg, rows, w, &mut a.u);
            b.layer_norm(&a.u, rows, w, NORM_EPSILON, false, &self.params, bo.norm.gamma, bo.norm.beta, &mut a.bnorm, &mut a.bstats);
            b.gemm(&Gemm::new(rows, 2 * w, 2 * w, false, false), &a.bnorm, bwo, &mut a.mix_o);
            b.axpy(beta, &a.mix_o, &mut a.mid, rows * 2 * w);
        }

        // Feed-forward.
        b.layer_norm(&a.mid, rows, w, NORM_EPSILON, !c.rms_norm, &self.params, lo.ffn_norm.gamma, lo.ffn_norm.beta, &mut a.h2, &mut a.stats2);
        let (hidden, gated) = if self.recompute_ffn { (&mut ws.ffn_hidden, &mut ws.ffn_gated) } else { (&mut a.hidden, &mut a.gated) };
        b.gemm(&Gemm::new(rows, 4 * hf, 2 * w, false, false), &a.h2, w1, hidden);
        b.add_row_vector(hidden, rows, 4 * hf, &self.params, lo.b1);
        b.gated(hidden, rows, hf, gated);
        b.gemm(&Gemm::new(rows, 2 * w, 2 * hf, false, false), gated, w2, &mut a.out);
        b.add_row_vector(&mut a.out, rows, 2 * w, &self.params, lo.b2);
    }

    /// Output head and loss in chunks of positions; with `backward`, the head gradients and d(final x).
    fn head(&mut self, ws: &mut Workspace<B>, targets: &B::Ids, backward: bool, grad_scale: f32, counted: usize) -> f64 {
        let (c, l) = (&self.config, &self.layout);
        let (rows, w, v) = (ws.rows, c.width, c.vocab_size);
        let b = &self.backend;
        let x = if l.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        if c.tied_head {
            return self.tied_head(ws, targets, backward, grad_scale, counted);
        }
        b.gemm(&Gemm::new(rows, w, 2 * w, false, false).offsets(0, l.ctl, 0), x, &self.params, &mut ws.real);
        let mut loss = 0.0;
        let chunk = HEAD_CHUNK.min(rows);
        let scale = grad_scale / counted as f32;
        for start in (0..rows).step_by(chunk) {
            let len = chunk.min(rows - start);
            b.gemm(&Gemm::new(len, v, w, false, false).offsets(start * w, l.head, 0), &ws.real, &self.params, &mut ws.logits);
            b.add_row_vector(&mut ws.logits, len, v, &self.params, l.head_bias);
            loss += b.cross_entropy(&mut ws.logits, len, v, targets, start, scale);
            if backward {
                b.column_sums(&ws.logits, len, v, &mut self.grads, l.head_bias);
                b.gemm(&Gemm::new(w, v, len, true, false).ld(w, v, v).offsets(start * w, 0, l.head).accumulate(), &ws.real, &ws.logits, &mut self.grads);
                b.gemm(&Gemm::new(len, w, v, false, true).ld(v, v, w).offsets(0, l.head, start * w), &ws.logits, &self.params, &mut ws.d_real);
            }
        }
        if backward {
            let x = if l.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
            b.gemm(&Gemm::new(2 * w, w, rows, true, false).offsets(0, 0, l.ctl).accumulate(), x, &ws.d_real, &mut self.grads);
            b.gemm(&Gemm::new(rows, 2 * w, w, false, true).offsets(0, l.ctl, 0), &ws.d_real, &self.params, &mut ws.dx);
        }
        loss / counted as f64
    }

    /// Factorized output in chunks: loss −log P(a | x) − log P(b | a, x) per counted position (group ids and member
    /// ids of the targets); with `backward`, the gradients of the group table, the embedding and the biases, and
    /// d(head input) in `dx`.
    fn factorized_head(&mut self, ws: &mut Workspace<B>, groups: &B::Ids, members: &B::Ids, backward: bool, grad_scale: f32, counted: usize) -> f64 {
        let (c, l) = (&self.config, &self.layout);
        let (rows, w, v) = (ws.rows, c.width, c.vocab_size);
        let g = l.groups.expect("factorized head without group table");
        let b = &self.backend;
        let x = if l.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let mut loss = 0.0;
        let chunk = HEAD_CHUNK.min(rows);
        let scale = grad_scale / counted as f32;
        for start in (0..rows).step_by(chunk) {
            let len = chunk.min(rows - start);
            // P(a | x): logits Re<x, G_a> + c_a over the A groups.
            for (part, table) in [(0, g.re), (1, g.im)] {
                let mut gm = Gemm::new(len, g.count, w, false, true).ld(2 * w, w, g.count).offsets(start * 2 * w + part * w, table, 0);
                if part == 1 {
                    gm = gm.accumulate();
                }
                b.gemm(&gm, x, &self.params, &mut ws.logits);
            }
            b.add_row_vector(&mut ws.logits, len, g.count, &self.params, g.bias);
            loss += b.cross_entropy(&mut ws.logits, len, g.count, groups, start, scale);
            if backward {
                b.column_sums(&ws.logits, len, g.count, &mut self.grads, g.bias);
                for (part, table) in [(0, g.re), (1, g.im)] {
                    b.gemm(&Gemm::new(g.count, w, len, true, false).ld(g.count, 2 * w, w).offsets(0, start * 2 * w + part * w, table).accumulate(), &ws.logits, x, &mut self.grads);
                    b.gemm(&Gemm::new(len, w, g.count, false, false).ld(g.count, w, 2 * w).offsets(0, table, start * 2 * w + part * w), &ws.logits, &self.params, &mut ws.dx);
                }
            }
            // P(b | a, x): logits Re<x, e_v> + b_v over the B members of the target group.
            b.group_member_logits(x, start, len, w, &self.params, l.embedding_re, l.embedding_im, l.head_bias, groups, g.size, v, &mut ws.logits);
            loss += b.cross_entropy(&mut ws.logits, len, g.size, members, start, scale);
            if backward {
                b.group_member_logits_backward(&ws.logits, x, start, len, w, &self.params, l.embedding_re, l.embedding_im, l.head_bias, groups, g.size, v, &mut ws.dx, &mut self.grads);
            }
        }
        loss / counted as f64
    }

    /// Torus output in chunks: loss −log P(k1 | x) − log P(k2 | k1, x) − log P(k3 | k1, k2, x) per counted position
    /// (`ids` = conditioning ids of the three factors, then their target ids); with `backward`, the gradients of the
    /// torus parameters and d(head input) in `dx`.
    fn torus_head(&mut self, ws: &mut Workspace<B>, ids: &[B::Ids; 6], backward: bool, grad_scale: f32, counted: usize) -> f64 {
        let (c, l) = (&self.config, &self.layout);
        let (rows, w) = (ws.rows, c.width);
        let t = l.torus.expect("torus head without torus parameters");
        let b = &self.backend;
        let x = if l.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let mut loss = 0.0;
        let chunk = HEAD_CHUNK.min(rows);
        let scale = grad_scale / counted as f32;
        for start in (0..rows).step_by(chunk) {
            let len = chunk.min(rows - start);
            for (i, lv) in t.levels.iter().enumerate() {
                let (hidden, k) = (lv.hidden, lv.k);
                torus_level_forward(b, &self.params, lv, w, x, start, len, &ids[i], start, &mut ws.torus_h, &mut ws.torus_g, &mut ws.logits);
                loss += b.cross_entropy(&mut ws.logits, len, k, &ids[3 + i], start, scale);
                if backward {
                    // logits now hold d(loss)/d(logits).
                    b.column_sums(&ws.logits, len, k, &mut self.grads, lv.bias);
                    b.gemm(&Gemm::new(hidden, k, len, true, false).offsets(0, 0, lv.b).accumulate(), &ws.torus_g, &ws.logits, &mut self.grads);
                    b.gemm(&Gemm::new(len, hidden, k, false, true).offsets(0, lv.b, 0), &ws.logits, &self.params, &mut ws.torus_dg);
                    b.swiglu_backward(&ws.torus_h, &ws.torus_dg, len, hidden, &mut ws.torus_dh);
                    b.gemm(&Gemm::new(2 * w, 2 * hidden, len, true, false).offsets(start * 2 * w, 0, lv.a).accumulate(), x, &ws.torus_dh, &mut self.grads);
                    let mut dx = Gemm::new(len, 2 * w, 2 * hidden, false, true).offsets(0, lv.a, start * 2 * w);
                    if i > 0 {
                        dx = dx.accumulate();
                    }
                    b.gemm(&dx, &ws.torus_dh, &self.params, &mut ws.dx);
                    b.embed_backward(&ws.torus_dh, &ids[i], start, len, hidden, &mut self.grads, lv.cond_a, lv.cond_b);
                }
            }
        }
        loss / counted as f64
    }

    /// log P(v | x) of every token from the torus output at row `position` of `x` (the leftover places of the K^3
    /// grid keep a little probability, so the values sum to at most 1).
    fn torus_log_probs(&self, x: &B::Buf, position: usize) -> Vec<f32> {
        let (b, c, l) = (&self.backend, &self.config, &self.layout);
        let w = c.width;
        let t = l.torus.expect("torus head without torus parameters");
        let row = b.download(x)[position * 2 * w..(position + 1) * 2 * w].to_vec();
        let mut level_log_probs = Vec::new();
        for lv in &t.levels {
            // One row per value of the conditioning coordinates.
            let n = lv.conds;
            let xs = b.upload(&row.repeat(n));
            let ids = b.upload_ids(&(0..n as u32).collect::<Vec<_>>());
            let (mut h, mut g, mut logits) = (b.zeros(n * 2 * lv.hidden), b.zeros(n * lv.hidden), b.zeros(n * lv.k));
            torus_level_forward(b, &self.params, lv, w, &xs, 0, n, &ids, 0, &mut h, &mut g, &mut logits);
            let mut values = b.download(&logits);
            values.truncate(n * lv.k);
            for logits in values.chunks_mut(lv.k) {
                let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let log_sum = logits.iter().map(|v| (v - max).exp()).sum::<f32>().ln() + max;
                logits.iter_mut().for_each(|v| *v -= log_sum);
            }
            level_log_probs.push(values);
        }
        let (k, f) = (t.k as u32, t.frequent as u32);
        (0..c.vocab_size as u32)
            .map(|v| match c.torus_place(v) {
                TorusPlace::Frequent(i) => level_log_probs[0][i as usize],
                TorusPlace::Rare(k1, k2, k3) => {
                    let pair = k1 * k + k2;
                    level_log_probs[0][(f + k1) as usize] + level_log_probs[1][pair as usize] + level_log_probs[2][(pair * k + k3) as usize]
                }
            })
            .collect()
    }

    /// Tied head: logits Re<x, e_v> = x_re Er^T + x_im Ei^T (+ bias), in chunks; with `backward`, the embedding and
    /// bias gradients and d(head input) in `dx`.
    fn tied_head(&mut self, ws: &mut Workspace<B>, targets: &B::Ids, backward: bool, grad_scale: f32, counted: usize) -> f64 {
        let (c, l) = (&self.config, &self.layout);
        let (rows, w, v) = (ws.rows, c.width, c.vocab_size);
        let b = &self.backend;
        let x = if l.final_norm.is_some() { &ws.final_normed } else { &ws.final_x };
        let mut loss = 0.0;
        let chunk = HEAD_CHUNK.min(rows);
        let scale = grad_scale / counted as f32;
        for start in (0..rows).step_by(chunk) {
            let len = chunk.min(rows - start);
            for (part, table) in [(0, l.embedding_re), (1, l.embedding_im)] {
                let mut g = Gemm::new(len, v, w, false, true).ld(2 * w, w, v).offsets(start * 2 * w + part * w, table, 0);
                if part == 1 {
                    g = g.accumulate();
                }
                b.gemm(&g, x, &self.params, &mut ws.logits);
            }
            b.add_row_vector(&mut ws.logits, len, v, &self.params, l.head_bias);
            loss += match (backward, self.teacher.as_mut()) {
                (true, Some(teacher)) => {
                    let q = teacher.teacher_logits(start, len);
                    b.distill_cross_entropy(&mut ws.logits, q, len, v, targets, start, scale, self.teacher_alpha)
                }
                _ => b.cross_entropy(&mut ws.logits, len, v, targets, start, scale),
            };
            if backward {
                b.column_sums(&ws.logits, len, v, &mut self.grads, l.head_bias);
                for (part, table) in [(0, l.embedding_re), (1, l.embedding_im)] {
                    // dE += dlogits^T x_part (v x w), d x_part = dlogits E (len x w).
                    b.gemm(&Gemm::new(v, w, len, true, false).ld(v, 2 * w, w).offsets(0, start * 2 * w + part * w, table).accumulate(), &ws.logits, x, &mut self.grads);
                    b.gemm(&Gemm::new(len, w, v, false, false).ld(v, w, 2 * w).offsets(0, table, start * 2 * w + part * w), &ws.logits, &self.params, &mut ws.dx);
                }
            }
        }
        loss / counted as f64
    }

    /// Complex linear backward: `d_in = d_out W'^T`, weight gradient folded from `in'^T d_out`.
    #[allow(clippy::too_many_arguments)]
    fn linear_backward(b: &B, input: &B::Buf, d_out: &B::Buf, block: &B::Buf, weight: ComplexWeight, rows: usize, block_grad: &mut B::Buf, grads: &mut B::Buf, d_in: &mut B::Buf) {
        let (k, n) = (weight.k, weight.n);
        b.gemm(&Gemm::new(2 * k, 2 * n, rows, true, false), input, d_out, block_grad);
        b.fold_block_grad(block_grad, k, n, grads, weight.re, weight.im);
        b.gemm(&Gemm::new(rows, 2 * k, 2 * n, false, true), d_out, block, d_in);
    }

    fn backward(&mut self, ws: &mut Workspace<B>, inputs: &B::Ids) {
        let c = self.config.clone();
        let (rows, batch, w, t, heads, hd, hf) = (ws.rows, ws.batch, c.width, c.seq_len, c.heads, c.head_dim(), c.ffn_hidden);
        let beta = c.residual_beta();
        let scale = 1.0 / ((hd as f64).sqrt() + 1e-12) as f32;
        let b = &self.backend;
        // ws.dx holds d(head input); through the final norm to d(layer output) of the last layer.
        if let Some(n) = self.layout.final_norm {
            b.layer_norm_backward(&ws.final_x, &ws.stats_final, &ws.dx, rows, w, !c.rms_norm, &self.params, n.gamma, &mut ws.d_out, &mut self.grads, n.gamma, n.beta);
            b.copy(&ws.d_out, 0, &mut ws.dx, 0, rows * 2 * w);
        }
        let aw = c.attention_width();
        for i in (0..c.layers).rev() {
            let lo = self.layout.layers[i].clone();
            let blk = &self.blocks[i];
            let (w1, w2) = (&blk.w1, &blk.w2);
            let a = &ws.layers[i];

            // Feed-forward: y = mid + beta leaky(o) (or y = mid + o), o = g W2 + b2.
            if c.standard_residual {
                b.copy(&ws.dx, 0, &mut ws.d_out, 0, rows * 2 * w);
            } else {
                b.leaky_residual_backward(&a.out, &ws.dx, rows, w, beta, LEAKY_SLOPE, &mut ws.d_out);
            }
            b.column_sums(&ws.d_out, rows, 2 * w, &mut self.grads, lo.b2);
            if self.recompute_ffn {
                // The hidden activations of this layer again (the shared buffer holds those of another layer).
                b.gemm(&Gemm::new(rows, 4 * hf, 2 * w, false, false), &a.h2, w1, &mut ws.ffn_hidden);
                b.add_row_vector(&mut ws.ffn_hidden, rows, 4 * hf, &self.params, lo.b1);
                b.gated(&ws.ffn_hidden, rows, hf, &mut ws.ffn_gated);
            }
            let (hidden, gated) = if self.recompute_ffn { (&ws.ffn_hidden, &ws.ffn_gated) } else { (&a.hidden, &a.gated) };
            Self::linear_backward(b, gated, &ws.d_out, w2, lo.w2, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_gated);
            b.gated_backward(hidden, &ws.d_gated, rows, hf, &mut ws.d_hidden);
            b.column_sums(&ws.d_hidden, rows, 4 * hf, &mut self.grads, lo.b1);
            Self::linear_backward(b, &a.h2, &ws.d_hidden, w1, lo.w1, rows, &mut self.block_grad, &mut self.grads, &mut ws.dtmp);
            // d(mid) = dy + norm backward of d(h2).
            b.layer_norm_backward(&a.mid, &a.stats2, &ws.dtmp, rows, w, !c.rms_norm, &self.params, lo.ffn_norm.gamma, &mut ws.d_out, &mut self.grads, lo.ffn_norm.gamma, lo.ffn_norm.beta);
            b.axpy(1.0, &ws.d_out, &mut ws.dx, rows * 2 * w);

            if let (Some(wqkv), Some(wqkv_block)) = (lo.wqkv, &blk.wqkv) {
                // Attention: mid = input + beta [att | 0] (or input + beta att with complex values).
                if let (Some(wo), Some(wo_block)) = (lo.wo, &blk.wo) {
                    // mid = input + beta att Wo: d(att Wo) = beta dx, then back through Wo.
                    b.copy(&ws.dx, 0, &mut ws.d_o, 0, rows * 2 * w);
                    b.scale(&mut ws.d_o, rows * 2 * w, beta);
                    Self::linear_backward(b, &a.att, &ws.d_o, wo_block, wo, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_att);
                } else if c.complex_values {
                    b.copy(&ws.dx, 0, &mut ws.d_att, 0, rows * 2 * w);
                    b.scale(&mut ws.d_att, rows * 2 * w, beta);
                } else {
                    b.real_part_scaled(&ws.dx, rows, w, beta, &mut ws.d_att);
                }
                if c.value_phase {
                    // Back through out_t *= exp(-i t f): multiply by the conjugate phase.
                    b.phase_rotate(&mut ws.d_att, 2 * w, 0, w, rows, t, heads, hd, VALUE_PHASE_BASE, 1.0);
                }
                b.fill(&mut ws.d_qkv, 0, rows * 6 * w, 0.0);
                let pyramid = lo.pyramid_bias;
                if let Some(bias) = pyramid {
                    // Pyramid attention: dq written, dk / dv added (level 0 into d_kh / d_qkv, levels >= 1 into the
                    // pyramid gradients, which are then pushed down to level 0).
                    let scale = 1.0 / ((2.0 * hd as f64).sqrt() + 1e-12) as f32;
                    for buf in [&mut ws.d_kh, &mut ws.d_pk, &mut ws.d_pv] {
                        b.fill(buf, 0, rows * 2 * w, 0.0);
                    }
                    b.pyramid_attention_backward(&a.qh, &a.kh, &a.qkv, &a.pk, &a.pv, &a.lse, &a.att, &ws.d_att, rows, t, heads, hd, c.window, c.pyramid_blocks, &self.params, bias, scale, super::backend::PyramidExt { correction: lo.pyramid_corr, ..c.pyramid_ext() }, &mut ws.d_qh, &mut ws.d_kh, &mut ws.d_qkv, &mut ws.d_pk, &mut ws.d_pv, &mut self.grads);
                    b.pyramid_build_backward(&a.kh, &a.qkv, &a.pk, &a.pv, &self.params, lo.pyramid_gate, rows, t, heads, hd, &mut ws.d_pk, &mut ws.d_pv, &mut ws.d_kh, &mut ws.d_qkv, &mut self.grads);
                }
                if let (Some(cs), None) = (c.band_chunk(), pyramid) {
                    let n = 2 * cs;
                    for s in 0..batch {
                        for k in 0..t.div_ceil(cs) {
                            let (ks, q, nk) = band_shape(k, cs, t);
                            let p_off = (s * heads * t + k * cs) * n;
                            for part in 0..aw / w {
                                let v_off = (s * t + ks) * 6 * w + 2 * w + part * 3 * w;
                                let d_off = (s * t + k * cs) * aw + part * w;
                                let mut g = Gemm::new(q, nk, hd, false, true).ld(aw, 6 * w, n).offsets(d_off, v_off, p_off).batched(heads, hd, hd, t * n);
                                if part > 0 {
                                    g = g.accumulate();
                                }
                                b.gemm(&g, &ws.d_att, &a.qkv, &mut ws.d_probs);
                                // Overlapping key ranges of neighbouring chunks: dV is summed (d_qkv starts at 0).
                                let g = Gemm::new(nk, hd, q, true, false).ld(n, aw, 6 * w).offsets(p_off, d_off, v_off).batched(heads, t * n, hd, hd).accumulate();
                                b.gemm(&g, &a.probs, &ws.d_att, &mut ws.d_qkv);
                            }
                        }
                    }
                }
                for s in 0..if pyramid.is_some() || c.band_chunk().is_some() { 0 } else { batch } {
                    for part in 0..aw / w {
                        // dP = sum over parts of d_att V^T, dV = P^T d_att (V = Re(V), and Im(V) with complex values).
                        let v_off = s * t * 6 * w + 2 * w + part * 3 * w;
                        let mut g = Gemm::new(t, t, hd, false, true).ld(aw, 6 * w, t).offsets(s * t * aw + part * w, v_off, s * heads * t * t).batched(heads, hd, hd, t * t);
                        if part > 0 {
                            g = g.accumulate();
                        }
                        b.gemm(&g, &ws.d_att, &a.qkv, &mut ws.d_probs);
                        let g = Gemm::new(t, hd, t, true, false).ld(t, aw, 6 * w).offsets(s * heads * t * t, s * t * aw + part * w, v_off).batched(heads, t * t, hd, hd);
                        b.gemm(&g, &a.probs, &ws.d_att, &mut ws.d_qkv);
                    }
                }
                if c.value_phase {
                    // dV = d(rotated V) exp(-i s f).
                    b.phase_rotate(&mut ws.d_qkv, 6 * w, 2 * w, 5 * w, rows, t, heads, hd, VALUE_PHASE_BASE, -1.0);
                }
                if pyramid.is_some() {
                    // d_qh, d_kh written above.
                } else if c.hedgehog {
                    b.normalize_window_backward(&a.probs, &a.hsum, &mut ws.d_probs, batch * heads, t, c.window);
                    let bufs = HedgehogGrads { d_phq: &mut ws.d_phq, d_phk: &mut ws.d_phk, d_hu: &mut ws.d_hu, block_grad: &mut self.block_grad, grads: &mut self.grads, d_qh: &mut ws.d_qh, d_kh: &mut ws.d_kh };
                    Self::hedgehog_backward(b, &c, &lo, blk, rows, batch, &a.qh, &a.kh, &a.phq, &a.phk, &ws.d_probs, bufs);
                } else if let Some(cs) = c.band_chunk() {
                    b.softmax_band_backward(&a.probs, &mut ws.d_probs, batch * heads * t, 2 * cs);
                } else {
                    b.softmax_window_backward(&a.probs, &mut ws.d_probs, batch * heads, t);
                }
                if c.hedgehog || pyramid.is_some() {
                    // d_qh, d_kh written above.
                } else if c.hermitian_scores {
                    // d[qr|qi] = scale dS [kr|ki], d[kr|ki] = scale dS^T [qr|qi] (head-planar).
                    let hscale = 1.0 / ((2.0 * hd as f64).sqrt() + 1e-12) as f32;
                    if let Some(cs) = c.band_chunk() {
                        let n = 2 * cs;
                        b.fill(&mut ws.d_kh, 0, rows * 2 * w, 0.0);
                        for s in 0..batch {
                            for k in 0..t.div_ceil(cs) {
                                let (ks, q, nk) = band_shape(k, cs, t);
                                let p_off = (s * heads * t + k * cs) * n;
                                let g = Gemm::new(q, 2 * hd, nk, false, false).ld(n, 2 * w, 2 * w).offsets(p_off, (s * t + ks) * 2 * w, (s * t + k * cs) * 2 * w).batched(heads, t * n, 2 * hd, 2 * hd).alpha(hscale);
                                b.gemm(&g, &ws.d_probs, &a.kh, &mut ws.d_qh);
                                let g = Gemm::new(nk, 2 * hd, q, true, false).ld(n, 2 * w, 2 * w).offsets(p_off, (s * t + k * cs) * 2 * w, (s * t + ks) * 2 * w).batched(heads, t * n, 2 * hd, 2 * hd).alpha(hscale).accumulate();
                                b.gemm(&g, &ws.d_probs, &a.qh, &mut ws.d_kh);
                            }
                        }
                    }
                    for s in 0..if c.band_chunk().is_some() { 0 } else { batch } {
                        let g = Gemm::new(t, 2 * hd, t, false, false).ld(t, 2 * w, 2 * w).offsets(s * heads * t * t, s * t * 2 * w, s * t * 2 * w).batched(heads, t * t, 2 * hd, 2 * hd).alpha(hscale);
                        b.gemm(&g, &ws.d_probs, &a.kh, &mut ws.d_qh);
                        let g = Gemm::new(t, 2 * hd, t, true, false).ld(t, 2 * w, 2 * w).offsets(s * heads * t * t, s * t * 2 * w, s * t * 2 * w).batched(heads, t * t, 2 * hd, 2 * hd).alpha(hscale);
                        b.gemm(&g, &ws.d_probs, &a.qh, &mut ws.d_kh);
                    }
                } else {
                    for s in 0..batch {
                        // dq = scale dS k, dk = scale dS^T q.
                        let g = Gemm::new(t, hd, t, false, false).ld(t, w, w).offsets(s * heads * t * t, s * t * w, s * t * w).batched(heads, t * t, hd, hd).alpha(scale);
                        b.gemm(&g, &ws.d_probs, &a.kr, &mut ws.d_qr);
                        let g = Gemm::new(t, hd, t, true, false).ld(t, w, w).offsets(s * heads * t * t, s * t * w, s * t * w).batched(heads, t * t, hd, hd).alpha(scale);
                        b.gemm(&g, &ws.d_probs, &a.qr, &mut ws.d_kr);
                    }
                    // ComplexToLinear per head: dW = [Qr|Qi]^T dq_real, d[Qr|Qi] = dq_real W^T.
                    for (heads_buf, d_real, d_heads, ctl_off) in [(&a.qh, &ws.d_qr, &mut ws.d_qh, lo.ctl_q), (&a.kh, &ws.d_kr, &mut ws.d_kh, lo.ctl_k)] {
                        let g = Gemm::new(2 * hd, hd, rows, true, false).ld(2 * w, w, hd).offsets(0, 0, ctl_off).batched(heads, 2 * hd, hd, 2 * hd * hd).accumulate();
                        b.gemm(&g, heads_buf, d_real, &mut self.grads);
                        let g = Gemm::new(rows, 2 * hd, hd, false, true).ld(w, hd, 2 * w).offsets(0, ctl_off, 0).batched(heads, hd, 2 * hd * hd, 2 * hd);
                        b.gemm(&g, d_real, &self.params, d_heads);
                    }
                }
                if c.qk_norm {
                    b.head_norm_backward(&a.qraw, &a.stats_q, &ws.d_qh, rows, heads, hd, &self.params, lo.qk_scale, &mut ws.d_hn, &mut self.grads);
                    b.rope_from_heads(&ws.d_hn, rows, t, heads, hd, c.rope(), &mut ws.d_qkv, 6 * w, 0, 3 * w);
                    b.head_norm_backward(&a.kraw, &a.stats_k, &ws.d_kh, rows, heads, hd, &self.params, None, &mut ws.d_hn, &mut self.grads);
                    b.rope_from_heads(&ws.d_hn, rows, t, heads, hd, c.rope(), &mut ws.d_qkv, 6 * w, w, 4 * w);
                } else {
                    b.rope_from_heads(&ws.d_qh, rows, t, heads, hd, c.rope(), &mut ws.d_qkv, 6 * w, 0, 3 * w);
                    b.rope_from_heads(&ws.d_kh, rows, t, heads, hd, c.rope(), &mut ws.d_qkv, 6 * w, w, 4 * w);
                }
                Self::linear_backward(b, &a.h1, &ws.d_qkv, wqkv_block, wqkv, rows, &mut self.block_grad, &mut self.grads, &mut ws.dtmp);
            }
            if let (Some(m), Some(wvg), Some(mixer_wo)) = (lo.mixer, &blk.wvg, &blk.mixer_wo) {
                // Mixer: d(u Wo) = beta dx -> du -> d[z | g] -> d[v | g] (wavelet conv backward) -> dh.
                b.copy(&ws.dx, 0, &mut ws.d_mo, 0, rows * 2 * w);
                b.scale(&mut ws.d_mo, rows * 2 * w, beta);
                Self::linear_backward(b, &a.u, &ws.d_mo, mixer_wo, m.wo, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_u);
                b.gated_backward(&a.cg, &ws.d_u, rows, w, &mut ws.d_cg);
                b.copy(&ws.d_cg, 0, &mut ws.d_vg, 0, rows * 4 * w);
                let gates = blk.wsel.is_some().then_some((&a.sel, 2 * WAVELET_SCALES));
                b.wavelet_conv_backward_input(&ws.d_cg, 4 * w, 0, 2 * w, rows, t, w, &self.params, m.taps_re, m.taps_im, WAVELET_SCALES, WAVELET_TAPS, gates, &mut ws.d_vg);
                b.wavelet_conv_backward_taps(&ws.d_cg, &a.vg, 4 * w, 0, 2 * w, rows, t, w, WAVELET_SCALES, WAVELET_TAPS, gates, &mut self.grads, m.taps_re, m.taps_im);
                Self::linear_backward(b, &a.h1, &ws.d_vg, wvg, m.wvg, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_mo);
                if let (Some(wsel), Some(wsel_block)) = (m.wsel, &blk.wsel) {
                    // Gates: d(pre-activation) into the real part, 0 in the imaginary part; then back through Wsel.
                    b.fill(&mut ws.d_sel, 0, rows * 2 * WAVELET_SCALES, 0.0);
                    b.wavelet_conv_backward_gates(&ws.d_cg, &a.vg, 4 * w, 0, 2 * w, rows, t, w, &self.params, m.taps_re, m.taps_im, WAVELET_SCALES, WAVELET_TAPS, (&a.sel, 2 * WAVELET_SCALES), &mut ws.d_sel);
                    Self::linear_backward(b, &a.h1, &ws.d_sel, wsel_block, wsel, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_sel_h);
                    b.axpy(1.0, &ws.d_sel_h, &mut ws.d_mo, rows * 2 * w);
                }
                if lo.wqkv.is_some() {
                    b.axpy(1.0, &ws.d_mo, &mut ws.dtmp, rows * 2 * w);
                } else {
                    b.copy(&ws.d_mo, 0, &mut ws.dtmp, 0, rows * 2 * w);
                }
            }
            if let (Some(bo), Some([wtheta, wvg, bwo])) = (lo.bayes, &blk.bayes) {
                // Bayes: d(y Wo) = beta dx -> dy -> norm backward -> du -> d[N | g] -> recurrence backward -> d[v | g],
                // dθ -> dh.
                b.copy(&ws.dx, 0, &mut ws.d_mo, 0, rows * 2 * w);
                b.scale(&mut ws.d_mo, rows * 2 * w, beta);
                Self::linear_backward(b, &a.bnorm, &ws.d_mo, bwo, bo.wo, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_bnorm);
                b.layer_norm_backward(&a.u, &a.bstats, &ws.d_bnorm, rows, w, false, &self.params, bo.norm.gamma, &mut ws.d_u, &mut self.grads, bo.norm.gamma, bo.norm.beta);
                b.gated_backward(&a.cg, &ws.d_u, rows, w, &mut ws.d_cg);
                b.copy(&ws.d_cg, 0, &mut ws.d_vg, 0, rows * 4 * w);
                b.fill(&mut ws.d_theta, 0, rows * 4 * w, 0.0);
                if c.bayes_variant != BayesVariant::Sum {
                    b.bayes_gen_scan_backward(c.bayes_variant.mode(), &a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &ws.d_cg, &a.states, &mut ws.bayes_scratch, &mut ws.d_theta, &mut ws.d_vg, &mut self.grads);
                } else if c.bayes_delta {
                    b.bayes_delta_scan_backward(&a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &ws.d_cg, &a.states, &mut ws.bayes_scratch, &mut ws.d_theta, &mut ws.d_vg, &mut self.grads);
                } else {
                    b.bayes_scan_backward(&a.theta, &a.vg, 4 * w, rows, t, heads, hd, c.bayes_chunk(), &self.params, bo.decay, &ws.d_cg, &a.states, &mut ws.bayes_scratch, &mut ws.d_theta, &mut ws.d_vg, &mut self.grads);
                }
                Self::linear_backward(b, &a.h1, &ws.d_vg, wvg, bo.wvg, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_mo);
                Self::linear_backward(b, &a.h1, &ws.d_theta, wtheta, bo.wtheta, rows, &mut self.block_grad, &mut self.grads, &mut ws.d_bh);
                b.axpy(1.0, &ws.d_bh, &mut ws.d_mo, rows * 2 * w);
                if lo.wqkv.is_some() || lo.mixer.is_some() {
                    b.axpy(1.0, &ws.d_mo, &mut ws.dtmp, rows * 2 * w);
                } else {
                    b.copy(&ws.d_mo, 0, &mut ws.dtmp, 0, rows * 2 * w);
                }
            }
            b.layer_norm_backward(&a.input, &a.stats1, &ws.dtmp, rows, w, !c.rms_norm, &self.params, lo.attention_norm.gamma, &mut ws.d_out, &mut self.grads, lo.attention_norm.gamma, lo.attention_norm.beta);
            b.axpy(1.0, &ws.d_out, &mut ws.dx, rows * 2 * w);
        }
        // Input norm and embedding.
        let l = &self.layout;
        b.layer_norm_backward(&ws.embedded, &ws.stats0, &ws.dx, rows, w, !c.rms_norm, &self.params, l.input_norm.gamma, &mut ws.d_out, &mut self.grads, l.input_norm.gamma, l.input_norm.beta);
        b.embed_backward(&ws.d_out, inputs, 0, rows, w, &mut self.grads, l.embedding_re, l.embedding_im);
    }
}

fn is_zero(x: &usize) -> bool {
    *x == 0
}
