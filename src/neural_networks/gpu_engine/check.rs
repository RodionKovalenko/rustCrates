//! Whole-model check of the CUDA backend against the CPU reference: same parameters and batch, then the loss and the
//! gradient of every parameter segment are compared. Run on the training GPU before a long job
//! (`engine-gpu-check <arch>`), so that a wrong kernel shows up in seconds instead of as a bad training run.

use super::backend::Backend;
use super::cpu::CpuBackend;
use super::cuda::{CudaBackend, Precision};
use super::model::{BayesLayers, EngineConfig, Model, WaveletMixer};

/// A small model of the same architecture as `c` (all flags kept; enough layers for every layer kind).
pub fn small_config(c: &EngineConfig) -> EngineConfig {
    // Enough layers for every layer kind: hybrid2 needs 3, two attention layers of L need L = 4 (Bayes in 0 and 2).
    let layers = if c.bayes_layers == BayesLayers::TwoAttention { 4 } else if c.wavelet_mixer == WaveletMixer::Hybrid2 || c.bayes_layers == BayesLayers::Triple { 3 } else { 2 };
    let (width, ffn_hidden) = if c.real { (48, 80) } else { (64, 96) };
    // Pyramid attention: a small window and 2 blocks per level, so that the check reaches levels 1 to 3.
    let (window, pyramid_blocks) = if c.pyramid_blocks > 0 { (4, 2) } else { (c.window.min(32), 0) };
    // Hybrid torus: keep frequent tokens and torus places both present in the small vocabulary.
    let torus_frequent = c.torus_frequent.min(64);
    // Grouped-query attention and a free head size (Qwen3): 4 query heads on 2 key/value heads of 16.
    let (kv_heads, head_size) = (if c.kv_heads > 0 { 2 } else { 0 }, if c.head_size > 0 { 16 } else { 0 });
    EngineConfig { vocab_size: 300, width, heads: 4, kv_heads, head_size, ffn_hidden, seq_len: 32, window, pyramid_blocks, layers, torus_frequent, ..c.clone() }
}

/// Pyramid attention at the head size of the trained models (head_dim 64): a longer sequence of odd length, so that
/// the tiled GPU kernels see several tiles, a ragged last tile, union chunks across levels and levels up to 5.
pub fn pyramid_wide_config(c: &EngineConfig) -> Option<EngineConfig> {
    (c.pyramid_blocks > 0).then(|| EngineConfig { width: 256, ffn_hidden: 128, seq_len: 83, window: 6, pyramid_blocks: 3, ..small_config(c) })
}

/// Result of a comparison: relative loss difference and the largest relative gradient difference (with its segment).
pub struct Comparison {
    pub loss_cpu: f64,
    pub loss_gpu: f64,
    pub worst: f64,
    pub worst_segment: String,
    pub median: f64,
}

/// Loss and gradients of `config` on the GPU (`grad_scale`: loss scale of the GPU pass, divided out) against the CPU;
/// with `distill`, of the distillation pass (`Model::distill`) instead of the language-model loss.
pub fn compare_backends(backend: CudaBackend, config: &EngineConfig, grad_scale: f32, distill: bool) -> Comparison {
    let mut cpu = Model::new(CpuBackend, config.clone(), 3);
    let mut params = cpu.params.clone();
    // Detail-correction strengths start at 0: move them away so that every path of the correction is compared.
    for seg in cpu.layout.segments.iter().filter(|s| s.name.contains("pyramid_corr")) {
        for (k, p) in params[seg.offset..seg.offset + seg.len()].iter_mut().enumerate() {
            *p = 0.3 + 0.2 * (k % 5) as f32;
        }
    }
    cpu = Model::from_parameters(CpuBackend, config.clone(), &params);
    let mut gpu = Model::from_parameters(backend, config.clone(), &params);
    cpu.distill = distill;
    gpu.distill = distill;
    let t = config.seq_len;
    let mut seed = 9u64;
    let ids: Vec<u32> = (0..3 * (t + 1))
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % config.vocab_size as u64) as u32
        })
        .collect();
    cpu.zero_grads();
    gpu.zero_grads();
    let (loss_cpu, loss_gpu) = (cpu.forward_backward(&ids, true, 1.0), gpu.forward_backward(&ids, true, grad_scale));
    let g_gpu: Vec<f32> = gpu.backend.download(&gpu.grads).iter().map(|g| g / grad_scale).collect();
    let mut relative = Vec::new();
    let (mut worst, mut worst_segment) = (0.0f64, String::new());
    for seg in &cpu.layout.segments {
        let (a, b) = (&cpu.grads[seg.offset..seg.offset + seg.len()], &g_gpu[seg.offset..seg.offset + seg.len()]);
        let norm = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6) as f64;
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / norm;
        relative.extend(a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64 / norm));
        if diff > worst || diff.is_nan() {
            (worst, worst_segment) = (if diff.is_nan() { f64::INFINITY } else { diff }, seg.name.clone());
        }
    }
    relative.sort_by(|a, b| a.total_cmp(b));
    let median = relative.get(relative.len() / 2).copied().unwrap_or(0.0);
    Comparison { loss_cpu, loss_gpu, worst, worst_segment, median }
}

/// `engine-gpu-check`: compares a small model of the architecture `config` on the GPU (f32 GEMMs) with the CPU
/// (with `distill`: the distillation pass); an error if the loss or a gradient differs by more than `tolerance`.
pub fn gpu_check(config: &EngineConfig, tolerance: f64, distill: bool) -> Result<String, String> {
    let small = small_config(config);
    let backend = CudaBackend::new(0, Precision::F32)?;
    let device = backend.device_name();
    let c = compare_backends(backend, &small, 1.0, distill);
    let report = format!(
        "{device}: loss cpu {:.6} gpu {:.6}; largest relative gradient difference {:.2e} ({}), median {:.2e}",
        c.loss_cpu, c.loss_gpu, c.worst, c.worst_segment, c.median
    );
    let ok = |c: &Comparison| (c.loss_cpu - c.loss_gpu).abs() <= tolerance * c.loss_cpu.abs() && c.worst <= tolerance;
    if !ok(&c) {
        return Err(format!("GPU and CPU differ: {report}"));
    }
    if let Some(wide) = pyramid_wide_config(config) {
        let c = compare_backends(CudaBackend::new(0, Precision::F32)?, &wide, 1.0, distill);
        let wide_report = format!("pyramid head_dim 64, seq 83: loss cpu {:.6} gpu {:.6}; largest relative gradient difference {:.2e} ({}), median {:.2e}", c.loss_cpu, c.loss_gpu, c.worst, c.worst_segment, c.median);
        if !ok(&c) {
            return Err(format!("GPU and CPU differ: {report}; {wide_report}"));
        }
        return Ok(format!("{report}\n{wide_report}"));
    }
    Ok(report)
}

/// Distillation from a teacher on the GPU (teacher on a sibling backend of the same stream) against the CPU: a small
/// student of the architecture `student` with a small Qwen3-shaped teacher, alpha 0.5; loss and every gradient.
pub fn teacher_check(student: &EngineConfig, tolerance: f64) -> Result<String, String> {
    let s = EngineConfig { tied_head: true, torus_head: false, factorized_head: false, ..small_config(student) };
    let t = EngineConfig { vocab_size: s.vocab_size, seq_len: s.seq_len, window: s.seq_len, ..small_config(&EngineConfig::preset("qwen3").unwrap()) };
    let ids: Vec<u32> = (0..2 * (s.seq_len + 1)).map(|i| ((i * 37 + 11) % s.vocab_size) as u32).collect();
    let cpu_student = Model::new(CpuBackend, s.clone(), 3);
    let params = cpu_student.params.clone();
    let teacher_params = Model::new(CpuBackend, t.clone(), 5).params;
    let mut cpu = Model::from_parameters(CpuBackend, s.clone(), &params);
    cpu.teacher = Some(Box::new(Model::from_parameters(CpuBackend, t.clone(), &teacher_params)));
    let backend = CudaBackend::new(0, Precision::F32)?;
    let teacher_backend = backend.sibling();
    let mut gpu = Model::from_parameters(backend, s.clone(), &params);
    gpu.teacher = Some(Box::new(Model::from_parameters(teacher_backend, t, &teacher_params)));
    cpu.zero_grads();
    gpu.zero_grads();
    let loss_cpu = cpu.forward_backward(&ids, true, 1.0);
    let loss_gpu = gpu.forward_backward(&ids, true, 1.0);
    let (gc, gg) = (cpu.backend.download(&cpu.grads), gpu.backend.download(&gpu.grads));
    let (mut worst, mut worst_segment) = (0.0f64, String::new());
    for seg in &cpu.layout.segments {
        let range = seg.offset..seg.offset + seg.len();
        let scale = gc[range.clone()].iter().fold(0f32, |m, v| m.max(v.abs())) as f64 + 1e-12;
        let diff = gc[range.clone()].iter().zip(&gg[range]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64 / scale;
        if diff > worst {
            (worst, worst_segment) = (diff, seg.name.clone());
        }
    }
    let report = format!("distillation: loss cpu {loss_cpu:.6} gpu {loss_gpu:.6}; largest relative gradient difference {worst:.2e} ({worst_segment})");
    if (loss_cpu - loss_gpu).abs() > tolerance * loss_cpu.abs() || worst > tolerance {
        return Err(format!("GPU and CPU differ: {report}"));
    }
    Ok(report)
}
