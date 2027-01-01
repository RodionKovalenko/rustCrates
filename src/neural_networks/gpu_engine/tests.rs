//! The engine (hand-written backward pass) against the candle model (autograd) with identical parameters: same loss,
//! same gradient for every parameter. Plus a training smoke test of the CPU backend.

use super::{
    cpu::CpuBackend,
    model::{EngineConfig, Layout, Model},
};

fn tiny() -> EngineConfig {
    EngineConfig { vocab_size: 40, width: 32, layers: 2, heads: 2, ffn_hidden: 24, window: 3, seq_len: 8, complex_values: false, standard_residual: false, standard_rope: false, hermitian_scores: false, attention_output: false, rms_norm: false, scaled_init: false, tied_head: false, wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::None, qk_norm: false, value_phase: false, selective_mixer: false, hedgehog: false, bayes_layers: crate::neural_networks::gpu_engine::model::BayesLayers::None, bayes_delta: false, bayes_variant: crate::neural_networks::gpu_engine::model::BayesVariant::Sum, pyramid_blocks: 0, factorized_head: false, torus_head: false, torus_frequent: 0, torus_first_scale: 0, dense_attention: false, pyramid_refine: 0, pyramid_detail_heads: 0, pyramid_gate: false, pyramid_detail_correction: false, real: false, kv_heads: 0, head_size: 0, rope_base: 0.0, tokenizer: String::new() }
}

fn real_tiny(window: usize) -> EngineConfig {
    EngineConfig { width: 24, heads: 2, ffn_hidden: 20, window, standard_residual: true, standard_rope: true, real: true, ..tiny() }
}

fn windows(config: &EngineConfig, batch: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..batch * (config.seq_len + 1))
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % config.vocab_size as u64) as u32
        })
        .collect()
}

#[test]
fn layout_matches_parameter_count_of_the_default_model() {
    let layout = Layout::new(&EngineConfig::default());
    let (total, layers) = layout.parameter_counts();
    // Same count as the candle model (63.3 M, 24.5 M in the layers).
    assert!((63_000_000..63_600_000).contains(&total), "{total}");
    assert!((24_000_000..25_000_000).contains(&layers), "{layers}");
}

#[test]
fn training_steps_reduce_the_loss() {
    let config = tiny();
    let mut model = Model::new(CpuBackend, config.clone(), 7);
    let batch = windows(&config, 4, 3);
    let first = model.forward_backward(&batch, false, 1.0);
    assert!((first - (config.vocab_size as f64).ln()).abs() < 1.5, "initial loss {first} far from ln(vocab)");
    let (mut m, mut v) = (vec![0.0; model.layout.total], vec![0.0; model.layout.total]);
    use super::backend::Backend;
    for step in 1..=30 {
        model.zero_grads();
        model.forward_backward(&batch, true, 1.0);
        let len = model.layout.total;
        let backend = CpuBackend;
        backend.adamw(&mut model.params, &model.grads, &mut m, &mut v, len, 3e-3, 0.9, 0.95, 1e-8, 0.01, 1.0, step);
        model.refresh_blocks();
    }
    let last = model.forward_backward(&batch, false, 1.0);
    assert!(last < first - 1.0, "loss {first} -> {last}");
}

#[test]
fn next_token_logits_give_the_training_loss_and_ignore_later_tokens() {
    let config = tiny();
    let mut model = Model::new(CpuBackend, config.clone(), 11);
    let window = windows(&config, 1, 5);
    let t = config.seq_len;
    let loss = model.forward_backward(&window, false, 1.0);
    // Mean cross-entropy of the next-token logits at every position = the loss of the training forward pass.
    let mut total = 0.0;
    for p in 0..t {
        let logits = model.next_token_logits(&window[..=p]);
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
        // The torus output already gives log P(v) (over the K^3 grid, a little more than the V tokens).
        let log_sum = if config.torus_head { 0.0 } else { logits.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max };
        total += log_sum - logits[window[p + 1] as usize] as f64;
    }
    assert!((total / t as f64 - loss).abs() < 1e-4, "next-token logits {} vs loss {loss}", total / t as f64);
    // A context longer than seq_len uses its last seq_len tokens.
    let longer: Vec<u32> = [3, 9].iter().copied().chain(window[..t].iter().copied()).collect();
    assert_eq!(model.next_token_logits(&longer), model.next_token_logits(&window[..t]));
}

#[test]
fn sampling_is_greedy_at_temperature_zero_and_respects_top_k() {
    use super::generate::{apply_repetition_penalty, sample, SamplingSettings};
    use rand::{rngs::StdRng, SeedableRng};
    let logits = [0.1, 2.0, 1.9, -1.0, 0.5];
    let mut rng = StdRng::seed_from_u64(1);
    let greedy = SamplingSettings { temperature: 0.0, ..SamplingSettings::default() };
    assert_eq!(sample(&logits, &greedy, &mut rng), 1);
    let top2 = SamplingSettings { temperature: 1.0, top_k: 2, ..SamplingSettings::default() };
    let mut counts = [0; 5];
    for _ in 0..2000 {
        counts[sample(&logits, &top2, &mut rng) as usize] += 1;
    }
    assert_eq!(counts[0] + counts[3] + counts[4], 0, "sampled outside the top 2: {counts:?}");
    assert!(counts[1] > 800 && counts[2] > 800, "{counts:?}");
    let mut penalized = logits;
    apply_repetition_penalty(&mut penalized, &[1, 3], 2.0);
    assert_eq!(penalized, [0.1, 1.0, 1.9, -2.0, 0.5]);
}

#[test]
fn generation_stops_at_eos_and_is_reproducible_with_a_seed() {
    use super::generate::{generate, SamplingSettings};
    let config = tiny();
    let mut model = Model::new(CpuBackend, config.clone(), 3);
    let settings = SamplingSettings { seed: 42, ..SamplingSettings::default() };
    let mut seen = Vec::new();
    let first = generate(&mut model, &[1, 2, 3], 20, None, &settings, |id| seen.push(id));
    assert_eq!(first.len(), 20);
    assert_eq!(seen, first);
    assert_eq!(generate(&mut model, &[1, 2, 3], 20, None, &settings, |_| {}), first);
    let eos = first[5];
    let stopped = generate(&mut model, &[1, 2, 3], 20, Some(eos), &settings, |_| {});
    assert!(!stopped.contains(&eos) && stopped.len() <= 5, "{stopped:?}");
}

#[test]
fn masked_loss_counts_only_the_targets_and_its_gradient_matches_finite_differences() {
    use super::backend::{Backend, IGNORE_TARGET};
    let config = tiny();
    let t = config.seq_len;
    let mut model = Model::new(CpuBackend, config.clone(), 13);
    let window = windows(&config, 2, 9);
    let inputs: Vec<u32> = window.chunks(t + 1).flat_map(|w| w[..t].to_vec()).collect();
    let all: Vec<u32> = window.chunks(t + 1).flat_map(|w| w[1..].to_vec()).collect();
    // Without ignored targets the masked loss is the ordinary loss.
    let plain = model.forward_backward(&window, false, 1.0);
    assert!((model.forward_backward_targets(&inputs, &all, false, 1.0) - plain).abs() < 1e-9);
    // Only positions 5..8 of the first sequence and 2 of the second count.
    let mut targets = vec![IGNORE_TARGET; 2 * t];
    for i in [5, 6, 7, t + 2] {
        targets[i] = all[i];
    }
    let loss = model.forward_backward_targets(&inputs, &targets, false, 1.0);
    let mut expected = 0.0;
    for i in [5, 6, 7, t + 2] {
        let (s, p) = (i / t, i % t);
        let logits = model.next_token_logits(&window[s * (t + 1)..s * (t + 1) + p + 1]);
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
        let log_sum = logits.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max;
        expected += log_sum - logits[all[i] as usize] as f64;
    }
    assert!((loss - expected / 4.0).abs() < 1e-4, "masked loss {loss} vs {}", expected / 4.0);
    assert_eq!(model.forward_backward_targets(&inputs, &vec![IGNORE_TARGET; 2 * t], true, 1.0), 0.0);
    // Gradient of the masked loss against central differences for a few parameters.
    model.zero_grads();
    model.forward_backward_targets(&inputs, &targets, true, 1.0);
    let grads = CpuBackend.download(&model.grads);
    let params = CpuBackend.download(&model.params);
    let h = 1e-2f32;
    let mut checked = 0;
    for &i in &[3usize, 777, 1500, 2600, model.layout.total - 5] {
        let eval = |delta: f32| {
            let mut p = params.clone();
            p[i] += delta;
            let mut m = Model::from_parameters(CpuBackend, config.clone(), &p);
            m.forward_backward_targets(&inputs, &targets, false, 1.0)
        };
        let numeric = (eval(h) - eval(-h)) / (2.0 * h as f64);
        let analytic = grads[i] as f64;
        if numeric.abs().max(analytic.abs()) > 1e-3 {
            checked += 1;
            assert!((numeric - analytic).abs() <= 0.05 * numeric.abs().max(analytic.abs()) + 1e-4, "parameter {i}: numeric {numeric} vs analytic {analytic}");
        }
    }
    assert!(checked >= 2, "too few parameters with a visible gradient");
}

#[test]
fn qa_sequences_train_only_the_answer_and_keep_it_in_the_window() {
    use super::backend::IGNORE_TARGET;
    use super::finetune::{evaluation_windows, exact_match_and_f1, sequence, training_sequences, EncodedQa};
    use rand::{rngs::StdRng, SeedableRng};
    let (inputs, targets) = sequence(&[1, 2], &[10, 11, 12], &[3, 4], &[20, 21], 99, 12);
    assert_eq!(inputs, vec![1, 2, 10, 11, 12, 3, 4, 20, 21, 99, 99, 99]);
    let i = IGNORE_TARGET;
    assert_eq!(targets, vec![i, i, i, i, i, i, 20, 21, 99, i, i, i]);
    // A long context: the answer (tokens 300..303) is always inside the window.
    let e = EncodedQa { prefix: vec![1; 10], suffix: vec![2; 10], context: (1000..1500).collect(), answer_span: (300, 303), answer: vec![7, 8, 9] };
    let mut rng = StdRng::seed_from_u64(1);
    let (mut negatives, mut positives) = (0, 0);
    for _ in 0..50 {
        for (inputs, targets) in training_sequences(&e, 99, 128, &mut rng) {
            let answer: Vec<u32> = targets.iter().copied().filter(|&t| t != IGNORE_TARGET).collect();
            if answer == vec![99] {
                negatives += 1;
                assert!(!(300..303).any(|t| inputs.contains(&(1000 + t))), "negative window contains the answer");
            } else {
                positives += 1;
                assert_eq!(answer, vec![7, 8, 9, 99]);
                assert!((300..303).all(|t| inputs.contains(&(1000 + t))), "answer not in the window");
            }
        }
    }
    assert_eq!(positives, 50);
    assert!(negatives > 10, "{negatives} negative windows");
    let w = evaluation_windows(500, 100);
    assert_eq!(w.first(), Some(&(0, 100)));
    assert_eq!(w.last().unwrap().1, 500);
    assert!(w.windows(2).all(|p| p[1].0 < p[0].1), "windows must overlap");
    assert_eq!(exact_match_and_f1("Der Rhein.", "der rhein"), (1.0, 1.0));
    let (em, f1) = exact_match_and_f1("im Jahr 1990", "1990");
    assert_eq!(em, 0.0);
    assert!((f1 - 0.5).abs() < 1e-9);
}

#[test]
fn finetuning_runs_end_to_end_on_a_small_model() {
    use super::finetune::{finetune, FinetuneSettings};
    use super::train::save_checkpoint;
    let dir = std::env::temp_dir().join(format!("engine_finetune_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut paragraphs = Vec::new();
    for i in 0..24 {
        let city = ["Berlin", "Hamburg", "München", "Köln"][i % 4];
        let context = format!("Die Stadt {city} liegt in Deutschland. Im Jahr {} wurde dort ein Museum eröffnet.", 1900 + i);
        let start = context.find(city).unwrap();
        paragraphs.push(serde_json::json!({"context": context, "qas": [{"question": "Welche Stadt liegt in Deutschland?", "answers": [{"text": city, "answer_start": context[..start].chars().count()}]}]}));
    }
    let squad = serde_json::json!({"version": "test", "data": [{"title": "t", "paragraphs": paragraphs}]});
    for name in ["qa_train_001.json", "qa_test_001.json"] {
        std::fs::write(dir.join(name), squad.to_string()).unwrap();
    }
    let config = EngineConfig { vocab_size: 50282, width: 16, layers: 1, heads: 2, ffn_hidden: 16, window: 64, seq_len: 64, ..EngineConfig::default() };
    let base = dir.join("base");
    let model = Model::new(CpuBackend, config, 5);
    save_checkpoint(&model, &base, None, &Default::default()).unwrap();
    let mut settings = FinetuneSettings::new(&dir);
    settings.train_prefix = "qa_train".into();
    settings.test_prefix = "qa_test".into();
    settings.base = base;
    settings.checkpoint = dir.join("qa");
    settings.epochs = 2;
    settings.batch_size = 4;
    settings.micro_batch = 2;
    settings.learning_rate = 3e-3;
    settings.warmup_steps = 2;
    settings.eval_every = 6;
    settings.eval_questions = 4;
    finetune(CpuBackend, &settings).unwrap();
    assert!(dir.join("qa.span").exists(), "span head not saved");
    settings.span = false;
    settings.checkpoint = dir.join("qa_gen");
    finetune(CpuBackend, &settings).unwrap();
    assert!(dir.join("qa_gen.params").exists());
    let state: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("qa.state.json")).unwrap()).unwrap();
    assert!(state["best_val_loss"].as_f64().is_some_and(|l| l.is_finite()), "{state}");
    assert!(dir.join("qa.params").exists());
    std::fs::remove_dir_all(&dir).ok();
}

/// Loss and gradient of `config` against central differences (f64 accumulation of the CPU backend in f32: h = 1e-2),
/// checking parameters in every segment kind; plus the next-token logits against the training loss.
fn check_architecture(config: EngineConfig) {
    use super::backend::Backend;
    let mut model = Model::new(CpuBackend, config.clone(), 21);
    // The selective gates (Wsel = 0) and QK scales (c = 1) start at special values: move them away from those.
    let mut start = CpuBackend.download(&model.params);
    for segment in model.layout.segments.iter().filter(|s| s.name.contains("wsel") || s.name.contains("qk_scale") || s.name.contains("phi_") || s.name.contains("pyramid_corr") || (s.name.contains("bayes.decay") && config.bayes_variant != super::model::BayesVariant::Sum)) {
        for (k, p) in start[segment.offset..segment.offset + segment.len()].iter_mut().enumerate() {
            *p += ((k * 7 + 3) % 13) as f32 / 13.0 - 0.5;
        }
    }
    model = Model::from_parameters(CpuBackend, config.clone(), &start);
    let window = windows(&config, 2, 17);
    let t = config.seq_len;
    let loss = model.forward_backward(&window, false, 1.0);
    let mut total = 0.0;
    for p in 0..t {
        let logits = model.next_token_logits(&window[..=p]);
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
        // The torus output already gives log P(v) (over the K^3 grid, a little more than the V tokens).
        let log_sum = if config.torus_head { 0.0 } else { logits.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max };
        total += log_sum - logits[window[p + 1] as usize] as f64;
    }
    // Only the first sequence was walked: compare with its own loss.
    let first = model.forward_backward(&window[..t + 1], false, 1.0);
    assert!((total / t as f64 - first).abs() < 1e-4, "{config:?}: next-token logits {} vs loss {first}", total / t as f64);
    assert!(loss.is_finite());
    model.zero_grads();
    model.forward_backward(&window, true, 1.0);
    let grads = CpuBackend.download(&model.grads);
    let params = CpuBackend.download(&model.params);
    let mut checked = 0;
    for segment in &model.layout.segments {
        // Small step: 1e-2 already crosses kinks of the loss (leaky ReLU, window edges) for some parameters.
        let h = 1e-3f32;
        // Two parameters of every segment (first and middle).
        for i in [segment.offset, segment.offset + segment.len() / 2] {
            let eval = |delta: f32| {
                let mut p = params.clone();
                p[i] += delta;
                Model::from_parameters(CpuBackend, config.clone(), &p).forward_backward(&window, false, 1.0)
            };
            let numeric = (eval(h) - eval(-h)) / (2.0 * h as f64);
            let half = (eval(h / 2.0) - eval(-h / 2.0)) / (h as f64);
            let analytic = grads[i] as f64;
            let scale = numeric.abs().max(analytic.abs());
            // The RM residual is discontinuous (its leaky ReLU switches both parts on the sign of the real part):
            // a step across such a jump shows as two central differences that disagree; skip those.
            let jump = (numeric - half).abs() > 0.1 * numeric.abs().max(half.abs()) + 1e-3;
            if jump {
                assert!(!config.standard_residual, "{config:?}: {} [{i}]: the loss jumps ({numeric} vs {half})", segment.name);
            } else if scale > 2e-3 {
                checked += 1;
                assert!((numeric - analytic).abs() <= 0.05 * scale + 2e-4, "{config:?}: {} [{i}]: numeric {numeric} vs analytic {analytic}", segment.name);
            }
        }
    }
    assert!(checked >= 10, "{config:?}: only {checked} parameters with a visible gradient");
}

#[test]
fn every_architecture_variant_has_exact_gradients() {
    for complex_values in [false, true] {
        for standard_residual in [false, true] {
            for (window, standard_rope) in [(3, false), (8, true)] {
                check_architecture(EngineConfig { window, complex_values, standard_residual, standard_rope, ..tiny() });
            }
        }
    }
    // Hermitian scores and the attention output projection (on the new architecture).
    for (hermitian_scores, attention_output) in [(true, false), (false, true), (true, true)] {
        check_architecture(EngineConfig { window: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores, attention_output, ..tiny() });
    }
    // RMS norm, scaled initialization and the tied head (on herm-wo), each and together.
    let herm_wo = EngineConfig { window: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, ..tiny() };
    for (rms_norm, scaled_init, tied_head) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        check_architecture(EngineConfig { rms_norm, scaled_init, tied_head, ..herm_wo.clone() });
    }
    // The wavelet mixer, hybrid (layer 1 without attention) and parallel.
    for wavelet_mixer in [super::model::WaveletMixer::Hybrid, super::model::WaveletMixer::Parallel] {
        check_architecture(EngineConfig { wavelet_mixer, ..herm_wo.clone() });
    }
    // The hybrid mixer together with RMS norm, scaled initialization and the tied head (herm-wo-all-wav-hybrid).
    check_architecture(EngineConfig { wavelet_mixer: super::model::WaveletMixer::Hybrid, rms_norm: true, scaled_init: true, tied_head: true, ..herm_wo.clone() });
    // Round 3: QK norm, value phase, selective mixer, two mixers per attention (3 layers: 2 mixers, 1 attention),
    // each and all together on herm-wo-all.
    let all = EngineConfig { rms_norm: true, scaled_init: true, tied_head: true, ..herm_wo.clone() };
    check_architecture(EngineConfig { qk_norm: true, ..herm_wo.clone() });
    check_architecture(EngineConfig { value_phase: true, ..herm_wo.clone() });
    check_architecture(EngineConfig { wavelet_mixer: super::model::WaveletMixer::Hybrid, selective_mixer: true, ..all.clone() });
    check_architecture(EngineConfig { wavelet_mixer: super::model::WaveletMixer::Hybrid2, layers: 3, ..all.clone() });
    check_architecture(EngineConfig { wavelet_mixer: super::model::WaveletMixer::Hybrid2, layers: 3, qk_norm: true, value_phase: true, selective_mixer: true, ..all.clone() });
    // Round 5: Bayes recurrence (hybrid, two attention layers of four, no attention) and the factorized output.
    use super::model::BayesLayers;
    check_architecture(EngineConfig { bayes_layers: BayesLayers::Hybrid, ..all.clone() });
    check_architecture(EngineConfig { bayes_layers: BayesLayers::TwoAttention, layers: 4, factorized_head: true, ..all.clone() });
    check_architecture(EngineConfig { bayes_layers: BayesLayers::NoAttention, factorized_head: true, ..all.clone() });
    check_architecture(EngineConfig { factorized_head: true, ..all.clone() });
    check_architecture(EngineConfig { torus_head: true, tied_head: true, ..all.clone() });
    check_architecture(EngineConfig { torus_head: true, tied_head: false, pyramid_blocks: 2, window: 4, bayes_layers: BayesLayers::Triple, bayes_delta: true, layers: 3, ..all.clone() });
    check_architecture(EngineConfig { torus_head: true, torus_frequent: 12, torus_first_scale: 3, tied_head: false, pyramid_blocks: 2, window: 4, bayes_layers: BayesLayers::Triple, bayes_delta: true, layers: 3, ..all.clone() });
    // The real control model (window 3 and full).
    for window in [3, 8] {
        check_architecture(real_tiny(window));
    }
}

#[test]
fn band_attention_equals_the_dense_window_attention() {
    use super::backend::Backend;
    use super::model::BayesLayers;
    let all = EngineConfig { complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    // Window 4: seq 16 (4 chunks), seq 10 (a short last chunk), seq 6 (fewer than 2 chunks of keys); with Bayes.
    for (seq_len, window, layers, bayes_layers) in [(16, 4, 2, BayesLayers::None), (10, 4, 2, BayesLayers::None), (6, 4, 2, BayesLayers::None), (12, 3, 3, BayesLayers::Triple)] {
        let band = EngineConfig { seq_len, window, layers, bayes_layers, ..all.clone() };
        assert_eq!(band.band_chunk(), Some(window));
        let dense = EngineConfig { dense_attention: true, ..band.clone() };
        let window_ids = windows(&band, 2, 5);
        let mut a = Model::new(CpuBackend, band.clone(), 3);
        let mut b = Model::from_parameters(CpuBackend, dense, &CpuBackend.download(&a.params));
        a.zero_grads();
        b.zero_grads();
        let (la, lb) = (a.forward_backward(&window_ids, true, 1.0), b.forward_backward(&window_ids, true, 1.0));
        assert!((la - lb).abs() < 1e-5, "seq {seq_len}: band loss {la} vs dense {lb}");
        let (ga, gb) = (CpuBackend.download(&a.grads), CpuBackend.download(&b.grads));
        let max = gb.iter().fold(0.0f32, |m, g| m.max(g.abs()));
        let diff = ga.iter().zip(&gb).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(diff <= 1e-4 * max.max(1e-3), "seq {seq_len}: gradients differ by {diff} (max {max})");
        // Generation (shorter contexts, other chunk shapes) gives the same logits.
        for p in [2, 5, seq_len - 1] {
            let (x, y) = (a.next_token_logits(&window_ids[..=p]), b.next_token_logits(&window_ids[..=p]));
            assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-4), "seq {seq_len}, context {p}: logits differ");
        }
    }
    check_architecture(EngineConfig { seq_len: 10, window: 4, bayes_layers: BayesLayers::Triple, layers: 3, ..all });
}

#[test]
fn recomputing_the_ffn_gives_the_same_loss_and_gradients() {
    use super::backend::Backend;
    use super::model::BayesLayers;
    let config = EngineConfig { complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, seq_len: 12, window: 4, layers: 3, bayes_layers: BayesLayers::Triple, ..tiny() };
    let ids = windows(&config, 2, 9);
    let mut a = Model::new(CpuBackend, config.clone(), 4);
    let mut b = Model::from_parameters(CpuBackend, config, &CpuBackend.download(&a.params));
    b.recompute_ffn = true;
    let (la, lb) = (a.forward_backward(&ids, true, 1.0), b.forward_backward(&ids, true, 1.0));
    assert_eq!(la, lb);
    assert_eq!(CpuBackend.download(&a.grads), CpuBackend.download(&b.grads));
}

#[test]
fn old_checkpoint_configs_load_as_the_rm_architecture() {
    let old = r#"{"vocab_size": 50282, "width": 256, "layers": 12, "heads": 4, "ffn_hidden": 1024, "window": 256, "seq_len": 512}"#;
    let config: EngineConfig = serde_json::from_str(old).unwrap();
    assert_eq!(config, EngineConfig::rm());
    assert!(config.tokenizer.is_empty() && !serde_json::to_string(&config).unwrap().contains("tokenizer"));
    let german = EngineConfig { tokenizer: "src/neural_networks/tokenizers/german_bpe_32k.json".into(), vocab_size: 32000, ..EngineConfig::default() };
    assert_eq!(serde_json::from_str::<EngineConfig>(&serde_json::to_string(&german).unwrap()).unwrap(), german);
    assert!(Layout::new(&config).final_norm.is_none());
    for name in ["rm", "rm-pos", "complex-v", "new", "herm", "wo", "herm-wo", "herm-wo-init", "herm-wo-rms", "herm-wo-tied", "herm-wo-all", "herm-wo-wav-hybrid", "herm-wo-wav-parallel", "herm-wo-all-wav-hybrid", "herm-wo-all-wav-hybrid-qknorm", "herm-wo-all-wav-hybrid-vphase", "herm-wo-all-wav-hybrid-selective", "herm-wo-all-wav-hybrid2", "herm-wo-all-wav-hybrid2-qk-sel", "herm-wo-all-wav-hybrid-hh", "bayes-hybrid", "bayes-2attn", "bayes-noattn", "bayes-triple", "bayes-triple-local", "bayes-triple-delta", "bayes-triple-pyramid", "bayes-triple-pyramid-delta", "bayes-triple-pyramid-delta-torus", "bayes-triple-pyramid-delta-torus2", "bayes-triple-torus2", "bayes-triple-pyramid512", "real"] {
        assert_eq!(EngineConfig::preset(name).unwrap().seq_len, 512);
    }
    // The real control model has about the parameters of the complex one.
    let (complex_total, complex_layers) = Layout::new(&EngineConfig::default()).parameter_counts();
    let (real_total, real_layers) = Layout::new(&EngineConfig::preset("real").unwrap()).parameter_counts();
    assert!((real_total as f64 / complex_total as f64 - 1.0).abs() < 0.1, "{real_total} vs {complex_total}");
    assert!((real_layers as f64 / complex_layers as f64 - 1.0).abs() < 0.2, "{real_layers} vs {complex_layers}");
    assert_eq!(EngineConfig::preset("new"), Some(EngineConfig::default()));
    let new = EngineConfig::default();
    assert!(new.complex_values && new.standard_residual && new.standard_rope && new.window >= new.seq_len);
}

#[test]
fn backward_hidden_gives_the_gradient_of_a_function_of_the_hidden_states() {
    use super::backend::Backend;
    for config in [tiny(), EngineConfig { window: 8, ..EngineConfig { complex_values: true, standard_residual: true, standard_rope: true, ..tiny() } }, real_tiny(8)] {
        let t = config.seq_len;
        let mut model = Model::new(CpuBackend, config.clone(), 4);
        let inputs: Vec<u32> = windows(&config, 2, 3).chunks(t + 1).flat_map(|w| w[..t].to_vec()).collect();
        let hidden = model.forward_hidden(&inputs);
        // L = sum hidden * r for a fixed r.
        let r: Vec<f32> = (0..hidden.len()).map(|i| ((i * 7919 % 101) as f32 / 101.0) - 0.5).collect();
        model.zero_grads();
        model.backward_hidden(&inputs, &r);
        let grads = CpuBackend.download(&model.grads);
        let params = CpuBackend.download(&model.params);
        let lossf = |p: &[f32]| -> f64 { Model::from_parameters(CpuBackend, config.clone(), p).forward_hidden(&inputs).iter().zip(&r).map(|(h, r)| (*h as f64) * (*r as f64)).sum() };
        let mut checked = 0;
        for segment in &model.layout.segments {
            let i = segment.offset + segment.len() / 3;
            let h = 1e-3f32;
            let (mut a, mut b) = (params.clone(), params.clone());
            a[i] += h;
            b[i] -= h;
            let numeric = (lossf(&a) - lossf(&b)) / (2.0 * h as f64);
            let (mut a2, mut b2) = (params.clone(), params.clone());
            a2[i] += h / 2.0;
            b2[i] -= h / 2.0;
            let half = (lossf(&a2) - lossf(&b2)) / h as f64;
            // The sum over all hidden values in f32 carries rounding noise of ~1e-3 in these differences.
            if (numeric - half).abs() > 0.1 * numeric.abs().max(half.abs()) + 1e-2 {
                assert!(!config.standard_residual, "{}: jump ({numeric} vs {half})", segment.name);
                continue;
            }
            let analytic = grads[i] as f64;
            let scale = numeric.abs().max(analytic.abs());
            if scale > 2e-2 {
                checked += 1;
                assert!((numeric - analytic).abs() <= 0.05 * scale + 5e-3, "{config:?}: {} [{i}]: numeric {numeric} vs analytic {analytic}", segment.name);
            }
        }
        assert!(checked >= 6, "only {checked} checked");
    }
}

#[test]
fn span_loss_gradients_and_sequences() {
    use super::span_qa::{best_span, span_loss, span_sequence, span_training_sequences, SpanHead};
    use super::finetune::EncodedQa;
    use rand::{rngs::StdRng, SeedableRng};
    // Sequence layout: prefix, window, padding; the answer positions are shifted by the prefix.
    let s = span_sequence(&[1, 2, 3], &[10, 11, 12, 13], Some((1, 2)), 0, 10);
    assert_eq!(s.inputs, vec![1, 2, 3, 10, 11, 12, 13, 0, 0, 0]);
    assert_eq!((s.context, s.start, s.end), ((3, 7), 4, 5));
    let none = span_sequence(&[1, 2, 3], &[10, 11], None, 0, 10);
    assert_eq!((none.start, none.end), (0, 0));
    // Long context: the answer span (300..303) always inside the window, at the right positions.
    let e = EncodedQa { prefix: vec![1; 10], suffix: vec![], context: (1000..1600).collect(), answer_span: (300, 303), answer: vec![] };
    let mut rng = StdRng::seed_from_u64(2);
    let (mut pos, mut neg) = (0, 0);
    for _ in 0..40 {
        for seq in span_training_sequences(&e, 0, 128, &mut rng) {
            if seq.start == 0 {
                neg += 1;
                assert!(!seq.inputs.contains(&1300));
            } else {
                pos += 1;
                assert_eq!((seq.inputs[seq.start], seq.inputs[seq.end]), (1300, 1302));
            }
        }
    }
    assert_eq!(pos, 40);
    assert!(neg > 5);
    // Loss gradient with respect to the hidden states and the head against central differences.
    let (f, t) = (6usize, 10usize);
    let head = SpanHead::new(f, 9);
    let seqs = [span_sequence(&[1, 2], &[5, 6, 7, 8], Some((0, 2)), 0, t), span_sequence(&[1, 2], &[5, 6, 7], None, 0, t)];
    let refs: Vec<_> = seqs.iter().collect();
    let hidden: Vec<f32> = (0..2 * t * f).map(|i| (((i * 37) % 23) as f32 / 23.0) - 0.5).collect();
    let mut hg = vec![0.0f32; head.params.len()];
    let (_, dh) = span_loss(&head, &hidden, &refs, t, 1.0, Some(&mut hg));
    let loss = |h: &[f32], hd: &SpanHead| span_loss(hd, h, &refs, t, 1.0, None).0;
    for i in [0, 13, 2 * f + 1, (t + 3) * f + 2] {
        let (mut a, mut b) = (hidden.clone(), hidden.clone());
        a[i] += 1e-3;
        b[i] -= 1e-3;
        let numeric = (loss(&a, &head) - loss(&b, &head)) / 2e-3;
        assert!((numeric - dh[i] as f64).abs() < 1e-3, "hidden [{i}]: {numeric} vs {}", dh[i]);
    }
    for i in 0..head.params.len() {
        let (mut a, mut b) = (head.clone(), head.clone());
        a.params[i] += 1e-3;
        b.params[i] -= 1e-3;
        let numeric = (loss(&hidden, &a) - loss(&hidden, &b)) / 2e-3;
        assert!((numeric - hg[i] as f64).abs() < 1e-3, "head [{i}]: {numeric} vs {}", hg[i]);
    }
    // Best span: highest start + end with start <= end within the context.
    let starts = [9.0, 0.0, 3.0, 0.0, 1.0];
    let ends = [9.0, 0.0, 0.0, 2.0, 0.0];
    assert_eq!(best_span(&starts, &ends, (1, 5), 10), Some((5.0, 2, 3)));
    assert_eq!(best_span(&starts, &ends, (1, 5), 1), Some((3.0, 2, 2)));
}

#[test]
fn wavelet_mixer_taps_of_every_reachable_scale_have_exact_gradients() {
    use super::backend::Backend;
    use super::model::{WaveletMixer, WAVELET_TAPS};
    let config = EngineConfig { vocab_size: 40, width: 16, layers: 1, heads: 2, ffn_hidden: 12, window: 32, seq_len: 32, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, wavelet_mixer: WaveletMixer::Parallel, ..tiny() };
    let mut model = Model::new(CpuBackend, config.clone(), 8);
    let window = windows(&config, 2, 5);
    model.zero_grads();
    model.forward_backward(&window, true, 1.0);
    let grads = CpuBackend.download(&model.grads);
    let params = CpuBackend.download(&model.params);
    let m = model.layout.layers[0].mixer.unwrap();
    let w = config.width;
    let mut checked = 0;
    // Taps with lags 0 .. 28 (scales 0 to 2 fully, 3 partly) of channels 0 and 7, real and imaginary part.
    for (s, k) in [(0, 0), (0, 5), (1, 3), (2, 7), (3, 2)] {
        assert!(k << s < config.seq_len);
        for j in [0, 7] {
            for base in [m.taps_re, m.taps_im] {
                let i = base + (s * WAVELET_TAPS + k) * w + j;
                let h = 1e-3f32;
                let loss = |d: f32| {
                    let mut p = params.clone();
                    p[i] += d;
                    Model::from_parameters(CpuBackend, config.clone(), &p).forward_backward(&window, false, 1.0)
                };
                let numeric = (loss(h) - loss(-h)) / (2.0 * h as f64);
                let analytic = grads[i] as f64;
                let scale = numeric.abs().max(analytic.abs());
                if scale > 1e-3 {
                    checked += 1;
                    assert!((numeric - analytic).abs() <= 0.05 * scale + 2e-4, "tap s{s} k{k} j{j}: numeric {numeric} vs analytic {analytic}");
                }
            }
        }
    }
    assert!(checked >= 12, "only {checked} taps with a visible gradient");
}

#[test]
fn wavelet_conv_is_causal_and_matches_a_direct_sum() {
    use super::backend::Backend;
    // One channel (w = 1), v = 1 + 0i at a single position p: z[t] = c[s, k] for t - k 2^s = p, else 0; never before p.
    let (rows, seq_len, scales, taps) = (40, 20, 3, 4);
    let mut params = vec![0.0f32; 2 * scales * taps];
    for i in 0..scales * taps {
        params[i] = (i + 1) as f32;
        params[scales * taps + i] = -0.5 * i as f32;
    }
    let p = 23usize; // second sequence, position 3
    let mut v = vec![0.0f32; rows * 2];
    v[p * 2] = 1.0;
    let mut z = vec![0.0f32; rows * 2];
    CpuBackend.wavelet_conv(&v, 2, 0, 1, rows, seq_len, 1, &params, 0, scales * taps, scales, taps, None, &mut z);
    for r in 0..rows {
        let mut expected = (0.0f32, 0.0f32);
        for s in 0..scales {
            for k in 0..taps {
                if r / seq_len == p / seq_len && r >= p && r - p == k << s {
                    expected.0 += params[s * taps + k];
                    expected.1 += params[scales * taps + s * taps + k];
                }
            }
        }
        assert_eq!((z[r * 2], z[r * 2 + 1]), expected, "row {r}");
    }
    // Selective: scale s weighted by 2 sigmoid(a[r, s]) of its output row.
    let a: Vec<f32> = (0..rows * scales).map(|i| ((i * 7) % 11) as f32 / 5.0 - 1.0).collect();
    CpuBackend.wavelet_conv(&v, 2, 0, 1, rows, seq_len, 1, &params, 0, scales * taps, scales, taps, Some((&a, scales)), &mut z);
    for r in 0..rows {
        let mut expected = (0.0f32, 0.0f32);
        for s in 0..scales {
            let g = 2.0 / (1.0 + (-a[r * scales + s]).exp());
            for k in 0..taps {
                if r / seq_len == p / seq_len && r >= p && r - p == k << s {
                    expected.0 += g * params[s * taps + k];
                    expected.1 += g * params[scales * taps + s * taps + k];
                }
            }
        }
        assert!((z[r * 2] - expected.0).abs() < 1e-5 && (z[r * 2 + 1] - expected.1).abs() < 1e-5, "selective row {r}: {:?} vs {expected:?}", (z[r * 2], z[r * 2 + 1]));
    }
}

/// Finite differences (step h; the variants checked here are smooth) for the given entries (segment name, index in
/// the segment) of a model with parameters perturbed like in `check_architecture`.
fn check_entries(config: &EngineConfig, entries: &[(String, usize)], h: f32) -> usize {
    check_entries_of(config, entries, h, false)
}

/// `check_entries` of the language-model loss, or (`distill`) of the distillation loss.
fn check_entries_of(config: &EngineConfig, entries: &[(String, usize)], h: f32, distill: bool) -> usize {
    use super::backend::Backend;
    let model = Model::new(CpuBackend, config.clone(), 5);
    let mut params = CpuBackend.download(&model.params);
    for segment in model.layout.segments.iter().filter(|s| s.name.contains("wsel") || s.name.contains("qk_scale") || s.name.contains("phi_") || s.name.contains("pyramid_corr")) {
        for (k, p) in params[segment.offset..segment.offset + segment.len()].iter_mut().enumerate() {
            *p += ((k * 7 + 3) % 13) as f32 / 13.0 - 0.5;
        }
    }
    let window = windows(config, 2, 11);
    let mut model = Model::from_parameters(CpuBackend, config.clone(), &params);
    model.distill = distill;
    model.zero_grads();
    model.forward_backward(&window, true, 1.0);
    let grads = CpuBackend.download(&model.grads);
    let mut checked = 0;
    for (name, k) in entries {
        let segment = model.layout.segment(name).unwrap_or_else(|| panic!("no segment {name}"));
        let i = segment.offset + k;
        let loss = |d: f32| {
            let mut p = params.clone();
            p[i] += d;
            let mut m = Model::from_parameters(CpuBackend, config.clone(), &p);
            m.distill = distill;
            m.forward_backward(&window, false, 1.0)
        };
        let numeric = (loss(h) - loss(-h)) / (2.0 * h as f64);
        let analytic = grads[i] as f64;
        let scale = numeric.abs().max(analytic.abs());
        if scale > 3e-4 {
            checked += 1;
            assert!((numeric - analytic).abs() <= 0.05 * scale + 3e-5, "{name} [{k}]: numeric {numeric} vs analytic {analytic}");
        }
    }
    checked
}

#[test]
fn round3_parameters_have_exact_gradients() {
    use super::model::{WaveletMixer, WAVELET_SCALES};
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    let w = base.width;
    // Value phase: V columns (2w .. 3w) of Wqkv, real and imaginary weights, several rows and channels of both heads.
    let config = EngineConfig { value_phase: true, ..base.clone() };
    let entries: Vec<(String, usize)> = ["re", "im"].iter().flat_map(|part| [(0, 0), (3, 5), (9, 8), (15, 15)].map(|(row, j)| (format!("layer0.attention.wqkv.{part}"), row * 3 * w + 2 * w + j))).collect();
    assert!(check_entries(&config, &entries, 1e-2) >= 6);
    // QK norm: every complex scale of both heads, and Q / K columns of Wqkv.
    let config = EngineConfig { qk_norm: true, ..base.clone() };
    let mut entries: Vec<(String, usize)> = (0..4).map(|k| ("layer0.attention.qk_scale".to_string(), k)).collect();
    entries.extend([(1, 2), (7, 9), (12, w + 3), (4, w + 14)].map(|(row, col)| ("layer0.attention.wqkv.re".to_string(), row * 3 * w + col)));
    assert!(check_entries(&config, &entries, 1e-2) >= 6);
    // Selective mixer (layer 1 of hybrid): Wsel of every scale, and taps.
    let config = EngineConfig { wavelet_mixer: WaveletMixer::Hybrid, selective_mixer: true, ..base.clone() };
    let mut entries: Vec<(String, usize)> = (0..WAVELET_SCALES).flat_map(|s| [("layer1.mixer.wsel.re".to_string(), 3 * WAVELET_SCALES + s), ("layer1.mixer.wsel.im".to_string(), 10 * WAVELET_SCALES + s)]).collect();
    entries.extend([0, 37, 70].map(|k| ("layer1.mixer.taps.re".to_string(), k)));
    assert!(check_entries(&config, &entries, 1e-2) >= 10);
}

#[test]
fn bayes_and_factorized_parameters_have_exact_gradients() {
    use super::model::BayesLayers;
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    let w = base.width;
    // No attention: decay (|λ| logits and angles of both heads), Fourier weights Wθ (q and k columns, re and im),
    // value weights, the readout norm, and the group table of the factorized output.
    let config = EngineConfig { bayes_layers: BayesLayers::NoAttention, factorized_head: true, ..base.clone() };
    let mut entries: Vec<(String, usize)> = [0, 5, 8, 15].iter().flat_map(|&c| [("layer0.bayes.decay".to_string(), c), ("layer0.bayes.decay".to_string(), w + c)]).collect();
    for part in ["re", "im"] {
        entries.extend([(1, 2), (6, 9), (11, w + 4), (14, w + 13)].map(|(row, col)| (format!("layer1.bayes.wtheta.{part}"), row * 2 * w + col)));
        entries.extend([(3, 1), (9, 12)].map(|(row, col)| (format!("layer0.bayes.wvg.{part}"), row * 2 * w + col)));
        entries.extend([0, 17, 33].map(|k| (format!("groups.{part}"), k)));
    }
    entries.extend([1, 18].map(|k| ("layer1.bayes.norm.gamma.im".to_string(), k % w)));
    entries.extend([0, 3, 5].map(|k| ("groups.bias".to_string(), k)));
    assert!(check_entries(&config, &entries, 1e-2) >= 24);

    // Attention, wavelet mixer and Bayes recurrence in turn (layers 0, 1, 2), with a local attention window.
    let config = EngineConfig { layers: 3, window: 5, bayes_layers: BayesLayers::Triple, ..base.clone() };
    let layout = super::model::Layout::new(&config);
    assert!(layout.layers[0].wqkv.is_some() && layout.layers[0].mixer.is_none() && layout.layers[0].bayes.is_none());
    assert!(layout.layers[1].wqkv.is_none() && layout.layers[1].mixer.is_some() && layout.layers[1].bayes.is_none());
    assert!(layout.layers[2].wqkv.is_none() && layout.layers[2].mixer.is_none() && layout.layers[2].bayes.is_some());
    let mut entries: Vec<(String, usize)> = Vec::new();
    for part in ["re", "im"] {
        entries.extend([(2, 1), (9, 20), (13, 37)].map(|(r, c)| (format!("layer0.attention.wqkv.{part}"), r * 3 * w + c)));
        entries.extend([(1, 3), (7, 2 * w - 1)].map(|(r, c)| (format!("layer1.mixer.wvg.{part}"), r * 2 * w + c)));
        entries.extend([3, 40, 90].map(|k| (format!("layer1.mixer.taps.{part}"), k)));
        entries.extend([(1, 2), (6, 9), (11, w + 4)].map(|(row, col)| (format!("layer2.bayes.wtheta.{part}"), row * 2 * w + col)));
    }
    entries.extend([0, 5, 8].map(|c| ("layer2.bayes.decay".to_string(), c)));
    assert!(check_entries(&config, &entries, 1e-2) >= 24);
}

#[test]
fn hedgehog_parameters_have_exact_gradients_and_weights_are_causal_distributions() {
    use super::backend::Backend;
    // Weights: nonnegative, 1 over the window, 0 outside (window 2: j in [i - 2, i]).
    let (groups, t) = (2, 5);
    let mut s: Vec<f32> = (0..groups * t * t).map(|i| ((i * 7) % 11) as f32 / 10.0 + 0.05).collect();
    let mut sums = vec![0.0; groups * t];
    CpuBackend.normalize_window(&mut s, groups, t, 2, 0.0, &mut sums);
    for row in 0..groups * t {
        let i = row % t;
        let r = &s[row * t..(row + 1) * t];
        assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(r.iter().enumerate().all(|(j, v)| (j + 2 >= i && j <= i) || *v == 0.0));
    }
    // Feature map: both halves are distributions.
    let u: Vec<f32> = (0..3 * 2 * 8).map(|i| ((i * 5) % 9) as f32 / 3.0 - 1.0).collect();
    let mut phi = vec![0.0; 3 * 2 * 16];
    CpuBackend.hedgehog_features(&u, 3, 2, 4, &mut phi);
    for half in phi.chunks(8) {
        assert!((half.iter().sum::<f32>() - 1.0).abs() < 1e-5 && half.iter().all(|p| *p > 0.0));
    }
    // Gradients of the feature maps W_h (q and k, re and im) and of Wqkv through them.
    let config = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, hedgehog: true, ..tiny() };
    let hd = config.head_dim();
    let mut entries = Vec::new();
    for part in ["re", "im"] {
        for name in ["phi_q0", "phi_q1", "phi_k0", "phi_k1"] {
            entries.extend([(0, 0), (1, 6), (5, 2), (7, 7)].map(|(r, c)| (format!("layer1.attention.{name}.{part}"), r * hd + c)));
        }
        entries.extend([(2, 1), (9, 20), (13, 37)].map(|(r, c)| (format!("layer0.attention.wqkv.{part}"), r * 3 * 16 + c)));
    }
    assert!(check_entries(&config, &entries, 1e-2) >= 30);
}

#[test]
fn distillation_has_exact_feature_map_gradients_and_touches_nothing_else() {
    use super::backend::Backend;
    // KL divergence: 0 for equal weights, positive otherwise; d_a = -scale p / (a + floor) inside the window.
    let (groups, t) = (1, 3);
    let p = vec![1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.2, 0.3, 0.5];
    let mut d = vec![0.0; 9];
    let same = CpuBackend.attention_distill(&p, &p, groups, t, 8, 1.0, &mut d);
    assert!(same.abs() < 1e-4, "{same}");
    let a = vec![1.0, 0.0, 0.0, 0.9, 0.1, 0.0, 0.6, 0.2, 0.2];
    assert!(CpuBackend.attention_distill(&p, &a, groups, t, 8, 2.0, &mut d) > 0.1);
    assert!((d[3] + 2.0 * 0.5 / (0.9 + super::backend::DISTILL_FLOOR)).abs() < 1e-5 && d[5] == 0.0);

    // Gradients of the distillation loss: exact for W_h of both attention layers, zero for every other parameter.
    let config = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, hedgehog: true, ..tiny() };
    let hd = config.head_dim();
    let mut entries = Vec::new();
    for layer in 0..2 {
        for part in ["re", "im"] {
            for name in ["phi_q0", "phi_q1", "phi_k0", "phi_k1"] {
                entries.extend([(0, 0), (1, 6), (5, 2), (7, 7)].map(|(r, c)| (format!("layer{layer}.attention.{name}.{part}"), r * hd + c)));
            }
        }
    }
    assert!(check_entries_of(&config, &entries, 1e-2, true) >= 40);
    let mut model = Model::new(CpuBackend, config.clone(), 5);
    model.distill = true;
    model.zero_grads();
    let kl = model.forward_backward(&windows(&config, 2, 3), true, 1.0);
    assert!(kl > 0.0 && kl.is_finite());
    // The per-head report averages to the same KL; teacher and student rows are distributions.
    let report = model.distill_report(&windows(&config, 2, 3));
    assert_eq!(report.len(), 2 * 2);
    let mean = report.iter().map(|s| s.kl).sum::<f64>() / report.len() as f64;
    assert!((mean - kl).abs() < 1e-4 * kl.max(1.0), "{mean} vs {kl}");
    assert!(report.iter().all(|s| s.teacher_max > 0.0 && s.teacher_max <= 1.0 + 1e-5 && s.student_entropy >= 0.0 && s.teacher_distance >= 0.0));
    for seg in &model.layout.segments {
        let g = &model.grads[seg.offset..seg.offset + seg.len()];
        assert_eq!(seg.name.contains("phi_"), g.iter().any(|v| *v != 0.0), "{}", seg.name);
    }
}

#[test]
fn torus_output_is_a_distribution_and_uses_the_clustered_coordinates() {
    // Coordinates: the GPT-NeoX table is a bijection onto part of the 37^3 grid; small vocabularies use base-K digits.
    let big = EngineConfig::preset("bayes-triple-pyramid-delta-torus").unwrap();
    assert_eq!(big.torus_k(), 37);
    let mut seen = std::collections::HashSet::new();
    for v in 0..big.vocab_size as u32 {
        let (a, b, c) = big.torus_coordinates(v);
        assert!(a < 37 && b < 37 && c < 37);
        assert!(seen.insert((a, b, c)), "token {v} shares its coordinates");
    }
    let config = EngineConfig { vocab_size: 47, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 8, seq_len: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, tied_head: true, torus_head: true, bayes_layers: super::model::BayesLayers::Hybrid, ..tiny() };
    assert_eq!(config.torus_k(), 4);
    assert_eq!(config.torus_coordinates(46), (2, 3, 2));
    let mut model = Model::new(CpuBackend, config.clone(), 4);
    let logp = model.next_token_logits(&[3, 9, 12]);
    assert_eq!(logp.len(), 47);
    // 47 of the 64 grid places are tokens: the sum is below 1, and the whole grid would sum to 1.
    let total: f64 = logp.iter().map(|l| (*l as f64).exp()).sum();
    assert!(total > 0.3 && total < 1.0, "{total}");
}

#[test]
fn hybrid_torus_output_is_a_distribution_and_uses_the_context_clusters() {
    use super::model::TorusPlace;
    // GPT-NeoX table: 2048 frequent tokens with their own first-factor class, the rest a bijection onto the 37^3 grid.
    let big = EngineConfig::preset("bayes-triple-pyramid-delta-torus2").unwrap();
    assert_eq!(big.torus_k(), 37);
    let (mut frequent, mut places) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for v in 0..big.vocab_size as u32 {
        match big.torus_place(v) {
            TorusPlace::Frequent(i) => assert!(i < 2048 && frequent.insert(i), "token {v}: class {i} twice or too large"),
            TorusPlace::Rare(a, b, c) => assert!(a < 37 && b < 37 && c < 37 && places.insert((a, b, c)), "token {v} shares its place"),
        }
    }
    assert_eq!(frequent.len(), 2048);
    // " der" (GPT-NeoX id 1784) is one of the most frequent tokens in German text.
    assert!(matches!(big.torus_place(1784), TorusPlace::Frequent(_)));
    // Small vocabulary: tokens 0..20 frequent, 27 = 3^3 rare tokens fill the grid exactly, so P sums to 1.
    let config = EngineConfig { vocab_size: 47, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 8, seq_len: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, torus_head: true, torus_frequent: 20, torus_first_scale: 3, bayes_layers: super::model::BayesLayers::Hybrid, ..tiny() };
    assert_eq!(config.torus_k(), 3);
    assert_eq!(config.torus_place(5), TorusPlace::Frequent(5));
    assert_eq!(config.torus_place(46), TorusPlace::Rare(2, 2, 2));
    let mut model = Model::new(CpuBackend, config.clone(), 4);
    let logp = model.next_token_logits(&[3, 9, 12]);
    let total: f64 = logp.iter().map(|l| (*l as f64).exp()).sum();
    assert!((total - 1.0).abs() < 1e-4, "{total}");
}

#[test]
fn factorized_output_is_a_distribution_over_the_whole_vocabulary() {
    // log P(v) from next_token_logits: exp sums to 1 over all V tokens (A groups x B members, last group partial).
    let config = EngineConfig { vocab_size: 47, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 8, seq_len: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, tied_head: true, factorized_head: true, bayes_layers: super::model::BayesLayers::Hybrid, ..tiny() };
    assert_eq!(config.output_groups(), (7, 7));
    let mut model = Model::new(CpuBackend, config.clone(), 4);
    let logp = model.next_token_logits(&[3, 9, 12]);
    assert_eq!(logp.len(), 47);
    let total: f64 = logp.iter().map(|l| (*l as f64).exp()).sum();
    assert!((total - 1.0).abs() < 1e-4, "{total}");
}

#[test]
fn value_phase_round_trips_and_head_norm_normalizes() {
    use super::backend::Backend;
    // phase_rotate(+1) then (-1) is the identity and keeps every |v|.
    let (rows, seq_len, heads, hd) = (12, 6, 2, 4);
    let ld = 3 * heads * hd;
    let x: Vec<f32> = (0..rows * ld).map(|i| ((i * 13) % 17) as f32 / 8.0 - 1.0).collect();
    let mut y = x.clone();
    CpuBackend.phase_rotate(&mut y, ld, 1, 1 + heads * hd, rows, seq_len, heads, hd, 10000.0, 1.0);
    for r in 0..rows {
        for c in 0..heads * hd {
            let (a, b) = (r * ld + 1 + c, r * ld + 1 + heads * hd + c);
            assert!(((x[a].powi(2) + x[b].powi(2)) - (y[a].powi(2) + y[b].powi(2))).abs() < 1e-5);
        }
    }
    assert_eq!(y[0], x[0], "column outside the values changed");
    CpuBackend.phase_rotate(&mut y, ld, 1, 1 + heads * hd, rows, seq_len, heads, hd, 10000.0, -1.0);
    assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    // Relative phase: the product v_s conj(v_t) of rotated values depends only on t - s (here s = 1, t = 4 and 2, 5).
    let one = vec![1.0f32, 0.0];
    let rotated = |p: usize| {
        let mut b = vec![0.0f32; seq_len * 2];
        for r in 0..seq_len {
            b[r * 2..r * 2 + 2].copy_from_slice(&one);
        }
        CpuBackend.phase_rotate(&mut b, 2, 0, 1, seq_len, seq_len, 1, 1, 10000.0, 1.0);
        (b[p * 2], b[p * 2 + 1])
    };
    let prod = |s: usize, t: usize| {
        let (a, b) = (rotated(s), rotated(t));
        (a.0 * b.0 + a.1 * b.1, a.1 * b.0 - a.0 * b.1)
    };
    let (p1, p2) = (prod(1, 4), prod(2, 5));
    assert!((p1.0 - p2.0).abs() < 1e-5 && (p1.1 - p2.1).abs() < 1e-5);
    // Head norm: every head of the output has mean |y|^2 = |c_h|^2.
    let xh: Vec<f32> = (0..rows * heads * 2 * hd).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
    let params = vec![0.5f32, 2.0, 1.0, -1.0]; // c_0 = 0.5 + i, c_1 = 2 - i
    let (mut yh, mut stats) = (vec![0.0f32; xh.len()], vec![0.0f32; rows * heads]);
    CpuBackend.head_norm(&xh, rows, heads, hd, 1e-8, &params, Some(0), &mut yh, &mut stats);
    for b in 0..rows * heads {
        let ms: f32 = yh[b * 2 * hd..(b + 1) * 2 * hd].iter().map(|v| v * v).sum::<f32>() / hd as f32;
        let c2 = if b % heads == 0 { 0.25 + 1.0 } else { 4.0 + 1.0 };
        assert!((ms - c2).abs() < 1e-3 * c2, "head {b}: {ms} vs {c2}");
    }
}

#[test]
fn window_order_takes_every_window_exactly_once_and_differs_per_shard() {
    use super::train::window_order;
    let order = window_order(3, 1000);
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(sorted, (0..1000).collect::<Vec<_>>(), "not a permutation");
    assert_ne!(order, (0..1000).collect::<Vec<_>>(), "not shuffled");
    assert_ne!(order, window_order(4, 1000), "same order for another shard / pass");
    assert_eq!(order, window_order(3, 1000), "not reproducible");
}

#[test]
fn pretrain_learns_saves_and_resumes() {
    use super::train::{load_checkpoint, pretrain, EngineTrainSettings};
    let dir = std::env::temp_dir().join(format!("engine_pretrain_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A learnable stream: token i is followed by token (i + 1) mod vocab.
    let config = tiny();
    let write = |name: &str, n: usize, offset: u16| {
        let bytes: Vec<u8> = (0..n).flat_map(|i| ((i as u16 + offset) % config.vocab_size as u16).to_le_bytes()).collect();
        std::fs::write(dir.join(name), bytes).unwrap();
    };
    write("train_00000.bin", 4000, 0);
    write("val_00000.bin", 600, 3);
    let mut settings = EngineTrainSettings::new(&dir);
    settings.checkpoint = dir.join("model");
    settings.config = config.clone();
    (settings.steps, settings.batch_size, settings.micro_batch, settings.learning_rate) = (60, 4, 2, 3e-3);
    (settings.warmup_steps, settings.eval_every, settings.eval_batches, settings.log_every, settings.max_hours) = (5, 30, 2, 30, None);
    pretrain(CpuBackend, &settings).unwrap();
    let (_, params, adam, state) = load_checkpoint(&settings.checkpoint).unwrap();
    assert_eq!(state.step, 60);
    // 4000 tokens = 444 windows of 9 tokens; 60 steps x 4 windows = 240 of them, each once, still in shard 0.
    assert_eq!((state.shard, state.window), (0, Some(240)));
    assert!(adam.is_some_and(|m| m.len() == 2 * params.len()), "AdamW moments saved");
    let best = state.best_val_loss.unwrap();
    assert!(best < (config.vocab_size as f64).ln() - 1.0, "validation loss {best} did not drop");
    settings.resume = true;
    settings.steps = 30;
    pretrain(CpuBackend, &settings).unwrap();
    let (_, _, _, resumed) = load_checkpoint(&settings.checkpoint).unwrap();
    assert!(resumed.best_val_loss.unwrap() <= best);
    // 30 more steps continue at window 240 of the same shard order: 240 + 120 = 360 <= 444.
    assert_eq!((resumed.shard, resumed.window), (0, Some(360)));

    // A checkpoint of the earlier random sampling (no window position) continues with the next shard.
    let state_file = super::train::file(&settings.checkpoint, ".state.json");
    let mut old: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&state_file).unwrap()).unwrap();
    old.as_object_mut().unwrap().remove("window");
    std::fs::write(&state_file, old.to_string()).unwrap();
    settings.steps = 2;
    pretrain(CpuBackend, &settings).unwrap();
    let (_, _, _, migrated) = load_checkpoint(&settings.checkpoint).unwrap();
    assert_eq!((migrated.shard, migrated.window), (1, Some(8)));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn distillation_keeps_the_teacher_trains_the_feature_maps_and_fine_tunes() {
    use super::train::{file, load_checkpoint, pretrain, EngineTrainSettings};
    let dir = std::env::temp_dir().join(format!("engine_distill_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    let write = |name: &str, n: usize, offset: u16| {
        let bytes: Vec<u8> = (0..n).flat_map(|i| (((i * i / 3) as u16 + offset) % config.vocab_size as u16).to_le_bytes()).collect();
        std::fs::write(dir.join(name), bytes).unwrap();
    };
    write("train_00000.bin", 6000, 0);
    write("val_00000.bin", 900, 3);
    // Teacher: a short softmax run.
    let mut settings = EngineTrainSettings::new(&dir);
    settings.checkpoint = dir.join("teacher");
    settings.config = config.clone();
    settings.distill_from = None;
    (settings.steps, settings.batch_size, settings.micro_batch, settings.learning_rate) = (20, 4, 4, 3e-3);
    (settings.warmup_steps, settings.eval_every, settings.eval_batches, settings.log_every, settings.max_hours) = (5, 10, 2, 10, None);
    pretrain(CpuBackend, &settings).unwrap();
    let (_, teacher, _, teacher_state) = load_checkpoint(&settings.checkpoint).unwrap();

    // Distillation: only the feature maps change, and the KL divergence drops.
    settings.distill_from = Some(dir.join("teacher"));
    settings.checkpoint = dir.join("student");
    (settings.steps, settings.eval_every, settings.learning_rate) = (40, 40, 1e-2);
    let kl_before = {
        let student_config = EngineConfig { hedgehog: true, ..config.clone() };
        let params = super::model::transfer_parameters(&config, &teacher, &student_config, 42).unwrap();
        let mut m = Model::from_parameters(CpuBackend, student_config, &params);
        m.distill = true;
        let val: Vec<u32> = super::train::read_shard(&dir.join("val_00000.bin")).unwrap();
        m.forward_backward(&val[..8 * 17], false, 1.0)
    };
    pretrain(CpuBackend, &settings).unwrap();
    let (student_config, student, adam, state) = load_checkpoint(&settings.checkpoint).unwrap();
    assert!(student_config.hedgehog && adam.is_none());
    assert_eq!((state.step, state.best_val_loss, state.adam_step), (0, None, 0), "the fine-tuning starts as a new run");
    assert!(state.window > teacher_state.window, "the data continue after the teacher's");
    let distilled = std::fs::read_to_string(file(&settings.checkpoint, ".distill.csv")).unwrap();
    let kl_after: f64 = distilled.lines().last().unwrap().split(',').nth(1).unwrap().parse().unwrap();
    assert!(kl_after < kl_before, "KL {kl_before} -> {kl_after}");
    let (old, new) = (super::model::Layout::new(&config), super::model::Layout::new(&student_config));
    for seg in &new.segments {
        let s = &student[seg.offset..seg.offset + seg.len()];
        match old.segment(&seg.name) {
            Some(t) => assert_eq!(s, &teacher[t.offset..t.offset + t.len()], "{} changed", seg.name),
            None => assert!(seg.name.contains("phi_")),
        }
    }

    // Fine-tuning: a normal resumed run of the student (language-model loss, all parameters).
    settings.distill_from = None;
    settings.resume = true;
    (settings.steps, settings.eval_every, settings.learning_rate) = (10, 10, 1e-3);
    pretrain(CpuBackend, &settings).unwrap();
    let (_, tuned, adam, state) = load_checkpoint(&settings.checkpoint).unwrap();
    assert_eq!(state.step, 10);
    assert!(adam.is_some() && state.best_val_loss.is_some());
    assert_ne!(tuned, student);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "candle")]
mod against_candle {
    use super::*;
    use crate::neural_networks::candle_model::model::{Model as CandleModel, ModelConfig};
    use candle_core::{DType, Device, Tensor};

    fn candle_config(c: &EngineConfig) -> ModelConfig {
        ModelConfig { vocab_size: c.vocab_size, width: c.width, layers: c.layers, heads: c.heads, ffn_hidden: c.ffn_hidden, window: c.window, seq_len: c.seq_len }
    }

    /// Values of a candle parameter, read from an engine buffer with the engine layout (`values`) — the mapping
    /// used both for the parameters and for the gradients.
    fn engine_values(name: &str, config: &EngineConfig, layout: &Layout, values: &[f32]) -> Vec<f64> {
        let (w, hd) = (config.width, config.head_dim());
        let get = |seg: &str| {
            let s = layout.segment(seg).unwrap_or_else(|| panic!("no segment {seg}"));
            values[s.offset..s.offset + s.len()].iter().map(|v| *v as f64).collect::<Vec<_>>()
        };
        if let Some(rest) = name.strip_prefix("layer").filter(|r| r.contains(".attention.head")) {
            // layer{l}.attention.head{h}.{w_q|w_k|w_v}.{re|im} or .ctl_{q|k}_{1|2}
            let l: usize = rest[..rest.find('.').unwrap()].parse().unwrap();
            let after = &rest[rest.find(".attention.head").unwrap() + ".attention.head".len()..];
            let h: usize = after[..after.find('.').unwrap()].parse().unwrap();
            let field = &after[after.find('.').unwrap() + 1..];
            if let Some(part) = field.strip_prefix("ctl_") {
                let (which, half) = (&part[..1], &part[2..]);
                let block = get(&format!("layer{l}.attention.ctl_{which}"));
                let start = h * 2 * hd * hd + if half == "1" { 0 } else { hd * hd };
                return block[start..start + hd * hd].to_vec();
            }
            let (proj, comp) = (&field[..3], &field[4..]);
            let column = match proj { "w_q" => 0, "w_k" => w, _ => 2 * w } + h * hd;
            let full = get(&format!("layer{l}.attention.wqkv.{comp}"));
            return (0..w).flat_map(|r| full[r * 3 * w + column..r * 3 * w + column + hd].to_vec()).collect();
        }
        match name {
            "ctl_1" => get("ctl")[..w * w].to_vec(),
            "ctl_2" => get("ctl")[w * w..].to_vec(),
            other => get(other),
        }
    }

    /// Inverse of `engine_values` for the parameters: the engine parameter vector of a candle model.
    fn engine_parameters(model: &CandleModel, config: &EngineConfig, layout: &Layout) -> Vec<f32> {
        let mut params = vec![f32::NAN; layout.total];
        // Every engine float is reached by exactly one candle value: mark the positions through engine_values
        // applied to an index vector.
        let index: Vec<f32> = (0..layout.total).map(|i| i as f32).collect();
        for (name, var) in model.named_vars() {
            let positions = engine_values(&name, config, layout, &index);
            let values = var.as_tensor().flatten_all().unwrap().to_vec1::<f64>().unwrap();
            assert_eq!(positions.len(), values.len(), "{name}");
            for (p, v) in positions.iter().zip(values) {
                params[*p as usize] = v as f32;
            }
        }
        assert!(params.iter().all(|v| !v.is_nan()), "an engine parameter has no candle counterpart");
        params
    }

    #[test]
    fn loss_and_all_gradients_match_candle_autograd() {
        let config = tiny();
        assert!(Layout::new(&config).total < (1 << 24), "f32 indices must be exact");
        let device = Device::Cpu;
        let candle = CandleModel::new(candle_config(&config), DType::F64, &device, 11).unwrap();
        // Non-trivial norms and head bias (the defaults 1 / 0 would hide errors in their gradients).
        let mut s = 99u64;
        let mut random = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                })
                .collect()
        };
        for (name, var) in candle.named_vars() {
            if name.contains("norm.") || name == "head_bias" {
                let n = var.as_tensor().elem_count();
                let base = if name.contains("gamma.re") { 1.0 } else { 0.0 };
                let values: Vec<f64> = random(n).into_iter().map(|v| base + v).collect();
                var.set(&Tensor::from_vec(values, var.as_tensor().shape().clone(), &device).unwrap()).unwrap();
            }
        }
        let layout = Layout::new(&config);
        let params = engine_parameters(&candle, &config, &layout);
        let mut engine = Model::from_parameters(CpuBackend, config.clone(), &params);

        let ids = windows(&config, 3, 5);
        let batch = Tensor::from_vec(ids.clone(), (3, config.seq_len + 1), &device).unwrap();
        let candle_loss = candle.loss(&batch).unwrap();
        let grads = candle_loss.backward().unwrap();
        let candle_loss = candle_loss.to_scalar::<f64>().unwrap();

        engine.zero_grads();
        let engine_loss = engine.forward_backward(&ids, true, 1.0);
        println!("loss: candle {candle_loss:.8}, engine {engine_loss:.8}");
        assert!((candle_loss - engine_loss).abs() < 1e-5 * candle_loss.abs().max(1.0), "loss: candle {candle_loss}, engine {engine_loss}");

        let engine_grads = engine.grads.clone();
        let mut worst = (0.0f64, String::new());
        for (name, var) in candle.named_vars() {
            let expected = grads.get(var.as_tensor()).unwrap_or_else(|| panic!("{name}: no candle gradient")).flatten_all().unwrap().to_vec1::<f64>().unwrap();
            let actual = engine_values(&name, &config, &layout, &engine_grads);
            // Relative to the largest gradient of the tensor (f32 engine against the f64 reference).
            let norm = expected.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-6);
            let diff = expected.iter().zip(&actual).map(|(e, a)| (e - a).abs()).fold(0.0f64, f64::max) / norm;
            if diff > worst.0 {
                worst = (diff, name.clone());
            }
            assert!(diff < 1e-3, "{name}: engine gradient differs from candle by {diff:.2e} (relative to the largest entry {norm:.2e})");
        }
        println!("largest relative gradient difference: {:.2e} ({})", worst.0, worst.1);
    }
}

#[cfg(feature = "gpu-engine")]
mod cuda_backend {
    use super::*;
    use crate::neural_networks::gpu_engine::cuda::{compile_kernels, CudaBackend, Precision};

    /// Every kernel the backend loads by name is defined in kernels.cu (a missing one fails only on a GPU).
    #[test]
    fn every_loaded_kernel_is_defined() {
        let source = include_str!("kernels.cu");
        // Kernel definitions: `__global__ void [__launch_bounds__(..)] name(`.
        let defined: Vec<&str> = source.split("__global__ void").skip(1).filter_map(|rest| rest.split('(').map(str::trim).find(|w| !w.is_empty() && !w.ends_with("__launch_bounds__")).and_then(|w| w.split_whitespace().last())).collect();
        for name in super::super::cuda::KERNEL_NAMES {
            assert!(defined.contains(name), "kernel {name} is not defined in kernels.cu");
        }
    }

    /// Needs only the NVRTC library, no GPU.
    #[test]
    fn kernels_compile_with_nvrtc() {
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            println!("NVRTC library not found (set LD_LIBRARY_PATH): skipped");
            return;
        }
        if let Err(e) = compile_kernels() {
            panic!("NVRTC: {e}");
        }
    }

    fn gpu(precision: Precision) -> Option<CudaBackend> {
        match CudaBackend::new(0, precision) {
            Ok(b) => Some(b),
            Err(e) => {
                println!("no GPU ({e}): skipped");
                None
            }
        }
    }

    /// Loss and every gradient of the CUDA backend against the CPU backend (same parameters, same batch).
    /// `grad_scale` is the loss scale of the GPU pass (as in training with f16 GEMMs); its gradients are divided by it.
    fn compare(precision: Precision, tolerance: f64, grad_scale: f32) {
        let rm = EngineConfig { vocab_size: 300, width: 64, layers: 2, heads: 4, ffn_hidden: 96, window: 5, seq_len: 32, complex_values: false, standard_residual: false, standard_rope: false, hermitian_scores: false, attention_output: false, rms_norm: false, scaled_init: false, tied_head: false, wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::None, qk_norm: false, value_phase: false, selective_mixer: false, hedgehog: false, bayes_layers: crate::neural_networks::gpu_engine::model::BayesLayers::None, bayes_delta: false, bayes_variant: crate::neural_networks::gpu_engine::model::BayesVariant::Sum, pyramid_blocks: 0, factorized_head: false, torus_head: false, torus_frequent: 0, torus_first_scale: 0, dense_attention: false, pyramid_refine: 0, pyramid_detail_heads: 0, pyramid_gate: false, pyramid_detail_correction: false, real: false, kv_heads: 0, head_size: 0, rope_base: 0.0, tokenizer: String::new() };
        let new = EngineConfig { window: 32, complex_values: true, standard_residual: true, standard_rope: true, ..rm.clone() };
        let real = EngineConfig { width: 48, heads: 4, ffn_hidden: 80, real: true, ..new.clone() };
        let herm_wo = EngineConfig { hermitian_scores: true, attention_output: true, ..new.clone() };
        let all = EngineConfig { rms_norm: true, scaled_init: true, tied_head: true, ..herm_wo.clone() };
        let hybrid = EngineConfig { wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::Hybrid, ..herm_wo.clone() };
        let parallel = EngineConfig { wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::Parallel, ..herm_wo.clone() };
        let qknorm = EngineConfig { qk_norm: true, ..all.clone() };
        let vphase = EngineConfig { value_phase: true, ..all.clone() };
        let selective = EngineConfig { wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::Hybrid, selective_mixer: true, ..all.clone() };
        let hybrid2 = EngineConfig { wavelet_mixer: crate::neural_networks::gpu_engine::model::WaveletMixer::Hybrid2, layers: 3, qk_norm: true, value_phase: true, selective_mixer: true, ..all.clone() };
        use crate::neural_networks::gpu_engine::model::BayesLayers;
        let bayes_hybrid = EngineConfig { bayes_layers: BayesLayers::Hybrid, ..all.clone() };
        let bayes_two = EngineConfig { bayes_layers: BayesLayers::TwoAttention, layers: 4, factorized_head: true, ..all.clone() };
        let bayes_none = EngineConfig { bayes_layers: BayesLayers::NoAttention, factorized_head: true, ..all.clone() };
        for config in [rm, new, herm_wo, all, hybrid, parallel, qknorm, vphase, selective, hybrid2, bayes_hybrid, bayes_two, bayes_none, real] {
            compare_config(precision, tolerance, grad_scale, config);
        }
    }

    fn compare_config(precision: Precision, tolerance: f64, grad_scale: f32, config: EngineConfig) {
        let Some(backend) = gpu(precision) else { return };
        println!("GPU: {}, {config:?}", backend.device_name());
        let c = crate::neural_networks::gpu_engine::check::compare_backends(backend, &config, grad_scale, false);
        println!("{precision:?}: loss cpu {:.6}, gpu {:.6}; largest relative gradient difference {:.2e} ({}), median {:.2e}", c.loss_cpu, c.loss_gpu, c.worst, c.worst_segment, c.median);
        assert!((c.loss_cpu - c.loss_gpu).abs() < tolerance * c.loss_cpu.abs(), "loss cpu {} gpu {}", c.loss_cpu, c.loss_gpu);
        assert!(c.worst < tolerance, "{precision:?} {}: GPU gradient differs by {:.2e}", c.worst_segment, c.worst);
    }

    #[test]
    fn gpu_f32_matches_cpu() {
        compare(Precision::F32, 1e-4, 1.0);
    }

    #[test]
    fn gpu_f16_matches_cpu_to_half_precision() {
        // f16 keeps ~3 decimal digits per GEMM input; measured without loss scaling: loss to 6e-5, gradients to 2.3e-2.
        compare(Precision::F16, 5e-2, 1024.0);
    }
}

/// Speed of the default model on the CPU backend (forward + backward of one 512-token sequence).
/// `cargo test --release --lib cpu_speed -- --ignored --nocapture`
#[test]
#[ignore]
fn cpu_speed_of_the_default_model() {
    let config = EngineConfig::default();
    let started = std::time::Instant::now();
    let mut model = Model::new(CpuBackend, config.clone(), 1);
    println!("model created in {:.1} s", started.elapsed().as_secs_f64());
    let ids = windows(&config, 1, 7);
    model.zero_grads();
    model.forward_backward(&ids, true, 1.0); // warm-up (allocations)
    let started = std::time::Instant::now();
    let steps = 2;
    for _ in 0..steps {
        model.zero_grads();
        model.forward_backward(&ids, true, 1.0);
    }
    let seconds = started.elapsed().as_secs_f64() / steps as f64;
    println!("CPU ({} threads): {:.2} s per 512 tokens = {:.0} tokens/s", rayon::current_num_threads(), seconds, 512.0 / seconds);
}

/// Data statistics of GermanQuAD for the fine-tuning (cargo test --release germanquad_sequences -- --ignored --nocapture).
#[test]
#[ignore]
fn germanquad_sequences() {
    use super::finetune::{encode_example, load_squad, squad_files, training_sequences};
    use crate::neural_networks::utils::tokenizer::{detokenize, token_id};
    use rand::{rngs::StdRng, SeedableRng};
    let eos = token_id("<eos>").unwrap();
    for prefix in ["germanquad_train", "germanquad_test"] {
        let examples = load_squad(&squad_files(std::path::Path::new("datasets/qa"), prefix).unwrap()).unwrap();
        let encoded: Vec<_> = examples.iter().filter_map(|e| encode_example(e).unwrap()).collect();
        let mut rng = StdRng::seed_from_u64(1);
        let sequences: Vec<_> = encoded.iter().flat_map(|e| training_sequences(e, eos, 512, &mut rng)).collect();
        let negatives = sequences.iter().filter(|s| s.1.iter().filter(|&&t| t != u32::MAX).count() == 1).count();
        println!("{prefix}: {} questions, {} encoded, {} sequences per epoch ({} without the answer)", examples.len(), encoded.len(), sequences.len(), negatives);
        let (inputs, targets) = &sequences[0];
        let answer: Vec<u32> = targets.iter().copied().filter(|&t| t != u32::MAX).collect();
        let end = inputs.iter().rposition(|&t| t != eos).unwrap();
        println!("  example input end: {:?}\n  target: {:?}", detokenize(&inputs[end.saturating_sub(40)..=end].to_vec(), false).unwrap(), detokenize(&answer, false).unwrap());
    }
}



#[test]
fn german_tokenizer_loads_in_rust_and_round_trips() {
    let tokenizer = tokenizers::Tokenizer::from_file("src/neural_networks/tokenizers/german_bpe_32k.json").unwrap();
    assert_eq!(tokenizer.get_vocab_size(true), 32000);
    assert!(tokenizer.token_to_id("<eos>").is_some());
    let text = "Die Straßenbahn fährt über die Brücke nach Köln.\n\nÄrztinnen und Ärzte";
    let encoding = tokenizer.encode(text, false).unwrap();
    assert_eq!(tokenizer.decode(encoding.get_ids(), false).unwrap(), text);
    let neox = tokenizers::Tokenizer::from_file("src/neural_networks/tokenizers/gtp_neox_tokenizer.json").unwrap();
    assert!(encoding.get_ids().len() < neox.encode(text, false).unwrap().get_ids().len());
}

#[test]
#[ignore]
fn print_preset_parameter_counts() {
    for name in ["rm", "rm-pos", "complex-v", "new", "herm", "wo", "herm-wo", "herm-wo-init", "herm-wo-rms", "herm-wo-tied", "herm-wo-all", "herm-wo-wav-hybrid", "herm-wo-wav-parallel", "herm-wo-all-wav-hybrid", "herm-wo-all-wav-hybrid-qknorm", "herm-wo-all-wav-hybrid-vphase", "herm-wo-all-wav-hybrid-selective", "herm-wo-all-wav-hybrid2", "herm-wo-all-wav-hybrid2-qk-sel", "herm-wo-all-wav-hybrid-hh", "bayes-hybrid", "bayes-2attn", "bayes-noattn", "bayes-triple", "bayes-triple-local", "bayes-triple-delta", "bayes-triple-pyramid", "bayes-triple-pyramid-delta", "bayes-triple-pyramid-delta-torus", "bayes-triple-pyramid-delta-torus2", "bayes-triple-torus2", "bayes-triple-pyramid512", "real", "qwen3", "bayes-triple-qwen", "bayes-triple-sel", "bayes-triple-kalman"] {
        let (total, layers) = Layout::new(&EngineConfig::preset(name).unwrap()).parameter_counts();
        println!("PRESET {name}: {:.1} M total, {:.1} M in the layers", total as f64 / 1e6, layers as f64 / 1e6);
    }
}

/// The small models of `engine-gpu-check` run on the CPU with the workspace sized for the GPU kernels.
#[cfg(feature = "gpu-engine")]
#[test]
fn gpu_check_models_have_workspaces_of_the_gpu_size() {
    for arch in ["bayes-hybrid", "bayes-2attn", "bayes-noattn", "bayes-triple", "bayes-triple-local", "bayes-triple-delta", "bayes-triple-pyramid", "bayes-triple-pyramid-delta", "bayes-triple-pyramid-delta-torus", "bayes-triple-pyramid-delta-torus2", "bayes-triple-torus2", "bayes-triple-pyramid512", "herm-wo-all-wav-hybrid-hh", "qwen3", "bayes-triple-sel", "bayes-triple-kalman"] {
        let c = super::check::small_config(&EngineConfig::preset(arch).unwrap());
        let mut m = Model::new(CpuBackend, c.clone(), 3);
        let ids: Vec<u32> = (0..3 * (c.seq_len + 1)).map(|i| (i * 7 % c.vocab_size) as u32).collect();
        assert!(m.forward_backward(&ids, true, 1.0).is_finite(), "{arch}");
        if let Some(c) = super::check::pyramid_wide_config(&EngineConfig::preset(arch).unwrap()) {
            let mut m = Model::new(CpuBackend, c.clone(), 3);
            let ids: Vec<u32> = (0..3 * (c.seq_len + 1)).map(|i| (i * 7 % c.vocab_size) as u32).collect();
            assert!(m.forward_backward(&ids, true, 1.0).is_finite(), "{arch} wide");
        }
    }
}

#[test]
fn validation_by_position_splits_the_validation_loss_into_doubling_ranges() {
    let config = EngineConfig { seq_len: 600, window: 64, ..tiny() };
    let mut model = Model::new(CpuBackend, config.clone(), 5);
    let val: Vec<u32> = windows(&config, 3, 11);
    let ranges = super::train::validation_by_position(&mut model, &val, 2, 3);
    let bounds: Vec<(usize, usize)> = ranges.iter().map(|&(lo, hi, _)| (lo, hi)).collect();
    assert_eq!(bounds, vec![(0, 256), (256, 512), (512, 600)]);
    let weighted: f64 = ranges.iter().map(|&(lo, hi, loss)| loss * (hi - lo) as f64).sum::<f64>() / 600.0;
    let total = super::train::validation_loss(&mut model, &val, 2, 3);
    assert!((weighted - total).abs() < 1e-5, "ranges {weighted} vs whole {total}");
}

#[test]
fn delta_rule_overwrites_the_value_at_a_key_and_has_exact_gradients() {
    use super::backend::{bayes_scratch_len, Backend};
    use super::model::BayesLayers;
    // Semantics: one head, |λ| = 1, β = 1. Two writes with the same key: the second value replaces the first, the
    // readout with that key gives sqrt(hd) v2 (the plain Bayes sum would mix v1 and v2).
    let (heads, hd, t) = (1, 4, 3);
    let w = heads * hd;
    let ld = 4 * w;
    let mut theta = vec![0.0f32; t * ld];
    let mut v = vec![0.0f32; t * ld];
    let key = [0.3f32, -1.2, 2.0, 0.7];
    for r in 0..t {
        for m in 0..hd {
            theta[r * ld + m] = key[m]; // θq = key
            theta[r * ld + w + m] = key[m]; // θk = key
        }
        theta[r * ld + 3 * w] = 30.0; // β = sigmoid(30) = 1
    }
    let values = [[1.0f32, 2.0, -1.0, 0.5], [-3.0, 0.25, 4.0, 1.0], [0.0; 4]];
    for r in 0..2 {
        for j in 0..hd {
            v[r * ld + j] = values[r][j];
            v[r * ld + 2 * w + j] = 0.5 * values[r][j];
        }
    }
    // Third step writes v = 0 with β ~ 0 (no change), so the readout at step 3 shows the memory after two writes.
    theta[2 * ld + 3 * w] = -30.0;
    let mut params = vec![0.0f32; 2 * w];
    params[..w].iter_mut().for_each(|a| *a = 30.0);
    let mut out = vec![0.0f32; t * ld];
    let chunk = 16;
    let mut states = vec![0.0f32; heads * t.div_ceil(chunk) * hd * hd * 2];
    let mut scratch = vec![0.0f32; bayes_scratch_len(1, heads, hd, t, chunk)];
    CpuBackend.bayes_delta_scan(&theta, &v, ld, t, t, heads, hd, chunk, &params, 0, &mut out, &mut states, &mut scratch);
    let scale = (hd as f32).sqrt();
    for j in 0..hd {
        assert!((out[2 * ld + j] - scale * values[1][j]).abs() < 1e-4, "re {j}: {} vs {}", out[2 * ld + j], scale * values[1][j]);
        assert!((out[2 * ld + 2 * w + j] - scale * 0.5 * values[1][j]).abs() < 1e-4, "im {j}");
    }

    // Gradients: decay, Wθ (q, k and the β columns w + h hd, re and im), Wvg, on a model without attention.
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 2, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    let w = base.width;
    let config = EngineConfig { bayes_layers: BayesLayers::NoAttention, bayes_delta: true, ..base };
    let mut entries: Vec<(String, usize)> = [0, 5, 8, 15].iter().flat_map(|&c| [("layer0.bayes.decay".to_string(), c), ("layer0.bayes.decay".to_string(), w + c)]).collect();
    for part in ["re", "im"] {
        entries.extend([(1, 2), (6, 9), (11, w + 4), (14, w + 13), (3, w), (8, w + 8), (12, w + 8)].map(|(row, col)| (format!("layer1.bayes.wtheta.{part}"), row * 2 * w + col)));
        entries.extend([(2, w), (9, w + 8)].map(|(row, col)| (format!("layer0.bayes.wtheta.{part}"), row * 2 * w + col)));
        entries.extend([(3, 1), (9, 12)].map(|(row, col)| (format!("layer0.bayes.wvg.{part}"), row * 2 * w + col)));
    }
    assert!(check_entries(&config, &entries, 1e-2) >= 24);
}

#[test]
fn pyramid_levels_cover_every_past_position_once_with_few_candidates() {
    use super::backend::pyramid_levels;
    for (window, blocks) in [(1, 1), (2, 2), (4, 2), (64, 32), (5, 3)] {
        for t in 0..700 {
            let mut covered = vec![0u8; t + 1];
            let levels = pyramid_levels(t, window, blocks);
            let mut candidates = 0;
            for (i, &(level, first, count)) in levels.iter().enumerate() {
                assert_eq!(level, i);
                let size = 1usize << level;
                if level > 0 {
                    assert!(count <= blocks + 1, "t {t}: level {level} has {count} blocks");
                }
                candidates += count;
                for b in first..first + count {
                    for p in b * size..(b + 1) * size {
                        covered[p] += 1;
                    }
                }
            }
            assert!(covered.iter().all(|&c| c == 1), "window {window} blocks {blocks} t {t}: {levels:?}");
            let bound = window + 1 + (blocks + 1) * (usize::BITS - (t + 1).leading_zeros()) as usize;
            assert!(candidates <= bound, "t {t}: {candidates} candidates");
        }
    }
}

#[test]
fn pyramid_attention_is_the_softmax_attention_inside_the_window_and_has_exact_gradients() {
    use super::model::{transfer_parameters, BayesLayers};
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 3, heads: 2, ffn_hidden: 12, window: 16, seq_len: 16, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, bayes_layers: BayesLayers::Triple, ..tiny() };
    // Window = sequence: only level 0, so the pyramid attention is the full softmax attention.
    let full = Model::new(CpuBackend, base.clone(), 3);
    let pyramid_config = EngineConfig { pyramid_blocks: 2, ..base.clone() };
    let params = transfer_parameters(&base, &super::backend::Backend::download(&CpuBackend, &full.params), &pyramid_config, 3).unwrap();
    let mut pyramid = Model::from_parameters(CpuBackend, pyramid_config, &params);
    let mut full = full;
    let batch = windows(&base, 2, 9);
    let (a, b) = (full.forward_backward(&batch, false, 1.0), pyramid.forward_backward(&batch, false, 1.0));
    assert!((a - b).abs() < 1e-5, "full {a} vs pyramid {b}");

    // Small window and 2 blocks per level: levels up to 3 at seq_len 16. Gradients of Q, K, V columns and the bias.
    let config = EngineConfig { window: 2, pyramid_blocks: 2, ..base };
    let w = config.width;
    let mut entries: Vec<(String, usize)> = (0..4).map(|k| ("layer0.attention.pyramid_bias".to_string(), k)).collect();
    for part in ["re", "im"] {
        entries.extend([(1, 2), (5, 9), (9, w + 3), (13, w + 12), (3, 2 * w + 1), (11, 2 * w + 10)].map(|(r, c)| (format!("layer0.attention.wqkv.{part}"), r * 3 * w + c)));
    }
    assert!(check_entries(&config, &entries, 1e-2) >= 12);
}

#[test]
fn pyramid_refinement_detail_heads_and_gate_have_exact_gradients() {
    use super::model::BayesLayers;
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 3, heads: 2, ffn_hidden: 12, window: 2, seq_len: 16, pyramid_blocks: 1, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, bayes_layers: BayesLayers::Triple, ..tiny() };
    let w = base.width;
    let mut wqkv: Vec<(String, usize)> = (0..4).map(|k| ("layer0.attention.pyramid_bias".to_string(), k)).collect();
    for part in ["re", "im"] {
        wqkv.extend([(1, 2), (5, 9), (9, w + 3), (13, w + 12), (3, 2 * w + 1), (11, 2 * w + 10)].map(|(r, c)| (format!("layer0.attention.wqkv.{part}"), r * 3 * w + c)));
    }
    // Refined until every block is open: the softmax attention over all tokens (= window as long as the sequence).
    let full = Model::new(CpuBackend, EngineConfig { window: 16, ..base.clone() }, 3);
    let params = super::backend::Backend::download(&CpuBackend, &full.params);
    let batch = windows(&base, 2, 9);
    let mut full = full;
    let mut opened = Model::from_parameters(CpuBackend, EngineConfig { pyramid_refine: 64, ..base.clone() }, &params);
    let (a, b) = (full.forward_backward(&batch, false, 1.0), opened.forward_backward(&batch, false, 1.0));
    assert!((a - b).abs() < 1e-5, "full {a} vs completely refined pyramid {b}");
    let mut plain = Model::from_parameters(CpuBackend, base.clone(), &params);
    assert!((plain.forward_backward(&batch, false, 1.0) - a).abs() > 1e-4, "the plain pyramid should differ from the full attention");
    // Partial refinement, Haar-detail heads, the learned content filter: gradients of Q, K, V, bias and filter.
    assert!(check_entries(&EngineConfig { pyramid_refine: 3, ..base.clone() }, &wqkv, 1e-2) >= 12);
    assert!(check_entries(&EngineConfig { pyramid_detail_heads: 1, ..base.clone() }, &wqkv, 1e-2) >= 12);
    let hd2 = 2 * base.head_dim();
    let mut gate = wqkv.clone();
    gate.extend([(0, 0, 1), (0, 1, 5), (1, 0, 3), (1, 1, 12), (2, 0, 7), (2, 1, 15)].map(|(l, h, d): (usize, usize, usize)| ("layer0.attention.pyramid_gate".to_string(), (l * base.heads + h) * hd2 + d)));
    assert!(check_entries(&EngineConfig { pyramid_gate: true, ..base.clone() }, &gate, 1e-2) >= 14);
    check_architecture(EngineConfig { pyramid_refine: 4, pyramid_detail_heads: 1, pyramid_gate: true, ..base });
}

#[test]
fn pyramid_detail_correction_is_exact_on_pairs_and_has_exact_gradients() {
    use super::backend::Backend;
    use super::model::BayesLayers;
    let base = EngineConfig { vocab_size: 40, width: 16, layers: 3, heads: 2, ffn_hidden: 12, window: 2, seq_len: 16, pyramid_blocks: 1, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, bayes_layers: BayesLayers::Triple, ..tiny() };
    // Sequence 4, window 2: beyond the window only the level-1 block (0, 1). With alpha = 1 the block plus its
    // correction is the softmax over its two tokens: the pyramid equals the full attention.
    let pair = EngineConfig { seq_len: 4, ..base.clone() };
    let corr_config = EngineConfig { pyramid_detail_correction: true, ..pair.clone() };
    let zero = Model::new(CpuBackend, corr_config.clone(), 3);
    let params = CpuBackend.download(&zero.params);
    let batch = windows(&pair, 2, 9);
    let mut full = Model::from_parameters(CpuBackend, EngineConfig { window: 4, ..corr_config.clone() }, &params);
    let a = full.forward_backward(&batch, false, 1.0);
    let segment = zero.layout.segments.iter().filter(|s| s.name.contains("pyramid_corr")).map(|s| (s.offset, s.len())).collect::<Vec<_>>();
    let mut without = params.clone();
    for &(offset, len) in segment.iter().rev() {
        without.drain(offset..offset + len);
    }
    let mut plain = Model::from_parameters(CpuBackend, pair.clone(), &without);
    let mut zero = zero;
    let (p0, z0) = (plain.forward_backward(&batch, false, 1.0), zero.forward_backward(&batch, false, 1.0));
    assert!((p0 - z0).abs() < 1e-6, "alpha = 0 must be the plain pyramid: {p0} vs {z0}");
    assert!((p0 - a).abs() > 1e-4, "the plain pyramid should differ from the full attention");
    let mut ones = params.clone();
    for &(offset, len) in &segment {
        ones[offset..offset + len].iter_mut().for_each(|x| *x = 1.0);
    }
    let mut exact = Model::from_parameters(CpuBackend, corr_config, &ones);
    let b = exact.forward_backward(&batch, false, 1.0);
    assert!((a - b).abs() < 1e-5, "full {a} vs corrected pyramid {b}");
    // Gradients of Q, K, V, bias and alpha (moved away from 0), alone and with detail heads, refinement and gate.
    let w = base.width;
    let mut entries: Vec<(String, usize)> = (0..4).map(|k| ("layer0.attention.pyramid_bias".to_string(), k)).collect();
    for part in ["re", "im"] {
        entries.extend([(1, 2), (5, 9), (9, w + 3), (13, w + 12), (3, 2 * w + 1), (11, 2 * w + 10)].map(|(r, c)| (format!("layer0.attention.wqkv.{part}"), r * 3 * w + c)));
    }
    entries.extend([(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)].map(|(l, h): (usize, usize)| ("layer0.attention.pyramid_corr".to_string(), l * base.heads + h)));
    let corr = EngineConfig { pyramid_detail_correction: true, ..base.clone() };
    assert!(check_entries(&corr, &entries, 1e-2) >= 16);
    check_architecture(EngineConfig { pyramid_refine: 3, pyramid_detail_heads: 1, pyramid_gate: true, ..corr });
}

/// Cached decoding (prefill + one row per token) gives the logits of the full forward pass on the same context, for
/// every architecture it supports: attention band (window 6 < context), wavelet mixer, Bayes recurrence with and
/// without the delta rule, factorized and torus heads.
#[test]
fn cached_decoding_matches_the_full_forward_pass() {
    for arch in ["herm-wo-all", "herm-wo-all-wav-hybrid", "herm-wo-wav-parallel", "bayes-hybrid", "bayes-triple", "bayes-triple-delta", "bayes-triple-torus2", "bayes-triple-pyramid512", "bayes-triple-pyramid-delta", "bayes-triple-pyramid512-delta-corr", "bayes-triple-pyramid-refine", "bayes-triple-pyramid-detail", "bayes-triple-pyramid-gate"] {
        let base = EngineConfig::preset(arch).unwrap();
        // Pyramid: 4 exact tokens and 2 blocks per level, so a context of 24 reaches levels 1 to 3.
        let (window, pyramid_blocks) = if base.pyramid_blocks > 0 { (4, 2) } else { (6, 0) };
        let config = EngineConfig { layers: if base.bayes_layers == crate::neural_networks::gpu_engine::model::BayesLayers::Triple { 6 } else { 4 }, vocab_size: 300, width: 64, heads: 4, ffn_hidden: 96, window, pyramid_blocks, pyramid_refine: base.pyramid_refine.min(2), seq_len: 24, torus_frequent: base.torus_frequent.min(64), ..base };
        assert!(config.decode_unsupported().is_none(), "{arch}");
        let mut model = Model::new(CpuBackend, config.clone(), 3);
        // The gate and correction parameters start at 0; give them values so their paths are exercised.
        let segments: Vec<(usize, usize)> = model.layout.segments.iter().filter(|s| s.name.contains("pyramid_gate") || s.name.contains("pyramid_corr")).map(|s| (s.offset, s.len())).collect();
        for (offset, len) in segments {
            for (k, v) in model.params[offset..offset + len].iter_mut().enumerate() {
                *v = ((k * 7 + 3) % 13) as f32 / 13.0 - 0.5;
            }
        }
        let ids = windows(&config, 1, 7);
        let (mut cache, mut logits) = model.decode_prefill(&ids[..5]);
        for n in 5..=config.seq_len {
            let full = model.next_token_logits(&ids[..n]);
            let scale = full.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let worst = full.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 2e-4 * scale, "{arch}: context {n}, largest difference {worst} (scale {scale})");
            if n < config.seq_len {
                logits = model.decode_step(&mut cache, ids[n]);
            }
        }
        // Prefill of a longer prompt = the same cache as stepping through it.
        let (_, direct) = model.decode_prefill(&ids[..config.seq_len]);
        let worst = direct.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4 * direct.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0), "{arch}: prefill vs steps {worst}");
    }
}

/// Greedy generation with the cached decoding gives the tokens of the uncached path (full forward pass per token),
/// also past seq_len (the cache is rebuilt there, the uncached path keeps the last seq_len tokens; both agree while
/// the rebuilt context is the same, so only the part up to seq_len is compared token by token).
#[test]
fn cached_generation_matches_uncached_greedy_generation() {
    use super::generate::{apply_repetition_penalty, generate, sample, SamplingSettings};
    let base = EngineConfig::preset("bayes-triple-delta").unwrap();
    let config = EngineConfig { layers: 3, vocab_size: 300, width: 64, heads: 4, ffn_hidden: 96, window: 6, seq_len: 24, ..base };
    let mut model = Model::new(CpuBackend, config.clone(), 5);
    let settings = SamplingSettings { temperature: 0.0, repetition_penalty: 1.3, ..SamplingSettings::default() };
    let prompt = [4u32, 17, 99, 250, 3];
    let cached = generate(&mut model, &prompt, 30, None, &settings, |_| {});
    assert_eq!(cached.len(), 30, "runs past seq_len without stopping");
    let mut ids = prompt.to_vec();
    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0);
    while ids.len() < config.seq_len {
        let mut logits = model.next_token_logits(&ids);
        apply_repetition_penalty(&mut logits, &ids, settings.repetition_penalty);
        ids.push(sample(&logits, &settings, &mut rng));
    }
    assert_eq!(cached[..config.seq_len - prompt.len()], ids[prompt.len()..]);
}

/// Cached decoding with f16 and int8 weights stays close to f32 (f32 weights of the decoding = the full forward pass).
#[test]
fn quantized_decoding_stays_close_to_f32() {
    use super::model::decode::DecodePrecision;
    let base = EngineConfig::preset("bayes-triple-delta").unwrap();
    let config = EngineConfig { layers: 3, vocab_size: 300, width: 64, heads: 4, ffn_hidden: 96, window: 6, seq_len: 24, ..base };
    let mut model = Model::new(CpuBackend, config.clone(), 9);
    let ids = windows(&config, 1, 3);
    let run = |model: &mut Model<CpuBackend>, precision: DecodePrecision| {
        model.set_decode_precision(precision);
        let (mut cache, first) = model.decode_prefill(&ids[..4]);
        let mut all = vec![first];
        for &id in &ids[4..20] {
            all.push(model.decode_step(&mut cache, id));
        }
        all
    };
    let exact = run(&mut model, DecodePrecision::F32);
    for (n, logits) in exact.iter().enumerate() {
        let full = model.next_token_logits(&ids[..4 + n]);
        let worst = full.iter().zip(logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4 * full.iter().fold(1f32, |m, v| m.max(v.abs())), "f32 decoding, context {}: {worst}", 4 + n);
    }
    for (precision, tolerance) in [(DecodePrecision::F16, 5e-3), (DecodePrecision::Int8, 5e-2)] {
        let got = run(&mut model, precision);
        assert_eq!(model.decode_precision(), precision);
        for (a, b) in exact.iter().zip(&got) {
            let scale = a.iter().fold(1f32, |m, v| m.max(v.abs()));
            let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(worst < tolerance * scale, "{precision:?}: largest logit difference {worst} (scale {scale})");
        }
    }
}

/// The Qwen3 shape of the real model: grouped-query attention, per-head QK norm, a head size other than
/// width / heads, a tied head and another RoPE base; gradients against finite differences.
#[test]
fn qwen_shaped_real_model_has_correct_gradients() {
    let base = EngineConfig { heads: 4, kv_heads: 2, head_size: 8, qk_norm: true, tied_head: true, rope_base: 1e6, ..real_tiny(8) };
    check_architecture(base.clone());
    check_architecture(EngineConfig { kv_heads: 1, window: 3, ..base.clone() });
    check_architecture(EngineConfig { qk_norm: false, tied_head: false, kv_heads: 4, ..base.clone() });
}

/// The distillation loss alpha CE + (1 - alpha) KL(q || p): its gradient against finite differences.
#[test]
fn distillation_cross_entropy_has_the_gradient_of_its_loss() {
    use super::backend::Backend;
    let (rows, vocab, alpha) = (3usize, 7usize, 0.3f32);
    let mut seed = 5u64;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 4.0 - 2.0
    };
    let logits: Vec<f32> = (0..rows * vocab).map(|_| rand()).collect();
    let teacher: Vec<f32> = (0..rows * vocab).map(|_| rand()).collect();
    let targets = vec![2u32, super::backend::IGNORE_TARGET, 6];
    let loss = |l: &[f32]| -> f64 {
        let mut total = 0.0;
        for r in 0..rows {
            if targets[r] == super::backend::IGNORE_TARGET {
                continue;
            }
            let lse = |x: &[f32]| { let m = x.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b)) as f64; x.iter().map(|v| (*v as f64 - m).exp()).sum::<f64>().ln() + m };
            let (lr, tr) = (&l[r * vocab..(r + 1) * vocab], &teacher[r * vocab..(r + 1) * vocab]);
            let (ls, lt) = (lse(lr), lse(tr));
            let ce = ls - lr[targets[r] as usize] as f64;
            let kl: f64 = (0..vocab).map(|j| { let q = (tr[j] as f64 - lt).exp(); q * ((tr[j] as f64 - lt) - (lr[j] as f64 - ls)) }).sum();
            total += alpha as f64 * ce + (1.0 - alpha as f64) * kl;
        }
        total
    };
    let mut grad = logits.clone();
    let ce = CpuBackend.distill_cross_entropy(&mut grad, &teacher, rows, vocab, &targets, 0, 1.0, alpha);
    let mut plain = logits.clone();
    assert!((ce - CpuBackend.cross_entropy(&mut plain, rows, vocab, &targets, 0, 1.0)).abs() < 1e-9, "returns the plain cross-entropy");
    for i in 0..rows * vocab {
        let h = 1e-3f32;
        let (mut a, mut b) = (logits.clone(), logits.clone());
        a[i] += h;
        b[i] -= h;
        let numeric = (loss(&a) - loss(&b)) / (2.0 * h as f64);
        assert!((numeric - grad[i] as f64).abs() < 2e-3, "logit {i}: numeric {numeric} vs {}", grad[i]);
    }
}

/// A bayes-triple student with a Qwen-shaped teacher: alpha 1 gives exactly the plain gradients, alpha 0.5 other
/// ones, and validation (no backward) ignores the teacher.
#[test]
fn a_teacher_changes_only_the_training_gradients() {
    use super::backend::Backend;
    let student_config = EngineConfig { vocab_size: 40, width: 16, layers: 3, heads: 2, ffn_hidden: 24, window: 8, seq_len: 8, tied_head: true, ..EngineConfig::preset("bayes-triple").unwrap() };
    let teacher_config = EngineConfig { vocab_size: 40, heads: 4, kv_heads: 2, head_size: 8, qk_norm: true, tied_head: true, rope_base: 1e6, ..real_tiny(8) };
    let ids = windows(&student_config, 2, 3);
    let run = |alpha: Option<f32>, backward: bool| -> (f64, Vec<f32>) {
        let mut s = Model::new(CpuBackend, student_config.clone(), 4);
        if let Some(alpha) = alpha {
            s.teacher = Some(Box::new(Model::new(CpuBackend, teacher_config.clone(), 9)));
            s.teacher_alpha = alpha;
        }
        s.zero_grads();
        let loss = s.forward_backward(&ids, backward, 1.0);
        (loss, CpuBackend.download(&s.grads))
    };
    let (plain_loss, plain) = run(None, true);
    let (one_loss, one) = run(Some(1.0), true);
    let (half_loss, half) = run(Some(0.5), true);
    assert!((plain_loss - one_loss).abs() < 1e-9 && (plain_loss - half_loss).abs() < 1e-9, "the reported loss is the cross-entropy");
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff(&plain, &one) < 1e-6, "alpha 1 = no teacher");
    assert!(diff(&plain, &half) > 1e-4, "the teacher changes the gradients");
    assert_eq!(run(Some(0.5), false).0, run(None, false).0);
}

/// The teacher's forward pass with one set of layer buffers gives the logits of the full forward pass.
#[test]
fn teacher_forward_with_shared_buffers_matches_the_full_forward() {
    use super::backend::Backend;
    let config = EngineConfig { vocab_size: 40, heads: 4, kv_heads: 2, head_size: 8, qk_norm: true, tied_head: true, rope_base: 1e6, layers: 3, ..real_tiny(8) };
    let mut model = Model::new(CpuBackend, config.clone(), 9);
    let ids = windows(&config, 2, 4);
    let inputs: Vec<u32> = ids.chunks(config.seq_len + 1).flat_map(|w| w[..config.seq_len].to_vec()).collect();
    let rows = inputs.len();
    model.teacher_forward(&inputs);
    let shared = CpuBackend.download(model.teacher_logits(0, rows))[..rows * 40].to_vec();
    for (r, chunk) in inputs.chunks(config.seq_len).enumerate() {
        for p in 0..config.seq_len {
            let full = model.next_token_logits(&chunk[..=p]);
            let row = &shared[(r * config.seq_len + p) * 40..(r * config.seq_len + p + 1) * 40];
            let diff = full.iter().zip(row).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff < 1e-4, "sequence {r} position {p}: {diff}");
        }
    }
}

/// Round 14: the selective and the Kalman Bayes layers have exact gradients (Triple: attention, mixer, Bayes; and
/// Bayes in every layer).
#[test]
fn bayes_variants_have_exact_gradients() {
    use super::model::{BayesLayers, BayesVariant};
    let all = EngineConfig { window: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    for variant in [BayesVariant::Selective, BayesVariant::Kalman] {
        check_architecture(EngineConfig { bayes_layers: BayesLayers::Triple, bayes_variant: variant, layers: 3, ..all.clone() });
        check_architecture(EngineConfig { bayes_layers: BayesLayers::NoAttention, bayes_variant: variant, factorized_head: true, ..all.clone() });
    }
}

/// Round 14: every decay parameter (a, b, g_a, g_b / q̃) and a spread of Wθ entries (which feed the Im columns
/// the variants read) against central differences.
#[test]
fn bayes_variant_decay_parameters_have_exact_gradients() {
    use super::backend::Backend;
    use super::model::{BayesLayers, BayesVariant};
    let all = EngineConfig { window: 8, complex_values: true, standard_residual: true, standard_rope: true, hermitian_scores: true, attention_output: true, rms_norm: true, scaled_init: true, tied_head: true, ..tiny() };
    for variant in [BayesVariant::Selective, BayesVariant::Kalman] {
        let config = EngineConfig { bayes_layers: BayesLayers::NoAttention, bayes_variant: variant, layers: 1, factorized_head: true, ..all.clone() };
        let model = Model::new(CpuBackend, config.clone(), 5);
        let mut params = CpuBackend.download(&model.params);
        let decay = model.layout.segments.iter().find(|s| s.name.contains("bayes.decay")).unwrap().clone();
        let wtheta = model.layout.segments.iter().find(|s| s.name.contains("bayes.wtheta")).unwrap().clone();
        for (k, p) in params[decay.offset..decay.offset + decay.len()].iter_mut().enumerate() {
            *p += ((k * 7 + 3) % 13) as f32 / 13.0 - 0.5;
        }
        let window = windows(&config, 2, 9);
        let mut m = Model::from_parameters(CpuBackend, config.clone(), &params);
        m.zero_grads();
        m.forward_backward(&window, true, 1.0);
        let grads = CpuBackend.download(&m.grads);
        let eval = |i: usize, d: f32| {
            let mut p = params.clone();
            p[i] += d;
            Model::from_parameters(CpuBackend, config.clone(), &p).forward_backward(&window, false, 1.0)
        };
        let step = (wtheta.len() / 40).max(1);
        let indices: Vec<usize> = (decay.offset..decay.offset + decay.len()).chain((wtheta.offset..wtheta.offset + wtheta.len()).step_by(step)).collect();
        let mut checked = 0;
        for i in indices {
            // Step 1e-2: the loss is f32, so a step of 1e-3 moves it by ~1e-6 for the small decay gradients (noise).
            let h = 1e-2f32;
            let numeric = (eval(i, h) - eval(i, -h)) / (2.0 * h as f64);
            let analytic = grads[i] as f64;
            let scale = numeric.abs().max(analytic.abs());
            if scale > 1e-3 {
                checked += 1;
                assert!((numeric - analytic).abs() <= 0.03 * scale + 5e-5, "{variant:?} parameter {i} (decay at {}): numeric {numeric} vs analytic {analytic}", decay.offset);
            }
        }
        println!("{variant:?}: {checked} gradients checked");
        assert!(checked > decay.len() / 4, "{variant:?}: only {checked} visible gradients");
    }
}
