//! Pretraining with the engine on the token shards of `kaggle/prepare_pretrain.py` (`train_NNNNN.bin` /
//! `val_NNNNN.bin`, little-endian u16 ids, or u32 when meta.json says `uint32`, e.g. for the Qwen3 vocabulary).
//!
//! Every shard is cut into non-overlapping windows of `seq_len + 1` tokens, which are taken in a shuffled order
//! (each window exactly once, then the next shard; the order depends on the shard and the pass over the data, so it
//! is reproducible after a resume). AdamW (beta2 0.95, weight decay 0.01) with
//! a linear warmup and a cosine decay to 10 % within every run; gradient clipping at a global norm of 1. With f16
//! GEMMs the loss is scaled (dynamic loss scaling: halved and the step skipped when a gradient overflows, doubled
//! after `LOSS_SCALE_GROWTH_INTERVAL` clean steps). Every `eval_every` steps the validation loss decides whether the
//! checkpoint (parameters, AdamW moments, progress) is replaced.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};

use super::backend::{Backend, IGNORE_TARGET};
use super::model::{transfer_parameters, EngineConfig, Model};

pub const CHECKPOINT: &str = "STORAGE/engine_lm";
const INITIAL_LOSS_SCALE: f32 = 16384.0;
const LOSS_SCALE_GROWTH_INTERVAL: usize = 1000;

#[derive(Clone, Debug)]
pub struct EngineTrainSettings {
    pub data_dir: PathBuf,
    /// Path prefix of the checkpoint files (`.params`, `.adam`, `.json`, `.state.json`, `.history.csv`).
    pub checkpoint: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub micro_batch: usize,
    pub learning_rate: f64,
    pub warmup_steps: usize,
    pub resume: bool,
    /// One schedule over several runs (env TOTAL_STEPS): training ends at this absolute step, and warmup and cosine
    /// decay follow the absolute step, so a resumed run continues the schedule instead of starting a new one.
    /// Without it every run has its own schedule over `steps` further steps.
    pub total_steps: Option<usize>,
    pub eval_every: usize,
    pub eval_batches: usize,
    pub log_every: usize,
    pub max_hours: Option<f64>,
    /// Whether the GEMMs run in f16 (then the loss is scaled).
    pub loss_scaling: bool,
    pub config: EngineConfig,
    /// Distillation (instead of a new model): checkpoint prefix of a trained softmax model (the teacher). Its
    /// parameters are taken over, Hedgehog feature maps added, and only those are trained to reproduce the softmax
    /// weights of every attention layer (KL divergence); afterwards the checkpoint is fine-tuned with `resume`.
    pub distill_from: Option<PathBuf>,
    /// Knowledge distillation (env TEACHER): checkpoint prefix of a real model with the vocabulary of the shards
    /// (an imported Qwen3, `qwen-import`); the training loss becomes alpha CE + (1 - alpha) KL(teacher || model)
    /// with alpha = env TEACHER_ALPHA (default 0.5). A new model takes the teacher's vocabulary size.
    pub teacher: Option<PathBuf>,
    pub teacher_alpha: f32,
}

impl EngineTrainSettings {
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            checkpoint: PathBuf::from(CHECKPOINT),
            steps: 20_000,
            batch_size: 16,
            micro_batch: std::env::var("MICRO_BATCH").ok().and_then(|m| m.parse().ok()).unwrap_or(16),
            learning_rate: 3e-4,
            warmup_steps: 500,
            resume: false,
            total_steps: std::env::var("TOTAL_STEPS").ok().and_then(|s| s.parse().ok()),
            eval_every: 500,
            eval_batches: 20,
            log_every: 50,
            max_hours: std::env::var("TRAIN_MAX_HOURS").ok().and_then(|h| h.parse().ok()),
            loss_scaling: false,
            config: EngineConfig::default(),
            distill_from: std::env::var("DISTILL_FROM").ok().filter(|p| !p.is_empty()).map(PathBuf::from),
            teacher: std::env::var("TEACHER").ok().filter(|p| !p.is_empty()).map(PathBuf::from),
            teacher_alpha: std::env::var("TEACHER_ALPHA").ok().and_then(|a| a.parse().ok()).unwrap_or(0.5),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineTrainState {
    pub step: usize,
    pub best_val_loss: Option<f64>,
    pub shard: usize,
    /// Next position in the shuffled window order of `shard` (None: checkpoint of the earlier random sampling).
    #[serde(default)]
    pub window: Option<usize>,
    pub tokens_seen: u64,
    /// AdamW steps taken (bias correction).
    pub adam_step: u64,
    pub loss_scale: f32,
}

impl Default for EngineTrainState {
    fn default() -> Self {
        Self { step: 0, best_val_loss: None, shard: 0, window: Some(0), tokens_seen: 0, adam_step: 0, loss_scale: INITIAL_LOSS_SCALE }
    }
}

pub fn file(prefix: &Path, suffix: &str) -> PathBuf {
    let mut p = prefix.as_os_str().to_owned();
    p.push(suffix);
    p.into()
}

pub fn shard_files(dir: &Path, prefix: &str) -> std::io::Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "bin") && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&format!("{prefix}_"))))
        .collect();
    files.sort();
    Ok(files)
}

/// Token ids of a shard: u16, or u32 when the meta.json next to it names a `uint32` dtype.
pub fn read_shard(path: &Path) -> std::io::Result<Vec<u32>> {
    let wide = path
        .parent()
        .and_then(|d| std::fs::read_to_string(d.join("meta.json")).ok())
        .and_then(|m| serde_json::from_str::<serde_json::Value>(&m).ok())
        .and_then(|m| m["dtype"].as_str().map(|d| d.starts_with("uint32")))
        .unwrap_or(false);
    let bytes = std::fs::read(path)?;
    Ok(if wide {
        bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    } else {
        bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect()
    })
}

fn write_f32(path: &Path, values: &[f32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    values.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
    std::fs::write(path, bytes)
}

pub fn read_f32(path: &Path) -> std::io::Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Saves parameters, configuration and (optionally) the AdamW moments.
pub fn save_checkpoint<B: Backend>(model: &Model<B>, prefix: &Path, adam: Option<(&B::Buf, &B::Buf)>, state: &EngineTrainState) -> std::io::Result<()> {
    if let Some(parent) = prefix.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_f32(&file(prefix, ".params"), &model.backend.download(&model.params))?;
    std::fs::write(file(prefix, ".json"), serde_json::to_string_pretty(&model.config)?)?;
    if let Some((m, v)) = adam {
        let mut moments = model.backend.download(m);
        moments.extend(model.backend.download(v));
        write_f32(&file(prefix, ".adam"), &moments)?;
    }
    std::fs::write(file(prefix, ".state.json"), serde_json::to_string_pretty(state)?)
}

/// Loads the parameters (and, if present, the AdamW moments and progress) of a checkpoint.
pub fn load_checkpoint(prefix: &Path) -> std::io::Result<(EngineConfig, Vec<f32>, Option<Vec<f32>>, EngineTrainState)> {
    let config: EngineConfig = serde_json::from_str(&std::fs::read_to_string(file(prefix, ".json"))?)?;
    let params = read_f32(&file(prefix, ".params"))?;
    let adam = read_f32(&file(prefix, ".adam")).ok().filter(|m| m.len() == 2 * params.len());
    let state = std::fs::read_to_string(file(prefix, ".state.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    Ok((config, params, adam, state))
}

/// Learning rate at `step` of a run: linear warmup, then cosine decay to 10 % of the peak at `total`.
pub fn learning_rate(step: usize, peak: f64, warmup: usize, total: usize) -> f64 {
    if step < warmup {
        return peak * (step + 1) as f64 / warmup as f64;
    }
    let progress = ((step - warmup) as f64 / (total.saturating_sub(warmup)).max(1) as f64).min(1.0);
    peak * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
}

/// Shuffled order of the `count` windows of the shard with index `shard` (counted over all passes, so every pass over
/// the data has a different order).
pub fn window_order(shard: usize, count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(0x5EED_0000 ^ shard as u64));
    order
}

fn windows(tokens: &[u32], starts: &[usize], len: usize) -> Vec<u32> {
    starts.iter().flat_map(|&s| tokens[s..s + len].iter().copied()).collect()
}

/// Prints the distillation diagnostics per attention layer and head on the first `count` validation windows.
pub fn print_distill_report<B: Backend>(model: &mut Model<B>, val: &[u32], count: usize, label: &str) {
    let len = model.config.seq_len + 1;
    let starts: Vec<usize> = (0..count.min(val.len() / len)).map(|i| i * len).collect();
    let stats = model.distill_report(&windows(val, &starts, len));
    println!("Distillation per head ({label}, {} windows): layer head | KL | entropy teacher student | max weight teacher student | mean distance teacher student", starts.len());
    for s in &stats {
        println!(
            "  HEAD L{:02} H{} | KL {:.3} | H {:.2} {:.2} | max {:.3} {:.3} | dist {:6.1} {:6.1}",
            s.layer, s.head, s.kl, s.teacher_entropy, s.student_entropy, s.teacher_max, s.student_max, s.teacher_distance, s.student_distance
        );
    }
}

/// Mean loss over fixed, non-overlapping validation windows.
pub fn validation_loss<B: Backend>(model: &mut Model<B>, val: &[u32], micro_batch: usize, windows_count: usize) -> f64 {
    let len = model.config.seq_len + 1;
    let n = windows_count.min(val.len() / len);
    assert!(n > 0, "validation shard shorter than one window");
    let (mut total, mut count) = (0.0, 0);
    for chunk in (0..n).collect::<Vec<_>>().chunks(micro_batch.max(1)) {
        let starts: Vec<usize> = chunk.iter().map(|i| i * len).collect();
        total += model.forward_backward(&windows(val, &starts, len), false, 1.0) * starts.len() as f64;
        count += starts.len();
    }
    total / count as f64
}

/// Mean validation loss per position range: ranges [0, 256), [256, 512), [512, 1024), ... (doubling, the last ends
/// at seq_len). Shows whether a model uses context beyond its attention window: positions far into the window can
/// only profit from what lies further back. Positions outside a range are ignored targets (one forward per range).
pub fn validation_by_position<B: Backend>(model: &mut Model<B>, val: &[u32], micro_batch: usize, windows_count: usize) -> Vec<(usize, usize, f64)> {
    let t = model.config.seq_len;
    let len = t + 1;
    let n = windows_count.min(val.len() / len);
    assert!(n > 0, "validation shard shorter than one window");
    let mut ranges = vec![(0, t.min(256))];
    while ranges.last().unwrap().1 < t {
        let end = ranges.last().unwrap().1;
        ranges.push((end, (end * 2).min(t)));
    }
    ranges
        .into_iter()
        .map(|(lo, hi)| {
            let (mut total, mut count) = (0.0, 0usize);
            for chunk in (0..n).collect::<Vec<_>>().chunks(micro_batch.max(1)) {
                let starts: Vec<usize> = chunk.iter().map(|i| i * len).collect();
                let ids = windows(val, &starts, len);
                let (mut inputs, mut targets) = (Vec::with_capacity(chunk.len() * t), Vec::with_capacity(chunk.len() * t));
                for wdw in ids.chunks(len) {
                    inputs.extend_from_slice(&wdw[..t]);
                    targets.extend(wdw[1..].iter().enumerate().map(|(i, &id)| if (lo..hi).contains(&i) { id } else { IGNORE_TARGET }));
                }
                let counted = chunk.len() * (hi - lo);
                total += model.forward_backward_targets(&inputs, &targets, false, 1.0) * counted as f64;
                count += counted;
            }
            (lo, hi, total / count as f64)
        })
        .collect()
}

pub fn pretrain<B: Backend>(backend: B, settings: &EngineTrainSettings) -> Result<(), Box<dyn std::error::Error>> {
    let train_files = shard_files(&settings.data_dir, "train")?;
    let val_files = shard_files(&settings.data_dir, "val")?;
    if train_files.is_empty() || val_files.is_empty() {
        return Err(format!("no train_*.bin / val_*.bin shards in {}", settings.data_dir.display()).into());
    }
    let val = read_shard(&val_files[0])?;

    let resume = settings.resume && file(&settings.checkpoint, ".params").exists();
    let (mut model, mut state, adam) = if resume {
        let (config, params, adam, state) = load_checkpoint(&settings.checkpoint)?;
        println!("Continuing {} at step {} (best validation loss {:?}, AdamW moments {})", settings.checkpoint.display(), state.step, state.best_val_loss, if adam.is_some() { "restored" } else { "new" });
        (Model::from_parameters(backend, config, &params), state, adam)
    } else if let Some(teacher) = &settings.distill_from {
        let (teacher_config, teacher_params, _, teacher_state) = load_checkpoint(teacher)?;
        if !teacher_config.hermitian_scores || teacher_config.hedgehog {
            return Err("distillation needs a teacher with Hermitian softmax scores (and without Hedgehog)".into());
        }
        let config = EngineConfig { hedgehog: true, ..teacher_config.clone() };
        let params = transfer_parameters(&teacher_config, &teacher_params, &config, 42)?;
        println!("Distilling Hedgehog feature maps from {} (step {}, best validation loss {:?}); the data continue at shard {}", teacher.display(), teacher_state.step, teacher_state.best_val_loss, teacher_state.shard);
        let mut model = Model::from_parameters(backend, config, &params);
        model.distill = true;
        let state = EngineTrainState { step: 0, best_val_loss: None, adam_step: 0, loss_scale: INITIAL_LOSS_SCALE, ..teacher_state };
        (model, state, None)
    } else {
        let mut config = settings.config.clone();
        // A new model takes the tokenizer and vocabulary of the shards (meta.json of prepare_pretrain.py).
        if let Ok(meta) = std::fs::read_to_string(settings.data_dir.join("meta.json")) {
            let meta: serde_json::Value = serde_json::from_str(&meta)?;
            if let (Some(tokenizer), Some(vocab)) = (meta["tokenizer"].as_str(), meta["vocab_size"].as_u64()) {
                if !tokenizer.ends_with("gtp_neox_tokenizer.json") {
                    config.tokenizer = tokenizer.to_string();
                }
                config.vocab_size = vocab as usize;
            }
        }
        // The teacher's vocabulary (Qwen3: 151936 rows, a little more than the tokenizer's 151669 tokens).
        if let Some(teacher) = &settings.teacher {
            let tc: EngineConfig = serde_json::from_str(&std::fs::read_to_string(file(teacher, ".json"))?)?;
            config.vocab_size = tc.vocab_size;
            if config.tokenizer.is_empty() {
                config.tokenizer = tc.tokenizer.clone();
            }
        }
        println!("Creating a new model: {:?}", config);
        (Model::new(backend, config, 42), EngineTrainState::default(), None)
    };
    if !settings.loss_scaling {
        state.loss_scale = 1.0;
    } else if state.loss_scale <= 1.0 {
        state.loss_scale = INITIAL_LOSS_SCALE;
    }
    let total = model.layout.total;
    let (mut m, mut v) = match &adam {
        Some(moments) => (model.backend.upload(&moments[..total]), model.backend.upload(&moments[total..])),
        None => (model.backend.zeros(total), model.backend.zeros(total)),
    };
    let (params_total, layer_params) = model.layout.parameter_counts();
    println!("{:.1} M parameters ({:.1} M in the transformer layers)", params_total as f64 / 1e6, layer_params as f64 / 1e6);
    if let Some(teacher_path) = &settings.teacher {
        let (tc, tp, _, ts) = load_checkpoint(teacher_path).map_err(|e| format!("teacher {}: {e}", teacher_path.display()))?;
        if tc.vocab_size != model.config.vocab_size {
            return Err(format!("teacher vocabulary {} differs from the model's {}", tc.vocab_size, model.config.vocab_size).into());
        }
        let mut teacher = Model::from_parameters(model.backend.sibling(), EngineConfig { seq_len: model.config.seq_len, window: model.config.seq_len.max(tc.window), ..tc }, &tp);
        drop(tp);
        // Reference: the teacher's own loss on the validation windows (one window per pass; frees its workspace).
        let teacher_val = validation_loss(&mut teacher, &val, 1, settings.eval_batches.min(8) * settings.batch_size.min(4));
        println!("Teacher {} (step {}): validation loss {teacher_val:.4}; distillation alpha {}", teacher_path.display(), ts.step, settings.teacher_alpha);
        model.teacher = Some(Box::new(teacher));
        model.teacher_alpha = settings.teacher_alpha;
    }

    // Long sequences: recompute the FFN activations in the backward pass instead of keeping them for every layer
    // (RECOMPUTE_FFN=0/1 overrides; by default from 16384 tokens per micro-batch).
    let micro_rows = settings.micro_batch.clamp(1, settings.batch_size) * model.config.seq_len;
    model.recompute_ffn = std::env::var("RECOMPUTE_FFN").ok().map_or(micro_rows >= 16384, |v| v == "1");
    if model.recompute_ffn {
        println!("FFN activations are recomputed in the backward pass ({micro_rows} tokens per micro-batch)");
    }
    let len = model.config.seq_len + 1;
    if resume {
        let start = validation_loss(&mut model, &val, settings.micro_batch.clamp(1, settings.batch_size), settings.eval_batches * settings.batch_size);
        println!("step {}: VALIDATION LOSS {:.4}  (start)", state.step, start);
    }
    // In distillation the loss is the KL divergence of the attention weights; only the feature maps have gradients,
    // and without weight decay AdamW leaves every other parameter exactly as it is.
    let (weight_decay, loss_name) = if model.distill { (0.0, "DISTILLATION KL") } else { (0.01, "VALIDATION LOSS") };
    if state.window.is_none() {
        // A checkpoint of the earlier random sampling: its shard has been used, the next one starts.
        state.shard += 1;
        state.window = Some(0);
        println!("Checkpoint without a window position: continuing with shard {}", state.shard);
    }
    let started = Instant::now();
    let first_step = state.step;
    let last_step = settings.total_steps.map_or(first_step + settings.steps, |total| total.max(first_step));
    let mut shard_tokens = read_shard(&train_files[state.shard % train_files.len()])?;
    let mut order = window_order(state.shard, shard_tokens.len() / len);
    let largest = shard_tokens.iter().chain(val.iter()).copied().max().unwrap_or(0) as usize;
    if largest >= model.config.vocab_size {
        return Err(format!("token id {largest} in the shards, but the model has a vocabulary of {} (shards of another tokenizer?)", model.config.vocab_size).into());
    }
    println!("{} train shards, {} validation tokens; steps {}..{}, batch {} x {} tokens, micro-batch {}", train_files.len(), val.len(), first_step, last_step, settings.batch_size, model.config.seq_len, settings.micro_batch);

    let mut history = std::fs::OpenOptions::new().create(true).append(true).open({
        if let Some(parent) = settings.checkpoint.parent() {
            std::fs::create_dir_all(parent)?;
        }
        file(&settings.checkpoint, if model.distill { ".distill.csv" } else { ".history.csv" })
    })?;
    if model.distill {
        print_distill_report(&mut model, &val, 8, "before");
    }
    let (mut loss_sum, mut loss_count, mut window_started) = (0.0, 0usize, Instant::now());
    let (mut norm_sum, mut norm_max, mut skipped) = (0.0f64, 0.0f64, 0usize);
    let mut clean_steps = 0usize;
    let micro = settings.micro_batch.clamp(1, settings.batch_size);

    for step in first_step..last_step {
        let mut position = state.window.unwrap_or(0);
        if position + settings.batch_size > order.len() {
            state.shard += 1;
            shard_tokens = read_shard(&train_files[state.shard % train_files.len()])?;
            order = window_order(state.shard, shard_tokens.len() / len);
            position = 0;
        }
        let starts: Vec<usize> = order[position..position + settings.batch_size].iter().map(|w| w * len).collect();
        state.window = Some(position + settings.batch_size);
        let lr = match settings.total_steps {
            Some(total) => learning_rate(step, settings.learning_rate, settings.warmup_steps, total.max(settings.warmup_steps + 1)),
            None => learning_rate(step - first_step, settings.learning_rate, settings.warmup_steps, settings.steps.max(settings.warmup_steps + 1)),
        };

        // Gradients of the batch mean loss, summed over micro-batches (each weighted by its share of the batch).
        model.zero_grads();
        let mut loss = 0.0;
        for chunk in starts.chunks(micro) {
            let weight = chunk.len() as f32 / starts.len() as f32;
            loss += model.forward_backward(&windows(&shard_tokens, chunk, len), true, weight * state.loss_scale) * weight as f64;
        }
        let squares = model.backend.sum_squares(&model.grads, total);
        let norm = squares.sqrt() / state.loss_scale as f64;
        state.step = step + 1;
        state.tokens_seen += (settings.batch_size * model.config.seq_len) as u64;
        if !norm.is_finite() || !loss.is_finite() {
            // Overflow in the scaled f16 gradients (or a diverged step): nothing is applied.
            skipped += 1;
            clean_steps = 0;
            if settings.loss_scaling && state.loss_scale > 1.0 {
                state.loss_scale /= 2.0;
            }
            println!("step {}: skipped (loss {loss}, gradient norm {norm}), loss scale now {}", state.step, state.loss_scale);
        } else {
            let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
            state.adam_step += 1;
            model.backend.adamw(&mut model.params, &model.grads, &mut m, &mut v, total, lr as f32, 0.9, 0.95, 1e-8, weight_decay, (clip / state.loss_scale as f64) as f32, state.adam_step);
            model.refresh_blocks();
            loss_sum += loss;
            loss_count += 1;
            norm_sum += norm;
            norm_max = norm_max.max(norm);
            clean_steps += 1;
            if settings.loss_scaling && clean_steps % LOSS_SCALE_GROWTH_INTERVAL == 0 && state.loss_scale < 65536.0 * 16.0 {
                state.loss_scale *= 2.0;
            }
        }

        if state.step % settings.log_every == 0 && loss_count > 0 {
            let tokens_per_s = (loss_count * settings.batch_size * model.config.seq_len) as f64 / window_started.elapsed().as_secs_f64();
            println!(
                "[{:6.2} h] step {}  loss {:.4}  lr {:.2e}  grad norm {:.2} (max {:.2})  {:.0} tokens/s  {:.1} M tokens seen{}",
                started.elapsed().as_secs_f64() / 3600.0,
                state.step,
                loss_sum / loss_count as f64,
                lr,
                norm_sum / loss_count as f64,
                norm_max,
                tokens_per_s,
                state.tokens_seen as f64 / 1e6,
                if settings.loss_scaling { format!("  loss scale {}  skipped {}", state.loss_scale, skipped) } else { String::new() }
            );
            (loss_sum, loss_count, window_started, norm_sum, norm_max, skipped) = (0.0, 0, Instant::now(), 0.0, 0.0, 0);
        }

        let out_of_time = settings.max_hours.is_some_and(|h| started.elapsed().as_secs_f64() >= h * 3600.0);
        if state.step % settings.eval_every == 0 || state.step == last_step || out_of_time {
            let val_loss = validation_loss(&mut model, &val, micro, settings.eval_batches * settings.batch_size);
            writeln!(history, "{},{:.6},{:.6}", state.step, val_loss, lr)?;
            if state.best_val_loss.is_none_or(|best| val_loss < best) {
                state.best_val_loss = Some(val_loss);
                if model.distill {
                    // The fine-tuning continues from here as a new run (step 0, new AdamW moments, no best loss yet).
                    let next = EngineTrainState { step: 0, best_val_loss: None, adam_step: 0, ..state.clone() };
                    save_checkpoint(&model, &settings.checkpoint, None, &next)?;
                    let _ = std::fs::remove_file(file(&settings.checkpoint, ".adam"));
                } else {
                    save_checkpoint(&model, &settings.checkpoint, Some((&m, &v)), &state)?;
                }
                println!("step {}: {loss_name} {:.4}  (new best, saved {})", state.step, val_loss, settings.checkpoint.display());
            } else {
                println!("step {}: {loss_name} {:.4}  (best {:.4}, not saved)", state.step, val_loss, state.best_val_loss.unwrap_or(f64::NAN));
            }
        }
        if out_of_time {
            println!("Time limit of {:.1} h reached at step {}.", settings.max_hours.unwrap_or(0.0), state.step);
            break;
        }
    }
    if model.distill {
        print_distill_report(&mut model, &val, 8, "after");
    } else {
        let ranges = validation_by_position(&mut model, &val, micro, settings.eval_batches * settings.batch_size);
        let text: Vec<String> = ranges.iter().map(|(lo, hi, loss)| format!("{lo}-{hi}: {loss:.4}")).collect();
        println!("step {}: VALIDATION LOSS BY POSITION (window {}, seq_len {}) | {}", state.step, model.config.window, model.config.seq_len, text.join(" | "));
    }
    println!("done: best validation loss {:?}", state.best_val_loss);
    Ok(())
}
