use std::env;
use std::io::{self, Write};
use std::sync::Mutex;

use actix_web::{web, App, HttpResponse, HttpServer, Responder};
use neural_networks::neural_networks::network_types::neural_network_generic::NeuralNetwork;
use neural_networks::neural_networks::network_types::transformer::transformer_network::MAX_GENERATED_TOKENS;
use neural_networks::neural_networks::spectral_model::data::DataSource;
use neural_networks::neural_networks::spectral_model::sample::{sample_from_checkpoint, DEFAULT_SAMPLE_STEPS};
use neural_networks::neural_networks::spectral_model::train::SPECTRAL_CHECKPOINT;
use neural_networks::neural_networks::training::qa_datasets::{qa_records_from, split_squad_file, DEFAULT_PART_MB, QA_DATASET_DIR};
use neural_networks::neural_networks::training::train_spectral::{generate_spectral_png, spectral_model_info, train_spectral, SpectralTrainSettings};
use neural_networks::neural_networks::training::train_transformer::{
    compute_device, generate, generate_with, load_model, model_info, qa_examples, train_model, ExampleSplit, ModelKind, TrainSettings, ALL_RECORDS,
    DEFAULT_LEARNING_RATE,
};
use neural_networks::neural_networks::training::training_progress::{request_training_stop, training_progress};
use neural_networks::utils::string::maybe_fix_encoding;
use serde::Deserialize;
use tera::{Context, Tera};

const USAGE: &str = "\
Usage: wav-transformer <command> [arguments]

Language model (RM transformer; Vec transformer with the -vec commands):
  train [epochs] [batches|all] [batch_size] [new|resume] [learning_rate]
                                                       train (default: 100 all 16 new 0.0003; 'resume' continues
                                                       the saved model)
  train-vec [epochs] [batches|all] [batch_size] [new|resume] [learning_rate]
  predict [text and question]                          generate an answer (asks for the input if none is given)
  predict-vec [text]
  split-qa <squad.json> <name> [part_mb]               split a SQuAD-format dataset (e.g. GermanQuAD) into parts of
                                                       part_mb MB (default 10) in datasets/qa/; training uses all files there

GPU language model (build with --features candle, on a GPU --features candle-cuda):
  pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window]
                                                       pretrain on token shards of kaggle/prepare_pretrain.py
                                                       (default: 20000 16 0.0006 new 256); checkpoint
                                                       STORAGE/candle_lm.safetensors, only a better model is saved
  lm-generate [max_tokens] <text>                      greedy continuation of a text with the pretrained model

Own GPU engine (hand-written backward pass; on a GPU build with --features gpu-engine, else it runs on the CPU):
  engine-pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window] [f16|f32]
                                                       pretrain on token shards of kaggle/prepare_pretrain.py
                                                       (default: 20000 16 0.0003 new 256 f16); checkpoint
                                                       STORAGE/engine_lm.*, only a better model is saved
                                                       (DISTILL_FROM=<teacher prefix> with new: distil Hedgehog
                                                       feature maps from a softmax model, then fine-tune with resume)
  engine-bench [micro_batch] [f16|f32] [steps]       training speed of the default model on random tokens
  engine-recall <arch> [steps] [seq_len] [window] [pairs] [blocks]
                                                     MQAR recall test of a small model of the architecture: finds it
                                                     values far outside its window? (default 2000 128 8 8; window 0 =
                                                     full attention; GPU if built with gpu-engine)
  engine-gpu-check [arch]                            loss and gradients of a small model of the architecture
                                                     (default: ENGINE_ARCH, else new) on the GPU against the CPU
  engine-generate [--tokens N] [--temperature T] [--top-k K] [--penalty P] [--seed S] [--cpu] <text>
                                                     continue a text with the engine model (STORAGE/engine_lm)
  engine-finetune [qa folder] [epochs] [learning_rate] [f16|f32]
                                                     fine-tune STORAGE/engine_lm on GermanQuAD -> STORAGE/engine_qa
  qwen-generate <model dir> [--tokens N] [--precision f32|int8] [--raw] <text>
                                                     Qwen3 checkpoint of Hugging Face (config.json, model.safetensors,
                                                     tokenizer.json) on the CPU: answer a chat message (--raw: continue
                                                     the text); greedy, key/value cache
  qwen-import <model dir> <checkpoint prefix> [seq_len]
                                                     Qwen3 checkpoint -> engine checkpoint (real model with GQA,
                                                     QK norm, tied head) for training and fine-tuning
  chat-tune <data dir> [f16|f32]                     instruction fine-tuning of an imported Qwen3 model on
                                                     train.jsonl / test.jsonl (chat messages); env BASE_MODEL,
                                                     CHECKPOINT, ROWS, ACCUMULATION, EPOCHS, LEARNING_RATE, MAX_HOURS
  qwen-export <checkpoint prefix> <original dir> <out dir> [bf16]
                                                     engine checkpoint -> Hugging Face folder (f32 or bf16 safetensors)
  qwen-engine-check <checkpoint prefix> <reference dir>
                                                     logits of the engine model (CPU) against the reference
  qwen-check <model dir> <reference dir> [f32|int8]  logits against logits.bin / ref.json of the reference
  engine-qa <context file> <question>               answer a question about a text with STORAGE/engine_qa
                                                       (no data needed; default: 4 f16 5)

Spectral flow (image model):
  spectral-train [steps] [size] [gray|rgb] [mnist|<image folder>] [new]
                                                       train (default: 100000 32 gray mnist; continues the saved
                                                       model unless 'new', a continued model keeps its size/colour)
  spectral-sample [ckpt] [out.png] [count] [seed] [steps] [scale]

Environment: TRAIN_MAX_HOURS=<hours> stops train / train-vec / pretrain after that time (the best model stays saved).

Web UI:
  server                                               http://localhost:7860 (also started without a command)";

#[actix_web::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "cuda")]
    {
        // cudarc loads the CUDA DLLs (nvcuda, cublas64_12, ...) at runtime via PATH,
        // so no CUDA_PATH / CUDA_LIBRARY_PATH is needed at build time.
        // Initializes the GPU used by every complex matmul (prints the reason if it falls back to CPU).
        let gpu_available = neural_networks::neural_networks::utils::gpu_matmul::GPU_MATMUL.lock().map(|gpu| gpu.is_some()).unwrap_or(false);
        if gpu_available {
            println!("CUDA initialized successfully 🚀 - all complex matmuls run on the GPU");
        } else {
            println!("CUDA not available. Falling back to CPU");
        }
    }

    #[cfg(not(any(feature = "cuda", feature = "gpu-engine")))]
    println!("Running in CPU mode");

    let args: Vec<String> = env::args().collect();

    match args.get(1).map(String::as_str) {
        Some("train") => {
            let settings = train_settings(&args)?;
            schedule_training_time_limit();
            train_model(ModelKind::Rm, settings);
        }
        Some("train-vec") => {
            let settings = train_settings(&args)?;
            schedule_training_time_limit();
            train_model(ModelKind::Vec, settings);
        }
        Some("split-qa") => split_qa(&args)?,
        #[cfg(feature = "candle")]
        Some("pretrain") => pretrain_command(&args)?,
        Some("engine-pretrain") => engine_pretrain_command(&args)?,
        Some("engine-bench") => engine_bench_command(&args)?,
        Some("engine-recall") => engine_recall_command(&args)?,
        Some("engine-genbench") => engine_genbench_command(&args)?,
        Some("engine-decode-eval") => engine_decode_eval_command(&args)?,
        Some("engine-gpu-check") => engine_gpu_check_command(&args)?,
        Some("engine-generate") => engine_generate_command(&args)?,
        Some("engine-finetune") => engine_finetune_command(&args)?,
        Some("engine-qa") => engine_qa_command(&args)?,
        Some("qwen-check") => qwen_check_command(&args)?,
        Some("qwen-generate") => qwen_generate_command(&args)?,
        Some("qwen-import") => qwen_import_command(&args)?,
        Some("chat-tune") => chat_tune_command(&args)?,
        Some("qwen-export") => qwen_export_command(&args)?,
        Some("qwen-engine-check") => qwen_engine_check_command(&args)?,
        #[cfg(feature = "candle")]
        Some("lm-generate") => lm_generate_command(&args)?,
        Some("predict") => predict(ModelKind::Rm, &args)?,
        Some("predict-vec") => predict(ModelKind::Vec, &args)?,
        // Spectral Flow: see documentation/spectral_transformer.txt
        Some("spectral-train") => {
            train_spectral(spectral_train_settings(&args)?)?;
        }
        // spectral-sample [ckpt] [out.png] [count] [seed] [steps] [scale]
        //
        // `count` samples are laid out in a roughly square grid; each tile
        // is an independent draw, not a variation on one image. The model
        // is unconditional, so which digit appears is decided by the noise.
        // `count 1` gives a single 28x28 digit.
        Some("spectral-sample") => {
            let ckpt = args.get(2).cloned().unwrap_or_else(|| SPECTRAL_CHECKPOINT.to_string());
            let out = args.get(3).cloned().unwrap_or_else(|| "STORAGE/spectral_flow/sample.png".to_string());
            let count: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
            // Default seed: fresh digits on every run; the seed is printed so a sample can be reproduced.
            let seed: u64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or_else(default_seed);
            // Integration steps of the sampler's ODE solve: 16 is coarse, 64 is usually visibly cleaner.
            let steps: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_SAMPLE_STEPS);
            // Pixel upscale; 0 = automatic.
            let scale: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0);
            let cols = (count as f64).sqrt().ceil() as usize;
            let rows = count.div_ceil(cols);
            sample_from_checkpoint(&ckpt, rows, cols, steps, seed, &out, scale)?;
            println!("Wrote {out} ({count} sample(s), {rows}x{cols} grid, seed {seed}, {steps} integration steps)");
        }
        Some("server") | None => start_server().await?,
        Some(command) => {
            println!("Unknown command: {}\n\n{}", command, USAGE);
        }
    }

    Ok(())
}

/// `[epochs] [batches|all] [batch_size] [new|resume] [learning_rate]` after the command;
/// default: 100 epochs, all records, batch size 16, new model, `DEFAULT_LEARNING_RATE`.
fn train_settings(args: &[String]) -> Result<TrainSettings, String> {
    let epochs: usize = args.get(2).map(|a| a.parse().map_err(|_| format!("epochs must be a number: {}", a))).transpose()?.unwrap_or(100);
    let num_batches: usize = match args.get(3).map(String::as_str) {
        None | Some("all") => ALL_RECORDS,
        Some(n) => n.parse().map_err(|_| format!("batches must be a number or 'all': {}", n))?,
    };
    let batch_size: usize = args.get(4).map(|a| a.parse().map_err(|_| format!("batch_size must be a number: {}", a))).transpose()?.unwrap_or(16);
    let resume = match args.get(5).map(String::as_str) {
        None | Some("new") => false,
        Some("resume") => true,
        Some(other) => return Err(format!("expected 'new' or 'resume': {}", other)),
    };
    let learning_rate: f64 = args.get(6).map(|a| a.parse().map_err(|_| format!("learning_rate must be a number: {}", a))).transpose()?.unwrap_or(DEFAULT_LEARNING_RATE);
    if !(learning_rate > 0.0 && learning_rate < 1.0) {
        return Err(format!("learning_rate must be between 0 and 1: {}", learning_rate));
    }
    Ok(TrainSettings { epochs, num_batches, batch_size, resume, learning_rate })
}

/// `[steps] [size] [gray|rgb] [mnist|<image folder>] [new]` after `spectral-train`.
fn spectral_train_settings(args: &[String]) -> Result<SpectralTrainSettings, String> {
    let steps: usize = args.get(2).map(|a| a.parse().map_err(|_| format!("steps must be a number: {}", a))).transpose()?.unwrap_or(100_000);
    let size: usize = args.get(3).map(|a| a.parse().map_err(|_| format!("size must be a number: {}", a))).transpose()?.unwrap_or(32);
    if !size.is_power_of_two() || !(32..=512).contains(&size) {
        return Err(format!("size must be 32, 64, 128, 256 or 512: {}", size));
    }
    let channels = match args.get(4).map(String::as_str) {
        None | Some("gray") | Some("grey") => 1,
        Some("rgb") => 3,
        Some(other) => return Err(format!("colour must be 'gray' or 'rgb': {}", other)),
    };
    let data = match args.get(5).map(String::as_str) {
        None | Some("mnist") => DataSource::Mnist,
        Some(folder) => DataSource::Folder(folder.to_string()),
    };
    let resume = args.get(6).map(String::as_str) != Some("new");
    Ok(SpectralTrainSettings { steps, size, channels, data, batch_size: None, max_images: None, resume })
}

/// With `TRAIN_MAX_HOURS` set (e.g. 11 on Kaggle, which ends a session after 12 h), the training stops after the
/// batch that runs when the time is up; the best model stays saved, as after Stop in the web UI.
fn schedule_training_time_limit() {
    let Some(hours) = env::var("TRAIN_MAX_HOURS").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|h| *h > 0.0) else {
        return;
    };
    println!("Training stops after {} h (TRAIN_MAX_HOURS).", hours);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs_f64(hours * 3600.0));
        println!("Time limit of {} h reached: stopping after the current batch.", hours);
        request_training_stop();
    });
}

/// `split-qa <squad.json> <name> [part_mb]`: writes the dataset as `datasets/qa/<name>_001.json`, ... (each a complete SQuAD file).
fn split_qa(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (Some(input), Some(name)) = (args.get(2), args.get(3)) else {
        return Err("usage: split-qa <squad.json> <name> [part_mb]".into());
    };
    let part_mb: usize = args.get(4).map(|a| a.parse().map_err(|_| format!("part_mb must be a number: {}", a))).transpose()?.unwrap_or(DEFAULT_PART_MB);
    let parts = split_squad_file(std::path::Path::new(input), std::path::Path::new(QA_DATASET_DIR), name, part_mb * 1024 * 1024)?;
    let questions = qa_records_from(std::path::Path::new(QA_DATASET_DIR))?.len();
    println!("Wrote {} part(s) to {}/ ({} questions in that folder now).", parts.len(), QA_DATASET_DIR, questions);
    Ok(())
}

/// Generates an answer for the text after the command, or for a text read from the terminal.
/// pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window]
#[cfg(feature = "candle")]
fn pretrain_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::candle_model::train::{pretrain, PretrainSettings};
    let data_dir = args.get(2).ok_or("usage: pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window]")?;
    let mut settings = PretrainSettings::new(data_dir);
    if let Some(steps) = args.get(3) {
        settings.steps = steps.parse()?;
    }
    if let Some(batch) = args.get(4) {
        settings.batch_size = batch.parse()?;
    }
    if let Some(lr) = args.get(5) {
        settings.learning_rate = lr.parse()?;
    }
    settings.resume = args.get(6).is_some_and(|m| m == "resume");
    if let Some(window) = args.get(7) {
        settings.config.window = window.parse()?;
    }
    pretrain(&settings)?;
    Ok(())
}

/// engine-pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window] [f16|f32]
fn engine_pretrain_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::train::EngineTrainSettings;
    let data_dir = args.get(2).ok_or("usage: engine-pretrain <shard folder> [steps] [batch_size] [learning_rate] [new|resume] [window] [f16|f32]")?;
    let mut settings = EngineTrainSettings::new(data_dir);
    if let Some(steps) = args.get(3) {
        settings.steps = steps.parse()?;
    }
    if let Some(batch) = args.get(4) {
        settings.batch_size = batch.parse()?;
    }
    if let Some(lr) = args.get(5) {
        settings.learning_rate = lr.parse()?;
    }
    settings.resume = args.get(6).is_some_and(|m| m == "resume");
    // Architecture of a new model: ENGINE_ARCH = rm | rm-pos | complex-v | new (default: new).
    if let Ok(arch) = std::env::var("ENGINE_ARCH") {
        settings.config = neural_networks::neural_networks::gpu_engine::model::EngineConfig::preset(&arch).ok_or_else(|| format!("unknown ENGINE_ARCH {arch} (see EngineConfig::preset)"))?;
    }
    if let Some(window) = args.get(7).filter(|w| w.as_str() != "-") {
        settings.config.window = window.parse()?;
    }
    // SEQ_LEN: training length of a new model (default 512); the attention window stays as set above, so a longer
    // sequence gives the mixers (wavelet, Bayes) context beyond the attention window.
    if let Some(seq_len) = std::env::var("SEQ_LEN").ok().filter(|s| !s.is_empty() && s != "-") {
        if settings.resume {
            println!("SEQ_LEN ignored when resuming (the checkpoint keeps its length)");
        } else {
            settings.config.seq_len = seq_len.parse()?;
        }
    }
    // Smaller models (CPU experiments): WIDTH (heads keep head_dim 64, FFN 4 x width) and LAYERS of a new model.
    let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
    if !settings.resume {
        if let Some(width) = env("WIDTH") {
            settings.config.width = width;
            settings.config.heads = (width / 64).max(1);
            settings.config.ffn_hidden = 4 * width;
        }
        if let Some(layers) = env("LAYERS") {
            settings.config.layers = layers;
        }
    }
    // ENGINE_CHECKPOINT: path prefix of the checkpoint (several runs side by side); EVAL_EVERY: validation interval.
    if let Ok(prefix) = std::env::var("ENGINE_CHECKPOINT") {
        settings.checkpoint = prefix.into();
    }
    if let Some(every) = env("EVAL_EVERY") {
        settings.eval_every = every;
    }
    if !settings.resume {
        println!("Architecture of a new model: {:?}", settings.config);
    }
    let half = args.get(8).is_none_or(|p| p != "f32");
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        let backend = CudaBackend::new(0, if half { Precision::F16 } else { Precision::F32 })?;
        println!("GPU: {} ({} GEMMs)", backend.device_name(), if half { "f16 tensor-core" } else { "f32" });
        settings.loss_scaling = half;
        neural_networks::neural_networks::gpu_engine::train::pretrain(backend, &settings)?;
    }
    #[cfg(not(feature = "gpu-engine"))]
    {
        let _ = half;
        println!("Built without the feature gpu-engine: training on the CPU (f32).");
        neural_networks::neural_networks::gpu_engine::train::pretrain(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, &settings)?;
    }
    Ok(())
}

/// engine-gpu-check [arch]: a small model of the architecture on the GPU against the CPU (fails on a difference).
fn engine_gpu_check_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::model::EngineConfig;
    let arch = args.get(2).cloned().or_else(|| std::env::var("ENGINE_ARCH").ok()).unwrap_or_else(|| "new".into());
    let mut config = EngineConfig::preset(&arch).ok_or_else(|| format!("unknown architecture {arch}"))?;
    // With DISTILL_FROM (distillation run): the distillation pass of the architecture with Hedgehog feature maps.
    let distill = std::env::var("DISTILL_FROM").is_ok_and(|p| !p.is_empty());
    config.hedgehog |= distill;
    #[cfg(feature = "gpu-engine")]
    {
        let report = neural_networks::neural_networks::gpu_engine::check::gpu_check(&config, 1e-4, distill)?;
        println!("GPU check of {arch}{}: OK. {report}", if distill { " (distillation)" } else { "" });
        if std::env::var("TEACHER").is_ok_and(|p| !p.is_empty()) {
            let report = neural_networks::neural_networks::gpu_engine::check::teacher_check(&config, 1e-4)?;
            println!("GPU check of {arch} with a teacher: OK. {report}");
        }
        Ok(())
    }
    #[cfg(not(feature = "gpu-engine"))]
    {
        let _ = config;
        Err("built without the feature gpu-engine: no GPU to check".into())
    }
}

/// engine-bench [micro_batch] [f16|f32] [steps]: forward + backward + AdamW of the default model on random tokens.
fn engine_bench_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{backend::Backend, model::{EngineConfig, Model}};
    let micro: usize = args.get(2).map(|m| m.parse()).transpose()?.unwrap_or(4);
    let half = args.get(3).is_none_or(|p| p != "f32");
    let steps: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(5);
    fn run<B: Backend>(backend: B, micro: usize, steps: usize) {
        // ENGINE_ARCH picks a preset; SEQ_LEN, WIDTH (heads keep hd = 64), LAYERS, FFN, VOCAB override it.
        let mut config = std::env::var("ENGINE_ARCH").ok().map(|a| EngineConfig::preset(&a).unwrap_or_else(|| panic!("unknown ENGINE_ARCH {a}"))).unwrap_or_default();
        let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(seq_len) = env("SEQ_LEN") { config.seq_len = seq_len; }
        if let Some(width) = env("WIDTH") { config.width = width; config.heads = (width / 64).max(1); config.ffn_hidden = 4 * width; }
        if let Some(layers) = env("LAYERS") { config.layers = layers; }
        if let Some(ffn) = env("FFN") { config.ffn_hidden = ffn; }
        if let Some(vocab) = env("VOCAB") { config.vocab_size = vocab; }
        println!("{config:?}");
        let t = config.seq_len;
        let mut model = Model::new(backend, config.clone(), 1);
        let (mut m, mut v) = (model.backend.zeros(model.layout.total), model.backend.zeros(model.layout.total));
        let mut seed = 7u64;
        let ids: Vec<u32> = (0..micro * (t + 1))
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) % config.vocab_size as u64) as u32
            })
            .collect();
        let mut step = |i: u64| -> f64 {
            model.zero_grads();
            let loss = model.forward_backward(&ids, true, 1.0);
            let total = model.layout.total;
            let finite = model.backend.sum_squares(&model.grads, total).is_finite(); // also waits for the GPU
            model.backend.adamw(&mut model.params, &model.grads, &mut m, &mut v, total, 1e-4, 0.9, 0.95, 1e-8, 0.01, 1.0, i);
            model.refresh_blocks();
            assert!(finite && loss.is_finite(), "non-finite loss or gradient");
            loss
        };
        println!("micro-batch {micro} x {t} tokens, warm-up step ...");
        step(1);
        let started = std::time::Instant::now();
        for i in 0..steps {
            let loss = step(i as u64 + 2);
            println!("  step {}: loss {loss:.4}", i + 1);
        }
        let seconds = started.elapsed().as_secs_f64() / steps as f64;
        println!("{:.3} s per micro-batch = {:.0} tokens/s (a batch of 16 sequences: {:.2} s per step)", seconds, (micro * t) as f64 / seconds, seconds * 16.0 / micro as f64);
    }
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        let backend = CudaBackend::new(0, if half { Precision::F16 } else { Precision::F32 })?;
        println!("GPU: {} ({} GEMMs)", backend.device_name(), if half { "f16 tensor-core" } else { "f32" });
        run(backend, micro, steps);
    }
    #[cfg(not(feature = "gpu-engine"))]
    {
        let _ = half;
        println!("Built without the feature gpu-engine: CPU (f32).");
        run(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, micro, steps);
    }
    Ok(())
}

/// engine-genbench [arch] [contexts...]: CPU time of one generated token (`next_token_logits` plus sampling) of a
/// random model of the architecture (default bayes-triple-delta, seq_len 2048) at the given context lengths, and of
/// the cached decoding (PREC = f32 | f16 | int8: precision of its weights).
fn engine_genbench_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{
        cpu::CpuBackend,
        generate::{sample, SamplingSettings},
        model::{EngineConfig, Model},
    };
    let arch = args.get(2).cloned().unwrap_or_else(|| "bayes-triple-delta".into());
    let mut config = EngineConfig::preset(&arch).ok_or_else(|| format!("unknown architecture {arch}"))?;
    config.seq_len = std::env::var("SEQ_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    if let Some(vocab) = std::env::var("VOCAB").ok().and_then(|v| v.parse().ok()) {
        config.vocab_size = vocab;
    }
    let contexts: Vec<usize> = if args.len() > 3 { args[3..].iter().map(|c| c.parse()).collect::<Result<_, _>>()? } else { vec![64, 512, 2048] };
    println!("{arch}: vocab {}, seq_len {}, {} threads", config.vocab_size, config.seq_len, rayon::current_num_threads());
    let vocab = config.vocab_size;
    let mut model = Model::new(CpuBackend, config, 1);
    if let Ok(precision) = std::env::var("PREC") {
        model.set_decode_precision(precision.parse::<neural_networks::neural_networks::gpu_engine::model::decode::DecodePrecision>()?);
        println!("cached decoding with {:?} weights", model.decode_precision());
    }
    let ids: Vec<u32> = (0..*contexts.iter().max().unwrap_or(&1)).map(|i| ((i as u64 * 2654435761) % vocab as u64) as u32).collect();
    let settings = SamplingSettings::default();
    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(1);
    for &n in &contexts {
        let _ = model.next_token_logits(&ids[..n]);
        let reps = 3;
        let started = std::time::Instant::now();
        let mut logits = Vec::new();
        for _ in 0..reps {
            logits = model.next_token_logits(&ids[..n]);
        }
        let forward = started.elapsed().as_secs_f64() / reps as f64;
        let started = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(sample(&logits, &settings, &mut rng));
        }
        let sampling = started.elapsed().as_secs_f64() / reps as f64;
        println!("  context {n:>5}: forward + head {:>8.1} ms, sampling (top-k {}) {:>6.2} ms -> {:.2} tokens/s", forward * 1e3, settings.top_k, sampling * 1e3, 1.0 / (forward + sampling));
        if model.config.decode_unsupported().is_none() && n < model.config.seq_len {
            // Cached decoding: prefill the context once, then one row per token.
            let started = std::time::Instant::now();
            let (mut cache, _) = model.decode_prefill(&ids[..n]);
            let prefill = started.elapsed().as_secs_f64();
            let steps = 20.min(model.config.seq_len - n);
            let started = std::time::Instant::now();
            for i in 0..steps {
                let logits = model.decode_step(&mut cache, ids[(n + i) % ids.len()]);
                std::hint::black_box(sample(&logits, &settings, &mut rng));
            }
            let step = started.elapsed().as_secs_f64() / steps as f64;
            println!("                  cached: prefill {:>8.1} ms, then {:>6.1} ms per token -> {:.1} tokens/s", prefill * 1e3, step * 1e3, 1.0 / step);
        }
    }
    Ok(())
}

/// engine-decode-eval <checkpoint prefix> <val shard> [windows] [length] [precisions...]: mean cross-entropy of a
/// trained model with the cached CPU decoding (every token through decode_step) per weight precision (f32, f16,
/// int8), how often the most likely token agrees with f32, and the time per token.
fn engine_decode_eval_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{
        cpu::CpuBackend,
        model::{decode::DecodePrecision, Model},
        train::{load_checkpoint, read_shard},
    };
    let usage = "engine-decode-eval <checkpoint prefix> <val shard> [windows] [length] [precisions...]";
    let prefix = args.get(2).ok_or(usage)?;
    let shard = args.get(3).ok_or(usage)?;
    let windows: usize = args.get(4).map(|v| v.parse()).transpose()?.unwrap_or(4);
    let length: usize = args.get(5).map(|v| v.parse()).transpose()?.unwrap_or(512);
    let precisions: Vec<DecodePrecision> = if args.len() > 6 { args[6..].iter().map(|p| p.parse()).collect::<Result<_, _>>()? } else { vec![DecodePrecision::F32, DecodePrecision::F16, DecodePrecision::Int8] };
    let (config, params, _, state) = load_checkpoint(std::path::Path::new(prefix))?;
    let val = read_shard(std::path::Path::new(shard))?;
    let length = length.min(config.seq_len);
    println!("model: step {}, best validation loss {:?}; {windows} windows x {length} tokens", state.step, state.best_val_loss);
    let mut model = Model::from_parameters(CpuBackend, config, &params);
    let stride = (val.len() - length - 1) / windows.max(1);
    let mut reference: Vec<usize> = Vec::new();
    for precision in precisions {
        model.set_decode_precision(precision);
        let (mut loss, mut count, mut agree, mut argmaxes) = (0.0f64, 0usize, 0usize, Vec::new());
        let started = std::time::Instant::now();
        for wnd in 0..windows {
            let ids: Vec<u32> = val[wnd * stride..wnd * stride + length + 1].iter().map(|&t| t as u32).collect();
            let (mut cache, mut logits) = model.decode_prefill(&ids[..1]);
            for t in 1..=length {
                let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
                let log_sum = logits.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max;
                loss += log_sum - logits[ids[t] as usize] as f64;
                count += 1;
                argmaxes.push(logits.iter().enumerate().fold(0, |best, (i, v)| if *v > logits[best] { i } else { best }));
                if t < length {
                    logits = model.decode_step(&mut cache, ids[t]);
                }
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        if reference.is_empty() {
            reference = argmaxes.clone();
        }
        agree += argmaxes.iter().zip(&reference).filter(|(a, b)| a == b).count();
        println!("  {precision:?}: loss {:.4} over {count} tokens, top-1 equal to the first precision {:.2} %, {:.1} ms per token", loss / count as f64, 100.0 * agree as f64 / count as f64, 1e3 * seconds / count as f64);
    }
    Ok(())
}

/// engine-recall <arch> [steps] [seq_len] [window] [pairs] [blocks] [seed]: MQAR recall of a small model of the architecture.
fn engine_recall_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{backend::Backend, recall::{recall_config, train_recall, RecallSettings, BUCKETS, VALUES}};
    let arch = args.get(2).ok_or("engine-recall <arch> [steps] [seq_len] [window] [pairs] [blocks] [seed]")?.clone();
    let num = |i: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> { Ok(args.get(i).map(|v| v.parse()).transpose()?.unwrap_or(default)) };
    let (steps, seq_len, window, pairs, blocks) = (num(3, 2000)?, num(4, 128)?, num(5, 8)?, num(6, 8)?, num(7, 0)?);
    let seed = num(8, 11)? as u64;
    let config = recall_config(&arch, seq_len, window, blocks).ok_or_else(|| format!("unknown architecture {arch}"))?;
    let settings = RecallSettings { pairs, steps, batch: 16, learning_rate: 1e-3, eval_sequences: 32, seed };
    fn run<B: Backend>(backend: B, arch: &str, config: neural_networks::neural_networks::gpu_engine::model::EngineConfig, settings: &RecallSettings) {
        let w = config.window;
        println!("MQAR {arch}: seq {} window {w} pyramid blocks {} pairs {} steps {} seed {}", config.seq_len, config.pyramid_blocks, settings.pairs, settings.steps, settings.seed);
        let started = std::time::Instant::now();
        let result = train_recall(backend, config, settings, |line| println!("  {line}"));
        let copy = 1.0 / (settings.pairs as f64 - 0.5 * ((settings.pairs / 2).max(1) as f64 - 1.0)).max(1.0);
        println!("MQAR {arch} ({:.0} s; guessing: accuracy {:.3}, loss {:.3}; copying a value of the sequence without the key: accuracy about {copy:.3}):", started.elapsed().as_secs_f64(), 1.0 / VALUES as f64, (VALUES as f64).ln());
        for (name, (loss, accuracy, count)) in BUCKETS.iter().zip(result) {
            println!("  distance {name:>6} (W = {w}): accuracy {accuracy:.3}, loss {loss:.3} ({count} queries)");
        }
    }
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        run(CudaBackend::new(0, Precision::F32)?, &arch, config, &settings);
    }
    #[cfg(not(feature = "gpu-engine"))]
    run(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, &arch, config, &settings);
    Ok(())
}

/// engine-generate [--tokens N] [--temperature T] [--top-k K] [--penalty P] [--seed S] [--cpu] [--precision f32|f16|int8] <text>
/// Continues a text with the engine model; the tokens are printed as they are generated. Temperature 0 = greedy.
fn engine_generate_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::{
        gpu_engine::{
            backend::Backend,
            generate::{generate, SamplingSettings},
            model::Model,
            train::{load_checkpoint, CHECKPOINT},
        },
        utils::tokenizer::{detokenize, token_id, tokenize},
    };
    let mut settings = SamplingSettings { seed: default_seed(), ..SamplingSettings::default() };
    let (mut max_tokens, mut cpu, mut words) = (100usize, false, Vec::new());
    let mut precision = neural_networks::neural_networks::gpu_engine::model::decode::DecodePrecision::F32;
    let mut rest = args.iter().skip(2);
    while let Some(arg) = rest.next() {
        let mut value = |name: &str| rest.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--tokens" => max_tokens = value("--tokens")?.parse()?,
            "--temperature" => settings.temperature = value("--temperature")?.parse()?,
            "--top-k" => settings.top_k = value("--top-k")?.parse()?,
            "--penalty" => settings.repetition_penalty = value("--penalty")?.parse()?,
            "--seed" => settings.seed = value("--seed")?.parse()?,
            "--cpu" => cpu = true,
            "--precision" => precision = value("--precision")?.parse()?,
            _ => words.push(arg.clone()),
        }
    }
    let text = if words.is_empty() { read_input("Text: ")? } else { words.join(" ") };
    // Articles were trained as "title\n\ntext<eos>": a literal "\n" in the argument becomes a line break.
    let text = text.replace("\\n", "\n");
    let (config, params, _, state) = load_checkpoint(std::path::Path::new(CHECKPOINT)).map_err(|e| format!("{CHECKPOINT}: {e} (download the trained model first)"))?;
    config.select_tokenizer()?;
    let (_, prompt) = tokenize(&text).map_err(|e| e.to_string())?;
    if prompt.is_empty() {
        return Err("the text gives no tokens".into());
    }
    println!("model: step {}, best validation loss {:?}; temperature {}, top-k {}, penalty {}, seed {}", state.step, state.best_val_loss, settings.temperature, settings.top_k, settings.repetition_penalty, settings.seed);
    // End of document: <eos> of the project tokenizers, <|endoftext|> of the Qwen3 tokenizer.
    let eos = token_id("<eos>").or_else(|| token_id("<|endoftext|>"));

    fn run<B: Backend + 'static>(backend: B, config: neural_networks::neural_networks::gpu_engine::model::EngineConfig, params: &[f32], prompt: &[u32], text: &str, max_tokens: usize, eos: Option<u32>, settings: &SamplingSettings, precision: neural_networks::neural_networks::gpu_engine::model::decode::DecodePrecision) {
        let mut model = Model::from_parameters(backend, config, params);
        if let Some(cpu_model) = (&mut model as &mut dyn std::any::Any).downcast_mut::<Model<neural_networks::neural_networks::gpu_engine::cpu::CpuBackend>>() {
            if cpu_model.config.decode_unsupported().is_none() {
                cpu_model.set_decode_precision(precision);
                println!("cached CPU decoding, {precision:?} weights");
            }
        }
        let started = std::time::Instant::now();
        let mut generated: Vec<u32> = Vec::new();
        let mut printed = 0;
        print!("{text}");
        let _ = io::stdout().flush();
        let continuation = generate(&mut model, prompt, max_tokens, eos, settings, |id| {
            // Decode everything generated so far and print the new part (a token can be part of a character).
            generated.push(id);
            if let Ok(decoded) = detokenize(&generated, false) {
                if decoded.len() > printed && decoded.is_char_boundary(printed) && !decoded.ends_with('\u{FFFD}') {
                    print!("{}", &decoded[printed..]);
                    let _ = io::stdout().flush();
                    printed = decoded.len();
                }
            }
        });
        if let Ok(decoded) = detokenize(&continuation, false) {
            if decoded.len() > printed && decoded.is_char_boundary(printed) {
                print!("{}", &decoded[printed..]);
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        println!("\n({} tokens, {:.1} s, {:.1} tokens/s)", continuation.len(), seconds, continuation.len() as f64 / seconds.max(1e-9));
    }
    #[cfg(feature = "gpu-engine")]
    if !cpu {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        let backend = CudaBackend::new(0, Precision::F32)?;
        println!("GPU: {}", backend.device_name());
        run(backend, config, &params, &prompt, &text, max_tokens, eos, &settings, precision);
        return Ok(());
    }
    let _ = cpu;
    println!("CPU (f32)");
    run(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, config, &params, &prompt, &text, max_tokens, eos, &settings, precision);
    Ok(())
}

/// engine-finetune [qa folder] [epochs] [learning_rate] [f16|f32]: GermanQuAD fine-tuning of STORAGE/engine_lm.
fn engine_finetune_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::finetune::{finetune, FinetuneSettings};
    let mut settings = FinetuneSettings::new(args.get(2).map(String::as_str).unwrap_or("datasets/qa"));
    if let Some(epochs) = args.get(3) {
        settings.epochs = epochs.parse()?;
    }
    if let Some(lr) = args.get(4) {
        settings.learning_rate = lr.parse()?;
    }
    if let Ok(n) = std::env::var("EVAL_QUESTIONS") {
        settings.eval_questions = n.parse()?;
    }
    // QA_MODE = span (default: start/end of the answer in the context) | generate (answer as generated text).
    settings.span = std::env::var("QA_MODE").map(|m| m != "generate").unwrap_or(true);
    if let Ok(base) = std::env::var("BASE_MODEL") {
        settings.base = base.into();
    }
    let half = args.get(5).is_none_or(|p| p != "f32");
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        let backend = CudaBackend::new(0, if half { Precision::F16 } else { Precision::F32 })?;
        println!("GPU: {} ({} GEMMs)", backend.device_name(), if half { "f16 tensor-core" } else { "f32" });
        settings.loss_scaling = half;
        finetune(backend, &settings)?;
    }
    #[cfg(not(feature = "gpu-engine"))]
    {
        let _ = half;
        println!("Built without the feature gpu-engine: fine-tuning on the CPU (f32, slow).");
        finetune(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, &settings)?;
    }
    Ok(())
}

fn qwen_tokenizer(dir: &std::path::Path) -> Result<tokenizers::Tokenizer, Box<dyn std::error::Error>> {
    tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}").into())
}

/// qwen-check <model dir> <reference dir> [f32|int8]: compares the logits with those of the reference implementation.
fn qwen_check_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::qwen::{QwenModel, QwenPrecision};
    let dir = std::path::Path::new(args.get(2).ok_or("usage: qwen-check <model dir> <reference dir> [f32|int8]")?);
    let reference = std::path::Path::new(args.get(3).ok_or("usage: qwen-check <model dir> <reference dir> [f32|int8]")?);
    let precision: QwenPrecision = args.get(4).map(|p| p.parse()).transpose()?.unwrap_or(QwenPrecision::F32);
    let started = std::time::Instant::now();
    let model = QwenModel::load(dir, precision)?;
    println!("loaded in {:.1} s ({precision:?})", started.elapsed().as_secs_f64());
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(reference.join("ref.json"))?)?;
    let ids: Vec<u32> = r["ids"].as_array().ok_or("ref.json: ids")?.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect();
    let tokenizer = qwen_tokenizer(dir)?;
    let text = "Berlin ist die Hauptstadt von Deutschland. Die Stadt liegt an der";
    let own: Vec<u32> = tokenizer.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    println!("tokenizer: {} (ids {:?})", if own == ids { "same ids as the reference" } else { "DIFFERENT ids" }, own);
    let bytes = std::fs::read(reference.join("logits.bin"))?;
    let expected: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let v = model.config.vocab_size;
    // All positions in one pass, then the same positions one token at a time (the cache path).
    let mut cache = model.new_cache();
    let started = std::time::Instant::now();
    let all = model.forward(&mut cache, &ids, true);
    println!("prefill of {} tokens: {:.2} s", ids.len(), started.elapsed().as_secs_f64());
    let mut cache = model.new_cache();
    let mut stepped = Vec::new();
    let started = std::time::Instant::now();
    for &id in &ids {
        stepped.extend(model.forward(&mut cache, &[id], false));
    }
    println!("{} single steps: {:.2} s ({:.1} ms per token)", ids.len(), started.elapsed().as_secs_f64(), 1000.0 * started.elapsed().as_secs_f64() / ids.len() as f64);
    for (name, got) in [("prefill", &all), ("steps", &stepped)] {
        let (mut worst, mut same) = (0.0f32, 0);
        for t in 0..ids.len() {
            let (a, b) = (&got[t * v..(t + 1) * v], &expected[t * v..(t + 1) * v]);
            worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(worst, f32::max);
            let arg = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &y)| if y > m.1 { (i, y) } else { m }).0;
            same += (arg(a) == arg(b)) as usize;
        }
        let scale = expected.iter().fold(0f32, |m, x| m.max(x.abs()));
        println!("{name}: largest logit difference {worst:.4} (logits up to {scale:.1}), same top-1 token at {same} of {} positions", ids.len());
    }
    Ok(())
}

/// qwen-import <model dir> <checkpoint prefix> [seq_len]
fn qwen_import_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{cpu::CpuBackend, model::Model, qwen, train::{save_checkpoint, EngineTrainState}};
    let usage = "usage: qwen-import <model dir> <checkpoint prefix> [seq_len]";
    let dir = std::path::Path::new(args.get(2).ok_or(usage)?);
    let prefix = std::path::Path::new(args.get(3).ok_or(usage)?);
    let seq_len: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(512);
    let (config, params) = qwen::import(dir, seq_len)?;
    println!("{} parameters, {} layers, width {}, {} heads / {} kv heads of {}, seq_len {seq_len}", params.len(), config.layers, config.width, config.heads, config.kv_heads, config.head_size);
    let model = Model::from_parameters(CpuBackend, config, &params);
    drop(params);
    save_checkpoint(&model, prefix, None, &EngineTrainState::default())?;
    println!("written {}.params / .json", prefix.display());
    Ok(())
}

/// chat-tune <data dir> [f16|f32]
fn chat_tune_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::chat_tune::{chat_tune, ChatTuneSettings};
    #[allow(unused_mut)]
    let mut settings = ChatTuneSettings::new(args.get(2).map(String::as_str).unwrap_or("datasets/chat"));
    let half = args.get(3).is_none_or(|p| p != "f32");
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        let backend = CudaBackend::new(0, if half { Precision::F16 } else { Precision::F32 })?;
        println!("GPU: {} ({} GEMMs)", backend.device_name(), if half { "f16 tensor-core" } else { "f32" });
        settings.loss_scaling = half;
        chat_tune(backend, &settings)?;
    }
    #[cfg(not(feature = "gpu-engine"))]
    {
        let _ = half;
        println!("Built without the feature gpu-engine: fine-tuning on the CPU (f32, slow).");
        chat_tune(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, &settings)?;
    }
    Ok(())
}

/// qwen-export <checkpoint prefix> <original dir> <out dir>
fn qwen_export_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{qwen, train::load_checkpoint};
    let usage = "usage: qwen-export <checkpoint prefix> <original dir> <out dir> [bf16]";
    let (config, params, _, state) = load_checkpoint(std::path::Path::new(args.get(2).ok_or(usage)?))?;
    let out = std::path::Path::new(args.get(4).ok_or(usage)?);
    let bf16 = args.get(5).is_some_and(|p| p == "bf16");
    qwen::export(&config, &params, std::path::Path::new(args.get(3).ok_or(usage)?), out, bf16)?;
    println!("step {}: written {}", state.step, out.display());
    Ok(())
}

/// qwen-engine-check <checkpoint prefix> <reference dir>: the engine's real model on the CPU against the reference.
fn qwen_engine_check_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::{cpu::CpuBackend, model::Model, train::load_checkpoint};
    let usage = "usage: qwen-engine-check <checkpoint prefix> <reference dir>";
    let (config, params, _, _) = load_checkpoint(std::path::Path::new(args.get(2).ok_or(usage)?))?;
    let reference = std::path::Path::new(args.get(3).ok_or(usage)?);
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(reference.join("ref.json"))?)?;
    let ids: Vec<u32> = r["ids"].as_array().ok_or("ref.json: ids")?.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect();
    let bytes = std::fs::read(reference.join("logits.bin"))?;
    let expected: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let v = config.vocab_size;
    let mut model = Model::from_parameters(CpuBackend, config, &params);
    drop(params);
    // Training pass: the loss of the reference's own next tokens equals the cross-entropy of its logits.
    let started = std::time::Instant::now();
    let (mut worst, mut same, mut ref_loss) = (0.0f32, 0, 0.0f64);
    for p in 0..ids.len() {
        let got = model.next_token_logits(&ids[..=p]);
        let want = &expected[p * v..(p + 1) * v];
        worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(worst, f32::max);
        let arg = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &y)| if y > m.1 { (i, y) } else { m }).0;
        same += (arg(&got) == arg(want)) as usize;
        if p + 1 < ids.len() {
            let max = want.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x)) as f64;
            let lse = want.iter().map(|x| (*x as f64 - max).exp()).sum::<f64>().ln() + max;
            ref_loss += lse - want[ids[p + 1] as usize] as f64;
        }
    }
    println!("{} positions in {:.1} s: largest logit difference {worst:.4}, same top-1 token at {same}", ids.len(), started.elapsed().as_secs_f64());
    let t = ids.len() - 1;
    let full = model.config.seq_len;
    model.config.seq_len = t;
    let mut inputs = ids[..t].to_vec();
    inputs.extend_from_slice(&ids[1..]);
    let (inp, tgt) = inputs.split_at(t);
    let loss = model.forward_backward_targets(inp, tgt, false, 1.0);
    model.config.seq_len = full;
    println!("training loss {loss:.5} vs reference {:.5}", ref_loss / t as f64);
    Ok(())
}

/// qwen-generate <model dir> [--tokens N] [--precision f32|int8] [--raw] <text>: greedy answer with the cache.
fn qwen_generate_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::gpu_engine::qwen::{chat_prompt, QwenModel, QwenPrecision};
    let usage = "usage: qwen-generate <model dir> [--tokens N] [--precision f32|int8] [--raw] <text>";
    let dir = std::path::Path::new(args.get(2).ok_or(usage)?);
    let (mut tokens, mut precision, mut raw, mut words) = (200usize, QwenPrecision::Int8, false, Vec::new());
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => { tokens = args.get(i + 1).ok_or(usage)?.parse()?; i += 1; }
            "--precision" => { precision = args.get(i + 1).ok_or(usage)?.parse()?; i += 1; }
            "--raw" => raw = true,
            other => words.push(other.to_string()),
        }
        i += 1;
    }
    let text = if words.is_empty() { read_input("Text: ")? } else { words.join(" ") };
    let model = QwenModel::load(dir, precision)?;
    let tokenizer = qwen_tokenizer(dir)?;
    let prompt = if raw { text.clone() } else { chat_prompt(&text) };
    let ids: Vec<u32> = tokenizer.encode(prompt.as_str(), false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tokenizer.token_to_id(t)).collect();
    let mut cache = model.new_cache();
    let started = std::time::Instant::now();
    let mut logits = model.forward(&mut cache, &ids, false);
    let prefill = started.elapsed().as_secs_f64();
    let mut out: Vec<u32> = Vec::new();
    let started = std::time::Instant::now();
    let mut printed = 0;
    while out.len() < tokens {
        let next = logits.iter().enumerate().fold((0u32, f32::NEG_INFINITY), |m, (i, &y)| if y > m.1 { (i as u32, y) } else { m }).0;
        if stop.contains(&next) {
            break;
        }
        out.push(next);
        let so_far = tokenizer.decode(&out, true).map_err(|e| e.to_string())?;
        if so_far.len() > printed && !so_far.ends_with('\u{FFFD}') {
            print!("{}", &so_far[printed..]);
            std::io::Write::flush(&mut std::io::stdout())?;
            printed = so_far.len();
        }
        logits = model.forward(&mut cache, &[next], false);
    }
    let seconds = started.elapsed().as_secs_f64();
    println!("\n({} prompt tokens in {prefill:.1} s; {} tokens in {seconds:.1} s, {:.1} tokens/s, {precision:?})", ids.len(), out.len(), out.len() as f64 / seconds.max(1e-9));
    Ok(())
}

/// engine-qa <context file> <question>: answer with the fine-tuned model STORAGE/engine_qa (span head if present).
fn engine_qa_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::{
        gpu_engine::{backend::Backend, finetune::answer_question, model::{EngineConfig, Model}, span_qa::{answer_span, load_head, SpanHead}, train::load_checkpoint},
        utils::tokenizer::{detokenize, token_id},
    };
    let path = args.get(2).ok_or("usage: engine-qa <context file> <question>")?;
    let context = std::fs::read_to_string(path)?;
    let question = if args.len() > 3 { args[3..].join(" ") } else { read_input("Frage: ")? };
    let checkpoint = std::path::Path::new("STORAGE/engine_qa");
    let (config, params, _, _) = load_checkpoint(checkpoint).map_err(|e| format!("STORAGE/engine_qa: {e} (fine-tune first: engine-finetune)"))?;
    let head = load_head(checkpoint, config.hidden_features()).ok();
    config.select_tokenizer()?;
    let eos = token_id("<eos>").ok_or("no <eos> token")?;
    fn run<B: Backend>(backend: B, config: EngineConfig, params: &[f32], head: Option<SpanHead>, question: &str, context: &str, eos: u32) -> Result<(), Box<dyn std::error::Error>> {
        let mut model = Model::from_parameters(backend, config, params);
        let started = std::time::Instant::now();
        let (text, score) = match &head {
            Some(head) => answer_span(&mut model, head, question, context, eos).map_err(|e| e.to_string())?,
            None => {
                let (answer, log_prob) = answer_question(&mut model, question, context, eos).map_err(|e| e.to_string())?;
                (detokenize(&answer, true).map_err(|e| e.to_string())?.trim().to_string(), log_prob as f32)
            }
        };
        if text.is_empty() {
            println!("Antwort: (keine Antwort im Text gefunden)");
        } else {
            println!("Antwort: {text}\n({}, score {score:.2}, {:.1} s)", if head.is_some() { "span" } else { "generated" }, started.elapsed().as_secs_f64());
        }
        Ok(())
    }
    #[cfg(feature = "gpu-engine")]
    {
        use neural_networks::neural_networks::gpu_engine::cuda::{CudaBackend, Precision};
        return run(CudaBackend::new(0, Precision::F32)?, config, &params, head, &question, &context, eos);
    }
    #[cfg(not(feature = "gpu-engine"))]
    run(neural_networks::neural_networks::gpu_engine::cpu::CpuBackend, config, &params, head, &question, &context, eos)
}

/// lm-generate [max_tokens] <text>
#[cfg(feature = "candle")]
fn lm_generate_command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use neural_networks::neural_networks::{
        candle_model::{
            model::Model,
            train::{device, generate, CHECKPOINT},
        },
        utils::tokenizer::{detokenize, tokenize},
    };
    let (max_tokens, text_start) = match args.get(2).and_then(|a| a.parse::<usize>().ok()) {
        Some(n) => (n, 3),
        None => (100, 2),
    };
    let text = if args.len() > text_start { args[text_start..].join(" ") } else { read_input("Text: ")? };
    let device = device();
    let model = Model::load(std::path::Path::new(CHECKPOINT), candle_core::DType::F32, &device)?;
    let (_, ids) = tokenize(&text).map_err(|e| e.to_string())?;
    let eos = 50279;
    let started = std::time::Instant::now();
    let continuation = generate(&model, &ids, max_tokens, Some(eos), &device)?;
    println!("{}{}", text, detokenize(&continuation, false).map_err(|e| e.to_string())?);
    println!("({} tokens, {:.1} s)", continuation.len(), started.elapsed().as_secs_f64());
    Ok(())
}

fn predict(kind: ModelKind, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let prompt = if args.len() > 2 { args[2..].join(" ") } else { read_input("Enter input text for prediction: ")? };
    match generate(kind, &maybe_fix_encoding(&prompt), MAX_GENERATED_TOKENS) {
        Ok(generation) => {
            println!("\n{}: {}\n({:.2} s)", kind.label(), generation.answer, generation.seconds);
            let candidates: Vec<String> = generation.first_tokens.iter().map(|c| format!("{:?} {:.1} %", c.token, 100.0 * c.probability)).collect();
            println!("most likely first tokens: {}", candidates.join(", "));
        }
        Err(message) => println!("{} Train it first: wav-transformer {}", message, if kind == ModelKind::Rm { "train" } else { "train-vec" }),
    }
    Ok(())
}

/// Seed to use when the user did not supply one.
///
/// Defaulting to a fixed seed makes "run it again" produce a byte-identical
/// image, which is astonishing in the bad sense: the obvious way to ask for
/// another sample silently returns the previous one. Defaulting to entropy and
/// *printing* the seed keeps both properties -- a fresh image every run, and
/// exact reproducibility once you know the number to pass back.
fn default_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

fn read_input(prompt: &str) -> Result<String, io::Error> {
    print!("{}", prompt);
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    Ok(input.trim().to_string())
}

// ── Web UI ──────────────────────────────────────────────────────────────────

/// Model loaded for generation, kept until its file changes (e.g. the training saved a new version).
struct LoadedModel {
    kind: ModelKind,
    modified: Option<u64>,
    network: NeuralNetwork,
}

struct AppState {
    loaded_model: Mutex<Option<LoadedModel>>,
}

#[derive(Deserialize)]
struct TrainRequest {
    model: ModelKind,
    epochs: usize,
    /// `None` = all records.
    batches: Option<usize>,
    batch_size: usize,
    #[serde(default)]
    resume: bool,
    learning_rate: Option<f64>,
}

#[derive(Deserialize)]
struct ExamplesQuery {
    model: ModelKind,
    split: ExampleSplit,
}

#[derive(Deserialize)]
struct SpectralGenerateRequest {
    count: usize,
    steps: Option<usize>,
    seed: Option<u64>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    model: ModelKind,
    prompt: String,
    max_tokens: Option<usize>,
}

async fn start_server() -> std::io::Result<()> {
    println!("🚀 Starting Actix-web server at http://localhost:7860");

    let mut tera = Tera::new();
    tera.load_from_glob("templates/**/*").expect("Failed to load templates");

    let app_state = web::Data::new(AppState { loaded_model: Mutex::new(None) });

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(tera.clone()))
            .app_data(app_state.clone())
            .route("/", web::get().to(index))
            .route("/api/status", web::get().to(api_status))
            .route("/api/train", web::post().to(api_train))
            .route("/api/train/stop", web::post().to(api_train_stop))
            .route("/api/generate", web::post().to(api_generate))
            .route("/api/examples", web::get().to(api_examples))
            .route("/api/spectral/train", web::post().to(api_spectral_train))
            .route("/api/spectral/generate", web::post().to(api_spectral_generate))
            .route("/api/spectral/preview", web::get().to(api_spectral_preview))
    })
    .bind(("0.0.0.0", 7860))?
    .run()
    .await
}

fn json_error(status: actix_web::http::StatusCode, message: impl Into<String>) -> HttpResponse {
    HttpResponse::build(status).json(serde_json::json!({ "error": message.into() }))
}

async fn index(tmpl: web::Data<Tera>) -> impl Responder {
    match tmpl.render("index.html", &Context::new()) {
        Ok(body) => HttpResponse::Ok().content_type("text/html; charset=utf-8").body(body),
        Err(err) => {
            eprintln!("Template error: {:?}", err);
            HttpResponse::InternalServerError().body("Template error")
        }
    }
}

async fn api_status() -> impl Responder {
    let mut models: Vec<_> = ModelKind::ALL.iter().map(|&kind| model_info(kind)).collect();
    models.push(spectral_model_info());
    HttpResponse::Ok().json(serde_json::json!({
        "device": compute_device(),
        "models": models,
        "training": training_progress(),
    }))
}

async fn api_train(request: web::Json<TrainRequest>) -> impl Responder {
    if training_progress().running {
        return json_error(actix_web::http::StatusCode::CONFLICT, "A training is already running.");
    }
    if request.epochs == 0 || request.batch_size == 0 || request.batches == Some(0) {
        return json_error(actix_web::http::StatusCode::BAD_REQUEST, "Epochs, batches and batch size must be at least 1.");
    }
    let learning_rate = request.learning_rate.unwrap_or(DEFAULT_LEARNING_RATE);
    if !(learning_rate > 0.0 && learning_rate < 1.0) {
        return json_error(actix_web::http::StatusCode::BAD_REQUEST, "The learning rate must be between 0 and 1.");
    }

    let settings = TrainSettings {
        epochs: request.epochs,
        num_batches: request.batches.unwrap_or(ALL_RECORDS),
        batch_size: request.batch_size,
        resume: request.resume,
        learning_rate,
    };
    let kind = request.model;
    // Training is long, blocking CPU/GPU work: run it on its own thread, not on the server's workers.
    std::thread::spawn(move || {
        train_model(kind, settings);
    });

    HttpResponse::Accepted().json(serde_json::json!({ "started": kind.id() }))
}

/// The validation (or training) questions of the model's last training, to try them out.
async fn api_examples(query: web::Query<ExamplesQuery>) -> impl Responder {
    let (model, split) = (query.model, query.split);
    match web::block(move || qa_examples(model, split)).await {
        Ok(Ok(examples)) => HttpResponse::Ok().json(examples),
        Ok(Err(message)) => json_error(actix_web::http::StatusCode::INTERNAL_SERVER_ERROR, message),
        Err(err) => json_error(actix_web::http::StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn api_spectral_train(request: web::Json<SpectralTrainSettings>) -> impl Responder {
    if training_progress().running {
        return json_error(actix_web::http::StatusCode::CONFLICT, "A training is already running.");
    }
    let settings = request.into_inner();
    if settings.steps == 0 || settings.batch_size == Some(0) || settings.max_images == Some(0) {
        return json_error(actix_web::http::StatusCode::BAD_REQUEST, "Steps, images per step and the image limit must be at least 1.");
    }
    if !settings.size.is_power_of_two() || !(32..=512).contains(&settings.size) || !(settings.channels == 1 || settings.channels == 3) {
        return json_error(actix_web::http::StatusCode::BAD_REQUEST, "Image size must be 32 to 512 (a power of two), colour grayscale or RGB.");
    }
    if let DataSource::Folder(path) = &settings.data {
        if !std::path::Path::new(path).is_dir() {
            return json_error(actix_web::http::StatusCode::BAD_REQUEST, format!("Image folder not found: {}", path));
        }
    }
    // Loading images and training are long, blocking work: run them on their own thread.
    std::thread::spawn(move || {
        if let Err(e) = train_spectral(settings) {
            eprintln!("[spectral] training failed: {}", e);
        }
    });
    HttpResponse::Accepted().json(serde_json::json!({ "started": "spectral" }))
}

/// The generated images as a PNG; seed and duration in the `X-Seed` / `X-Seconds` headers.
async fn api_spectral_generate(request: web::Json<SpectralGenerateRequest>) -> impl Responder {
    let request = request.into_inner();
    match web::block(move || generate_spectral_png(request.count, request.steps, request.seed)).await {
        Ok(Ok(generation)) => HttpResponse::Ok()
            .content_type("image/png")
            .insert_header(("X-Seed", generation.seed.to_string()))
            .insert_header(("X-Seconds", format!("{:.3}", generation.seconds)))
            .body(generation.png),
        Ok(Err(message)) => json_error(actix_web::http::StatusCode::BAD_REQUEST, message),
        Err(err) => json_error(actix_web::http::StatusCode::INTERNAL_SERVER_ERROR, format!("Generation failed: {}", err)),
    }
}

/// The latest preview image written by the spectral training (the path comes from the training, not the request).
async fn api_spectral_preview() -> impl Responder {
    let Some(path) = training_progress().sample_image else {
        return json_error(actix_web::http::StatusCode::NOT_FOUND, "No preview yet.");
    };
    match std::fs::read(&path) {
        Ok(png) => HttpResponse::Ok().content_type("image/png").insert_header(("Cache-Control", "no-store")).body(png),
        Err(e) => json_error(actix_web::http::StatusCode::NOT_FOUND, format!("Preview not readable: {}", e)),
    }
}

async fn api_train_stop() -> impl Responder {
    if !training_progress().running {
        return json_error(actix_web::http::StatusCode::CONFLICT, "No training is running.");
    }
    request_training_stop();
    HttpResponse::Ok().json(serde_json::json!({ "stopping": true }))
}

async fn api_generate(request: web::Json<GenerateRequest>, state: web::Data<AppState>) -> impl Responder {
    let prompt = maybe_fix_encoding(request.prompt.trim());
    if prompt.is_empty() {
        return json_error(actix_web::http::StatusCode::BAD_REQUEST, "Please enter a text.");
    }
    let kind = request.model;
    let max_tokens = request.max_tokens.unwrap_or(MAX_GENERATED_TOKENS).clamp(1, 500);

    let result = web::block(move || -> Result<_, String> {
        let modified = model_info(kind).modified;
        let mut loaded = state.loaded_model.lock().map_err(|_| "model lock poisoned".to_string())?;
        let reload = !matches!(&*loaded, Some(model) if model.kind == kind && model.modified == modified);
        if reload {
            *loaded = Some(LoadedModel { kind, modified, network: load_model(kind)? });
        }
        let network = &mut loaded.as_mut().expect("model loaded above").network;
        Ok(generate_with(network, &prompt, max_tokens))
    })
    .await;

    match result {
        Ok(Ok(generation)) => HttpResponse::Ok().json(generation),
        Ok(Err(message)) => json_error(actix_web::http::StatusCode::BAD_REQUEST, message),
        Err(err) => json_error(actix_web::http::StatusCode::INTERNAL_SERVER_ERROR, format!("Generation failed: {}", err)),
    }
}
