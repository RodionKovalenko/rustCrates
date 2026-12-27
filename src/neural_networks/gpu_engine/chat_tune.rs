//! Instruction fine-tuning of a chat model (imported Qwen3, `qwen_import`) on single-turn conversations.
//!
//! Data: JSON lines `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}`
//! (an optional leading `system` message is kept) in `train.jsonl` / `test.jsonl` of the data folder. Every
//! conversation becomes one sequence in the Qwen chat format without thinking:
//!
//! ```text
//!   <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>
//! ```
//!
//! Only the answer and its `<|im_end|>` count in the loss. Sequences are padded to the shortest of the length
//! buckets that holds them; a micro-batch has the same number of rows in every bucket (more short sequences, fewer
//! long ones), and batches of one bucket come in runs so that the workspace is rarely reallocated.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

use super::backend::{Backend, IGNORE_TARGET};
use super::model::Model;
use super::train::{learning_rate, load_checkpoint, save_checkpoint, EngineTrainState};

/// Lengths of the buckets (the longest is the micro-batch row count, `rows`).
const BUCKETS: [usize; 3] = [256, 512, 1024];
/// Batches of one bucket that follow each other.
const RUN: usize = 32;

pub struct ChatTuneSettings {
    pub data_dir: PathBuf,
    pub base: PathBuf,
    pub checkpoint: PathBuf,
    /// Rows per micro-batch (sequences x length), e.g. 1024 = 4 x 256 or 1 x 1024.
    pub rows: usize,
    /// Micro-batches per optimizer step.
    pub accumulation: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub warmup_steps: usize,
    pub eval_every: usize,
    /// Stop (and keep the best checkpoint) after this many hours.
    pub max_hours: f64,
    pub loss_scaling: bool,
    pub seed: u64,
    /// Tokenizer file (default: the one in the model configuration).
    pub tokenizer: Option<PathBuf>,
}

impl ChatTuneSettings {
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        Self {
            data_dir: data_dir.into(),
            base: env("BASE_MODEL").map(PathBuf::from).unwrap_or_else(|| "STORAGE/qwen".into()),
            checkpoint: env("CHECKPOINT").map(PathBuf::from).unwrap_or_else(|| "STORAGE/qwen_chat".into()),
            rows: env("ROWS").and_then(|v| v.parse().ok()).unwrap_or(1024),
            accumulation: env("ACCUMULATION").and_then(|v| v.parse().ok()).unwrap_or(8),
            epochs: env("EPOCHS").and_then(|v| v.parse().ok()).unwrap_or(1),
            learning_rate: env("LEARNING_RATE").and_then(|v| v.parse().ok()).unwrap_or(1e-5),
            warmup_steps: env("WARMUP").and_then(|v| v.parse().ok()).unwrap_or(30),
            eval_every: env("EVAL_EVERY").and_then(|v| v.parse().ok()).unwrap_or(100),
            max_hours: env("MAX_HOURS").and_then(|v| v.parse().ok()).unwrap_or(1.5),
            loss_scaling: false,
            seed: 1,
            tokenizer: env("TOKENIZER").map(PathBuf::from),
        }
    }
}

/// One conversation: the prompt (not trained) and the answer tokens (trained, ending in `<|im_end|>`).
pub struct Encoded {
    prompt: Vec<u32>,
    answer: Vec<u32>,
}

pub struct ChatTokenizer {
    tokenizer: tokenizers::Tokenizer,
    pub end: u32,
    pub pad: u32,
}

impl ChatTokenizer {
    pub fn new(path: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let end = tokenizer.token_to_id("<|im_end|>").ok_or("the tokenizer has no <|im_end|>")?;
        let pad = tokenizer.token_to_id("<|endoftext|>").unwrap_or(end);
        Ok(Self { tokenizer, end, pad })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.tokenizer.decode(ids, true).map_err(|e| e.to_string())
    }

    /// The prompt of a conversation up to the start of the answer.
    pub fn prompt(system: Option<&str>, user: &str) -> String {
        let system = system.map(|s| format!("<|im_start|>system\n{s}<|im_end|>\n")).unwrap_or_default();
        format!("{system}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }
}

/// Reads the conversations of a JSON-lines file and encodes them.
pub fn load_conversations(path: &Path, tok: &ChatTokenizer) -> Result<Vec<Encoded>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", path.display(), n + 1))?;
        let messages = v["messages"].as_array().ok_or(format!("{} line {}: no messages", path.display(), n + 1))?;
        let get = |role: &str| messages.iter().find(|m| m["role"] == role).and_then(|m| m["content"].as_str());
        let (Some(user), Some(answer)) = (get("user"), get("assistant")) else { continue };
        let prompt = tok.encode(&ChatTokenizer::prompt(get("system"), user))?;
        let mut answer = tok.encode(answer)?;
        answer.push(tok.end);
        out.push(Encoded { prompt, answer });
    }
    Ok(out)
}

/// Input and target ids of a conversation padded to `len` (None if it does not fit).
fn sequence(e: &Encoded, len: usize, pad: u32) -> Option<(Vec<u32>, Vec<u32>)> {
    let total = e.prompt.len() + e.answer.len();
    if total > len + 1 || e.answer.is_empty() {
        return None;
    }
    let ids: Vec<u32> = e.prompt.iter().chain(&e.answer).copied().collect();
    let mut inputs = ids[..total - 1].to_vec();
    let mut targets: Vec<u32> = (1..total).map(|i| if i >= e.prompt.len() { ids[i] } else { IGNORE_TARGET }).collect();
    inputs.resize(len, pad);
    targets.resize(len, IGNORE_TARGET);
    Some((inputs, targets))
}

/// Micro-batches (sequence length, inputs, targets) of `rows` rows: each conversation in the shortest bucket that
/// holds it, shuffled; conversations longer than the longest bucket are left out.
fn micro_batches(examples: &[Encoded], rows: usize, pad: u32, rng: Option<&mut StdRng>) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
    let mut buckets: Vec<Vec<(Vec<u32>, Vec<u32>)>> = vec![Vec::new(); BUCKETS.len()];
    for e in examples {
        let total = e.prompt.len() + e.answer.len();
        if let Some(b) = BUCKETS.iter().position(|&len| len <= rows && total <= len + 1) {
            if let Some(s) = sequence(e, BUCKETS[b], pad) {
                buckets[b].push(s);
            }
        }
    }
    let mut rng = rng;
    let mut runs: Vec<Vec<(usize, Vec<u32>, Vec<u32>)>> = Vec::new();
    for (b, mut seqs) in buckets.into_iter().enumerate() {
        if let Some(r) = rng.as_deref_mut() {
            seqs.shuffle(r);
        }
        let len = BUCKETS[b];
        let per = (rows / len).max(1);
        let batches: Vec<_> = seqs
            .chunks(per)
            .map(|c| (len, c.iter().flat_map(|s| s.0.iter().copied()).collect::<Vec<u32>>(), c.iter().flat_map(|s| s.1.iter().copied()).collect::<Vec<u32>>()))
            .collect();
        for run in batches.chunks(RUN) {
            runs.push(run.to_vec());
        }
    }
    if let Some(r) = rng {
        runs.shuffle(r);
    }
    runs.into_iter().flatten().collect()
}

/// Mean answer loss over the test micro-batches.
fn test_loss<B: Backend>(model: &mut Model<B>, batches: &[(usize, Vec<u32>, Vec<u32>)]) -> f64 {
    let (mut total, mut counted) = (0.0, 0usize);
    for (len, inputs, targets) in batches {
        model.config.seq_len = *len;
        let n = targets.iter().filter(|&&t| t != IGNORE_TARGET).count();
        total += model.forward_backward_targets(inputs, targets, false, 1.0) * n as f64;
        counted += n;
    }
    total / counted.max(1) as f64
}

/// Greedy answer of the model to a user message (full forward per token; for a few samples during training).
pub fn answer<B: Backend>(model: &mut Model<B>, tok: &ChatTokenizer, user: &str, max_tokens: usize) -> Result<String, String> {
    let mut ids = tok.encode(&ChatTokenizer::prompt(None, user))?;
    let start = ids.len();
    let longest = *BUCKETS.last().unwrap();
    model.config.seq_len = longest;
    for _ in 0..max_tokens {
        if ids.len() >= longest {
            break;
        }
        let logits = model.next_token_logits(&ids);
        let next = logits.iter().enumerate().fold((0u32, f32::NEG_INFINITY), |m, (i, &y)| if y > m.1 { (i as u32, y) } else { m }).0;
        if next == tok.end || next == tok.pad {
            break;
        }
        ids.push(next);
    }
    tok.decode(&ids[start..])
}

/// German probes printed before and after the fine-tuning.
pub const PROBES: [&str; 5] = [
    "Korrigiere die Rechtschreib- und Grammatikfehler und gib nur den korrigierten Satz aus: Ich habe gestern mit meinem freund ins Kino gegangen und der Film war sehr spanend.",
    "Übersetze ins Deutsche: The meeting has been postponed until next week because several team members are sick.",
    "Fasse in einem Satz zusammen: Die Photosynthese ist ein Prozess, bei dem Pflanzen Lichtenergie in chemische Energie umwandeln. Dabei entstehen aus Kohlenstoffdioxid und Wasser Glucose und Sauerstoff. Ohne sie gäbe es kaum Sauerstoff in der Atmosphäre.",
    "Beantworte die Frage nur anhand des Textes. Text: Die Elbe entspringt im Riesengebirge in Tschechien und mündet bei Cuxhaven in die Nordsee. Frage: Wo mündet die Elbe?",
    "Analysiere kurz die Stimmung dieses Kommentars: Die Lieferung kam zu spät, aber das Produkt ist hervorragend.",
];

pub fn chat_tune<B: Backend>(backend: B, settings: &ChatTuneSettings) -> Result<(), Box<dyn std::error::Error>> {
    let (config, params, _, _) = load_checkpoint(&settings.base).map_err(|e| format!("{}: {e}", settings.base.display()))?;
    if !config.real {
        return Err("chat fine-tuning needs a real (imported Qwen3) model".into());
    }
    let tok_path = settings.tokenizer.clone().unwrap_or_else(|| PathBuf::from(&config.tokenizer));
    let tok = ChatTokenizer::new(&tok_path)?;
    let train = load_conversations(&settings.data_dir.join("train.jsonl"), &tok)?;
    let test = load_conversations(&settings.data_dir.join("test.jsonl"), &tok)?;
    let mut model = Model::from_parameters(backend, config, &params);
    drop(params);
    let test_batches = micro_batches(&test, settings.rows, tok.pad, None);
    let first = micro_batches(&train, settings.rows, tok.pad, Some(&mut StdRng::seed_from_u64(settings.seed)));
    let steps_per_epoch = first.len() / settings.accumulation;
    let total_steps = steps_per_epoch * settings.epochs;
    let answer_tokens: usize = first.iter().map(|b| b.2.iter().filter(|&&t| t != IGNORE_TARGET).count()).sum();
    println!(
        "{} train conversations ({} micro-batches of {} rows, {answer_tokens} answer tokens), {} test ({} micro-batches)",
        train.len(),
        first.len(),
        settings.rows,
        test.len(),
        test_batches.len()
    );
    println!("{} epochs x {steps_per_epoch} steps of {} micro-batches, peak learning rate {}, at most {} h", settings.epochs, settings.accumulation, settings.learning_rate, settings.max_hours);

    let show = |model: &mut Model<B>, label: &str| -> Result<(), String> {
        for p in PROBES {
            println!("[{label}] {p}\n  -> {}", answer(model, &tok, p, 80)?.replace('\n', " / "));
        }
        Ok(())
    };
    show(&mut model, "before")?;
    let initial = test_loss(&mut model, &test_batches);
    println!("before fine-tuning: TEST ANSWER LOSS {initial:.4}");

    let total = model.layout.total;
    let (mut m, mut v) = (model.backend.zeros(total), model.backend.zeros(total));
    let mut state = EngineTrainState { loss_scale: if settings.loss_scaling { 1024.0 } else { 1.0 }, best_val_loss: Some(initial), ..EngineTrainState::default() };
    if let Some(parent) = settings.checkpoint.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut history = std::fs::OpenOptions::new().create(true).append(true).open(super::train::file(&settings.checkpoint, ".history.csv"))?;
    let started = Instant::now();
    let (mut loss_sum, mut loss_count, mut skipped, mut clean, mut tokens) = (0.0, 0usize, 0usize, 0usize, 0usize);
    let mut rng = StdRng::seed_from_u64(settings.seed);
    let mut step = 0;
    let mut saved = false;
    'epochs: for epoch in 1..=settings.epochs {
        let batches = if epoch == 1 { first.clone() } else { micro_batches(&train, settings.rows, tok.pad, Some(&mut rng)) };
        for group in batches.chunks_exact(settings.accumulation) {
            let lr = learning_rate(step, settings.learning_rate, settings.warmup_steps, total_steps.max(settings.warmup_steps + 1));
            let counted: usize = group.iter().map(|b| b.2.iter().filter(|&&t| t != IGNORE_TARGET).count()).sum();
            model.zero_grads();
            let mut loss = 0.0;
            for (len, inputs, targets) in group {
                model.config.seq_len = *len;
                let weight = targets.iter().filter(|&&t| t != IGNORE_TARGET).count() as f32 / counted as f32;
                loss += model.forward_backward_targets(inputs, targets, true, weight * state.loss_scale) * weight as f64;
                tokens += inputs.len();
            }
            step += 1;
            let norm = model.backend.sum_squares(&model.grads, total).sqrt() / state.loss_scale as f64;
            if !norm.is_finite() || !loss.is_finite() {
                skipped += 1;
                clean = 0;
                if settings.loss_scaling && state.loss_scale > 1.0 {
                    state.loss_scale /= 2.0;
                }
            } else {
                let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                state.adam_step += 1;
                model.backend.adamw(&mut model.params, &model.grads, &mut m, &mut v, total, lr as f32, 0.9, 0.95, 1e-8, 0.0, (clip / state.loss_scale as f64) as f32, state.adam_step);
                loss_sum += loss;
                loss_count += 1;
                clean += 1;
                if settings.loss_scaling && clean % 500 == 0 && state.loss_scale < 65536.0 {
                    state.loss_scale *= 2.0;
                }
            }
            let hours = started.elapsed().as_secs_f64() / 3600.0;
            if step % 10 == 0 && loss_count > 0 {
                println!("[{hours:5.2} h] epoch {epoch} step {step}/{total_steps}  answer loss {:.4}  lr {lr:.2e}  grad norm {norm:.2}  {:.0} tok/s  skipped {skipped}  scale {}", loss_sum / loss_count as f64, tokens as f64 / started.elapsed().as_secs_f64(), state.loss_scale);
                (loss_sum, loss_count) = (0.0, 0);
            }
            let out_of_time = hours >= settings.max_hours;
            if step % settings.eval_every == 0 || step == total_steps || out_of_time {
                let loss = test_loss(&mut model, &test_batches);
                writeln!(history, "{step},{loss:.6},{lr:.6}")?;
                state.step = step;
                if state.best_val_loss.is_none_or(|b| loss < b) {
                    state.best_val_loss = Some(loss);
                    save_checkpoint(&model, &settings.checkpoint, None, &state)?;
                    saved = true;
                    println!("step {step}: TEST ANSWER LOSS {loss:.4}  (new best, saved {})", settings.checkpoint.display());
                } else {
                    println!("step {step}: TEST ANSWER LOSS {loss:.4}  (best {:.4})", state.best_val_loss.unwrap_or(f64::NAN));
                }
            }
            if out_of_time {
                println!("time limit of {} h reached", settings.max_hours);
                break 'epochs;
            }
        }
    }
    // Free the AdamW moments and the training model (gradients, training workspace) before the best checkpoint is
    // loaded again: both together do not fit on a T4.
    drop((m, v));
    if saved {
        let (config, params, _, _) = load_checkpoint(&settings.checkpoint)?;
        let Model { backend, .. } = model;
        model = Model::from_parameters(backend, config, &params);
    }
    show(&mut model, "after")?;
    println!("done: best test answer loss {:?} (before {initial:.4}), model in {}", state.best_val_loss, settings.checkpoint.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_train_only_the_answer() {
        let e = Encoded { prompt: vec![1, 2, 3], answer: vec![4, 5, 9] };
        let (inputs, targets) = sequence(&e, 8, 0).unwrap();
        assert_eq!(inputs, vec![1, 2, 3, 4, 5, 0, 0, 0]);
        assert_eq!(targets, vec![IGNORE_TARGET, IGNORE_TARGET, 4, 5, 9, IGNORE_TARGET, IGNORE_TARGET, IGNORE_TARGET]);
        assert!(sequence(&e, 4, 0).is_none());
        assert!(sequence(&e, 5, 0).is_some());
    }

    #[test]
    fn micro_batches_have_the_same_rows_in_every_bucket() {
        let short = |n: usize| Encoded { prompt: vec![1; n], answer: vec![2; 3] };
        let examples: Vec<Encoded> = (0..9).map(|i| short(if i % 3 == 0 { 600 } else { 100 })).collect();
        let batches = micro_batches(&examples, 1024, 0, Some(&mut StdRng::seed_from_u64(1)));
        for (len, inputs, targets) in &batches {
            assert!(inputs.len() <= 1024 && inputs.len() % len == 0 && targets.len() == inputs.len());
        }
        let sequences: usize = batches.iter().map(|(len, inputs, _)| inputs.len() / len).sum();
        assert_eq!(sequences, 9);
    }
}
