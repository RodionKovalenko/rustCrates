//! MQAR (multi-query associative recall): can a model find a fact that lies far outside its attention window?
//!
//! Each sequence holds `pairs` key-value pairs (k1 v1 k2 v2 ...) at a random place, filler tokens around them and at
//! the end half of the keys again in random order, each followed by its value. Only the values after the queried
//! keys count (all other targets are ignored). Only half of the keys are queried: with all of them, a model that
//! merely copies a value of the sequence not yet answered reaches about 50 % without any key-value binding. Now
//! guessing gives 1 / VALUES, copying an unanswered value of the sequence about 1 / (pairs - 1.5). The distance query - pair is reported in buckets relative to the attention window, so one sees
//! whether recall breaks down outside the window (only the mixers, Bayes or wavelet, or the pyramid reach there).

use super::backend::{Backend, IGNORE_TARGET};
use super::model::{EngineConfig, Model};

/// Token ranges: 0..KEYS keys, KEYS..KEYS + VALUES values, the rest filler.
pub const KEYS: u32 = 32;
pub const VALUES: u32 = 16;
pub const VOCAB: usize = 96;

pub struct RecallSettings {
    pub pairs: usize,
    pub steps: usize,
    pub batch: usize,
    pub learning_rate: f64,
    pub eval_sequences: usize,
    pub seed: u64,
}

/// One sequence: inputs (seq_len), targets (IGNORE except after queried keys) and the distance of every target.
pub fn recall_sequence(t: usize, pairs: usize, rng: &mut u64) -> (Vec<u32>, Vec<u32>, Vec<Option<usize>>) {
    let mut next = |n: u32| {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        (*rng % n as u64) as u32
    };
    let mut keys: Vec<u32> = Vec::new();
    while keys.len() < pairs {
        let k = next(KEYS);
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let values: Vec<u32> = (0..pairs).map(|_| KEYS + next(VALUES)).collect();
    let filler = VOCAB as u32 - KEYS - VALUES;
    let mut seq: Vec<u32> = (0..t + 1).map(|_| KEYS + VALUES + next(filler)).collect();
    // Pairs at a random start, queries (2 tokens each, half of the keys) at the end.
    let asked = (pairs / 2).max(1);
    let queries = 2 * asked;
    let start = next((t + 1 - queries - 2 * pairs) as u32) as usize;
    for (p, (&k, &v)) in keys.iter().zip(&values).enumerate() {
        seq[start + 2 * p] = k;
        seq[start + 2 * p + 1] = v;
    }
    let mut order: Vec<usize> = (0..pairs).collect();
    for i in (1..pairs).rev() {
        order.swap(i, next(i as u32 + 1) as usize);
    }
    let first = t + 1 - queries;
    let mut targets = vec![IGNORE_TARGET; t];
    let mut distance = vec![None; t];
    for (q, &p) in order.iter().take(asked).enumerate() {
        let at = first + 2 * q;
        seq[at] = keys[p];
        seq[at + 1] = values[p];
        // Target of position `at` (input key) is the next token, the value.
        targets[at] = values[p];
        distance[at] = Some(at - (start + 2 * p));
    }
    (seq[..t].to_vec(), targets, distance)
}

/// Distance buckets relative to the window w: within it, up to 4 w, beyond.
pub fn bucket(distance: usize, window: usize) -> usize {
    if distance <= window {
        0
    } else if distance <= 4 * window {
        1
    } else if distance <= 16 * window {
        2
    } else {
        3
    }
}

pub const BUCKETS: [&str; 4] = ["<= W", "W..4W", "4W..16W", "> 16W"];

/// Trains `config` on MQAR and returns (loss, accuracy, count) per distance bucket on fresh sequences.
pub fn train_recall<B: Backend>(backend: B, config: EngineConfig, s: &RecallSettings, mut log: impl FnMut(String)) -> Vec<(f64, f64, usize)> {
    let t = config.seq_len;
    let window = config.window;
    let mut model = Model::new(backend, config, s.seed);
    let total = model.layout.total;
    let (mut m, mut v) = (model.backend.zeros(total), model.backend.zeros(total));
    let mut rng = s.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let warmup = (s.steps / 10).max(1);
    let mut running = 0.0;
    for step in 0..s.steps {
        let (mut inputs, mut targets) = (Vec::new(), Vec::new());
        for _ in 0..s.batch {
            let (i, tg, _) = recall_sequence(t, s.pairs, &mut rng);
            inputs.extend(i);
            targets.extend(tg);
        }
        model.zero_grads();
        let loss = model.forward_backward_targets(&inputs, &targets, true, 1.0);
        let norm = model.backend.sum_squares(&model.grads, total).sqrt();
        let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let progress = step as f64 / s.steps as f64;
        let lr = if step < warmup { s.learning_rate * (step + 1) as f64 / warmup as f64 } else { s.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())) };
        model.backend.adamw(&mut model.params, &model.grads, &mut m, &mut v, total, lr as f32, 0.9, 0.95, 1e-8, 0.01, clip as f32, step as u64 + 1);
        model.refresh_blocks();
        running = if step == 0 { loss } else { 0.95 * running + 0.05 * loss };
        if (step + 1) % 100 == 0 {
            log(format!("step {}: loss {running:.3} (chance {:.3})", step + 1, (VALUES as f64).ln()));
        }
    }
    // Evaluation: loss per bucket (targets of one bucket at a time) and accuracy from the next-token logits.
    let mut eval_rng = s.seed ^ 0xDEAD_BEEF_1234_5678;
    let mut result = vec![(0.0, 0.0, 0usize); BUCKETS.len()];
    for _ in 0..s.eval_sequences {
        let (inputs, targets, distance) = recall_sequence(t, s.pairs, &mut eval_rng);
        for p in 0..t {
            if let Some(d) = distance[p] {
                let b = bucket(d, window);
                let mut only = vec![IGNORE_TARGET; t];
                only[p] = targets[p];
                let loss = model.forward_backward_targets(&inputs, &only, false, 1.0);
                let logits = model.next_token_logits(&inputs[..=p]);
                let best = (KEYS..KEYS + VALUES).max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize])).unwrap();
                result[b].0 += loss;
                result[b].1 += (best == targets[p]) as u8 as f64;
                result[b].2 += 1;
            }
        }
    }
    result.into_iter().map(|(l, a, n)| if n == 0 { (f64::NAN, f64::NAN, 0) } else { (l / n as f64, a / n as f64, n) }).collect()
}

/// The small MQAR model of an architecture: its layer pattern and parts, vocabulary VOCAB, width 64, 6 layers.
pub fn recall_config(arch: &str, seq_len: usize, window: usize, blocks: usize) -> Option<EngineConfig> {
    let base = EngineConfig::preset(arch)?;
    let pyramid_blocks = if base.pyramid_blocks > 0 && blocks > 0 { blocks } else { base.pyramid_blocks };
    Some(EngineConfig { vocab_size: VOCAB, width: 64, layers: 6, heads: 4, ffn_hidden: 128, seq_len, window: if window == 0 { seq_len } else { window }, pyramid_blocks, torus_head: false, torus_frequent: 0, torus_first_scale: 0, factorized_head: false, tokenizer: String::new(), ..base })
}
