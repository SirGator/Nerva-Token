//! Scaling ladder: how do cost, stability and loss behave when the model grows?
//!
//! The model is rebuilt at several neuron counts with the same targets, so the
//! measured drive and input deviation stay where they were. That makes the rows
//! comparable: a change in loss is then a property of the size, not of a
//! hand-tuned amplitude.
//!
//! Usage:
//!
//! ```text
//! cargo run --release --example scaling -- [neurons,neurons,...] [epochs] [fan_out] [stability_factor]
//! ```
//!
//! `fan_out` is the number of outgoing connections per source and connection
//! kind; `0` builds every connection. `stability_factor` bounds how far the
//! incoming weight sum of a neuron may grow beyond its calibrated value; it
//! defaults to the configuration. The default ladder runs the reference size
//! and two larger ones with a bounded fan-out, because a dense graph grows
//! quadratically and dominates the runtime.

use nerva_token::{TokenConfig, TokenModel, TokenResult, Tokenizer};

const CORPUS: &[&str] = &[
    "nerva denkt in zyklen. ",
    "nerva lernt mit gradienten. ",
    "ein token nach dem anderen. ",
];

fn main() -> TokenResult<()> {
    let sizes: Vec<usize> = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "44,100,250".to_string())
        .split(',')
        .filter_map(|value| value.trim().parse().ok())
        .collect();
    let epochs: usize = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(200);
    let fan_out: usize = std::env::args()
        .nth(3)
        .and_then(|value| value.parse().ok())
        .unwrap_or(16);
    let stability_factor: Option<f32> = std::env::args().nth(4).and_then(|value| value.parse().ok());

    let tokenizer = Tokenizer::from_text(&CORPUS.concat());
    let sequences: Vec<Vec<usize>> = CORPUS
        .iter()
        .map(|line| tokenizer.encode(line))
        .collect::<TokenResult<_>>()?;
    let tokens: usize = sequences.iter().map(|sequence| sequence.len() - 1).sum();

    println!(
        "corpus       {} characters, {tokens} predicted tokens",
        tokenizer.vocab_size()
    );
    println!(
        "baselines    unigram {:.4}, bigram {:.4}",
        unigram_entropy(&sequences),
        bigram_entropy(&sequences)
    );
    println!(
        "training     {epochs} epochs per size, fan_out {fan_out}, stability_factor {}",
        stability_factor.map_or_else(|| "default".to_string(), |factor| factor.to_string())
    );
    println!();
    println!(
        "{:>8} {:>7} {:>8} {:>10} {:>9} {:>7} {:>7} {:>7} {:>8}",
        "neurons", "edges", "edges/step", "ops/token", "weights", "drive", "input", "spikes", "loss"
    );

    for neurons in sizes {
        let base = TokenConfig::default();
        let Some(hidden_width) = neurons
            .checked_sub(base.embedding_dim + base.readout_width)
            .map(|rest| rest / 2)
            .filter(|width| *width >= 1)
        else {
            println!("{neurons:>8}   skipped: too few neurons for four layers");
            continue;
        };
        let config = TokenConfig {
            hidden_width,
            connections_per_neuron: (fan_out > 0).then_some(fan_out),
            ..base
        };
        let config = match stability_factor {
            Some(factor) => TokenConfig {
                stability_factor: factor,
                ..config
            },
            None => config,
        };
        let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
        let measurement = *model.measurement();
        let edges = model.execution().edges().len();
        let rows = model.execution().edges().rows();
        let steps = model.config().steps as f32;

        let mut spikes = 0;
        for _ in 0..epochs {
            spikes += model.train_batch(&sequences)?.spikes;
        }
        let mut loss = 0.0_f32;
        for sequence in &sequences {
            let report = model.evaluate(sequence)?;
            loss += report.loss * report.tokens as f32;
        }

        println!(
            "{rows:>8} {edges:>7} {:>8.0} {:>10.0} {:>8.1}K {:>7.4} {:>7.3} {spikes:>7} {:>8.4}",
            measurement.aggregated_edges,
            measurement.aggregated_edges * steps,
            edges as f32 * 4.0 / 1024.0,
            measurement.drive,
            measurement.input_deviation,
            loss / tokens as f32
        );
    }
    Ok(())
}

/// Entropy of the target tokens without any context.
fn unigram_entropy(sequences: &[Vec<usize>]) -> f32 {
    let mut counts = std::collections::BTreeMap::new();
    let mut total = 0_usize;
    for sequence in sequences {
        for window in sequence.windows(2) {
            *counts.entry(window[1]).or_insert(0_usize) += 1;
            total += 1;
        }
    }
    entropy(counts.values().copied(), total)
}

/// Entropy of the target tokens given the previous one.
fn bigram_entropy(sequences: &[Vec<usize>]) -> f32 {
    let mut pairs = std::collections::BTreeMap::new();
    let mut contexts = std::collections::BTreeMap::new();
    let mut total = 0_usize;
    for sequence in sequences {
        for window in sequence.windows(2) {
            *pairs.entry((window[0], window[1])).or_insert(0_usize) += 1;
            *contexts.entry(window[0]).or_insert(0_usize) += 1;
            total += 1;
        }
    }
    pairs
        .iter()
        .map(|((context, _), count)| {
            let joint = *count as f32 / total as f32;
            let conditional = *count as f32 / contexts[context] as f32;
            -joint * conditional.ln()
        })
        .sum()
}

fn entropy(counts: impl Iterator<Item = usize>, total: usize) -> f32 {
    counts
        .map(|count| {
            let probability = count as f32 / total as f32;
            -probability * probability.ln()
        })
        .sum()
}
