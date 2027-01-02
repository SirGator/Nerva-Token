//! E-39 track E, compiled by program/tokens.py against the E-34 direct model.
//! Balance cue and label frequencies in each update. Test on disjoint fillers.
use nerva_token::{
    ActivityTrace, NeuralBatchConfig, NeuralTokenConfig, NeuralTokenModel, SplitMix64,
    SynapticWriteGate, TokenResult, Tokenizer,
};
use std::collections::BTreeSet;

const CELLS: usize = 128;
const BATCHES: usize = 96;
const TEST: usize = 64;
const CALIBRATION: usize = 8;
const WIDTH: usize = 8;
type Pair = [Vec<usize>; 2];

fn pairs(tokenizer: &Tokenizer) -> TokenResult<Vec<Pair>> {
    let mut rng = SplitMix64::new(3901);
    let mut used = BTreeSet::new();
    let mut data = Vec::new();
    while data.len() < 3 * BATCHES + 2 * TEST {
        let filler: String = (0..5)
            .map(|_| char::from(b'c' + (rng.next_u64() % 21) as u8))
            .collect();
        if used.insert(filler.clone()) {
            data.push([
                tokenizer.encode(&format!("{filler}ab?"))?,
                tokenizer.encode(&format!("{filler}ba?"))?,
            ]);
        }
    }
    Ok(data)
}

fn batch(pair: &Pair, [x, y]: [usize; 2], neutral: bool) -> Vec<Vec<usize>> {
    let labels = if neutral { [x, y, y, x] } else { [x, y, x, y] };
    labels
        .into_iter()
        .enumerate()
        .map(|(i, label)| {
            let mut row = pair[i % 2].clone();
            assert_eq!(row.len(), WIDTH);
            row.push(label);
            row
        })
        .collect()
}

fn predict(
    model: &mut NeuralTokenModel,
    rule: ActivityTrace,
    prefix: &[usize],
) -> TokenResult<Vec<f32>> {
    let mut session = model.session(rule)?;
    session.reset_sequence()?;
    for &token in prefix {
        session.advance_token(token)?;
    }
    let logits = session.observe()?.logits;
    assert!(logits.iter().all(|v| v.is_finite()));
    Ok(logits)
}

fn main() -> TokenResult<()> {
    let tokenizer = Tokenizer::from_text(" !'(),-.0123456789:;?abcdefghijklmnopqrstuvwxyz");
    let [x, y]: [usize; 2] = tokenizer.encode("xy")?.try_into().unwrap();
    let data = pairs(&tokenizer)?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut mask = vec![vec![0u32; WIDTH]; 4];
    for row in &mut mask {
        row[WIDTH - 1] = 1;
    }
    println!("seed\tarm\tworld\tstage\tfiller\tgap_a\tgap_b\tbias\tnll\tfull_hits");
    for seed in [113, 157, 211] {
        let config = NeuralTokenConfig {
            seed,
            ..Default::default()
        };
        let initial = NeuralTokenModel::from_size(CELLS, tokenizer.vocab_size(), 4, config)?
            .training_checkpoint()?;
        for arm in ["ordinary", "contrast"] {
            let train =
                |m: &mut NeuralTokenModel, inputs: &[Pair], labels, neutral| -> TokenResult<()> {
                    for input in inputs {
                        let rows = batch(input, labels, neutral);
                        if arm == "contrast" {
                            // Two comparisons of weight 2 match the total mass of four
                            // ordinary targets. Inference still sees just one prefix.
                            m.train_activity_language_contrast(
                                rule,
                                &rows,
                                NeuralBatchConfig {
                                    weights: Some(&mask),
                                    ..Default::default()
                                },
                                WIDTH,
                                2,
                                1.,
                            )?;
                        } else {
                            m.train_activity_language_weighted(rule, &rows, &mask)?;
                        }
                    }
                    Ok(())
                };
            for (world, labels) in [("forward", [x, y]), ("reverse", [y, x])] {
                let opposite = [labels[1], labels[0]];
                let measure = |m: &mut NeuralTokenModel, stage: &str| -> TokenResult<()> {
                    // Offset from the first eight training fillers, without
                    // labels. One scalar per checkpoint, shared by both cues.
                    let mut bias = 0.;
                    for prefix in data[..CALIBRATION].iter().flatten() {
                        let logits = predict(m, rule, prefix)?;
                        bias += f64::from(logits[labels[0]]) - f64::from(logits[labels[1]]);
                    }
                    bias /= (2 * CALIBRATION) as f64;
                    for (id, pair) in data[3 * BATCHES..].iter().enumerate() {
                        let mut gaps = [0.; 2];
                        let mut nll = 0.;
                        let mut hits = 0;
                        for (i, prefix) in pair.iter().enumerate() {
                            let logits = predict(m, rule, prefix)?;
                            gaps[i] = f64::from(logits[labels[i]]) - f64::from(logits[opposite[i]]);
                            let max =
                                f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                            let norm: f64 =
                                logits.iter().map(|v| (f64::from(*v) - max).exp()).sum();
                            nll += norm.ln() + max - f64::from(logits[labels[i]]);
                            hits += usize::from(
                                logits
                                    .iter()
                                    .enumerate()
                                    .all(|(j, &l)| j == labels[i] || l < logits[labels[i]]),
                            );
                        }
                        println!(
                            "{seed}\t{arm}\t{world}\t{stage}\t{id}\t{}\t{}\t{bias}\t{}\t{hits}",
                            gaps[0],
                            gaps[1],
                            nll / 2.
                        );
                    }
                    Ok(())
                };
                let mut m = NeuralTokenModel::from_checkpoint(&initial)?;
                measure(&mut m, "initial")?;
                let mut null = NeuralTokenModel::from_checkpoint(&initial)?;
                train(&mut null, &data[..BATCHES], [x, y], true)?;
                measure(&mut null, "null")?;
                train(&mut m, &data[..8], labels, false)?;
                measure(&mut m, "early")?;
                train(&mut m, &data[8..BATCHES], labels, false)?;
                measure(&mut m, "acquired")?;
                let state = m.training_checkpoint()?;
                let change = &data[BATCHES..2 * BATCHES];

                // Compare absence of labels with balanced, contradictory labels.
                let mut unlabeled = NeuralTokenModel::from_checkpoint(&state)?;
                for pair in change {
                    for prefix in pair.iter().cycle().take(4) {
                        predict(&mut unlabeled, rule, prefix)?;
                    }
                }
                measure(&mut unlabeled, "unlabeled")?;
                let mut neutral = NeuralTokenModel::from_checkpoint(&state)?;
                train(&mut neutral, change, labels, true)?;
                measure(&mut neutral, "neutral")?;

                let mut reversal = NeuralTokenModel::from_checkpoint(&state)?;
                train(&mut reversal, &change[..1], opposite, false)?;
                measure(&mut reversal, "outlier")?;
                train(&mut reversal, &change[1..], opposite, false)?;
                measure(&mut reversal, "reversal")?;
                train(
                    &mut reversal,
                    &data[2 * BATCHES..3 * BATCHES],
                    labels,
                    false,
                )?;
                measure(&mut reversal, "relearned")?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefixes_and_frequencies_are_matched() -> TokenResult<()> {
        let tokenizer = Tokenizer::from_text("?abcdefghijklmnopqrstuvwxyz");
        let p = pairs(&tokenizer)?;
        assert_eq!(p.len(), 3 * BATCHES + 2 * TEST);
        let mut seen = BTreeSet::new();
        for pair in p {
            assert!(seen.insert(pair[0][..5].to_vec()));
            assert_eq!(pair[0][7], pair[1][7]);
            let mut first = pair[0].clone();
            first.swap(5, 6);
            assert_eq!(first, pair[1]);
            for neutral in [true, false] {
                for labels in [[1, 2], [2, 1]] {
                    let rows = batch(&pair, labels, neutral);
                    assert_eq!(rows.iter().filter(|row| row[WIDTH] == 1).count(), 2);
                    assert_eq!(rows.iter().filter(|row| row[WIDTH] == 2).count(), 2);
                    assert_eq!(rows[0][WIDTH] == rows[2][WIDTH], !neutral);
                }
            }
        }
        Ok(())
    }
}
