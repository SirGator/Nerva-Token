#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, shuffled_copy_sequences};
use nerva::training::Sgd;
use nerva_token::{
    AssociativeReadout, AssociativeWriteRule, AttentionReadout, DeclarativeReadout, ModelSize,
    TokenModel, TokenResult, WindowAttentionSelection,
};
use std::num::NonZeroUsize;

const VALUES: usize = copy_data::VOCABULARY - 1;
const VOCABULARY: usize = VALUES + COPY_WIDTH + 1;
const FIRST_TARGET: usize = 2 * COPY_WIDTH + 1;
const TRAIN_END: usize = 54;
const VALIDATION_END: usize = 66;
const BATCH: usize = 24;
const EPOCHS: usize = 12;

/// Payloads partition the datasets before expanding them into queries and orders.
fn queries(payloads: &[Vec<usize>], reverse: bool) -> Vec<Vec<usize>> {
    let mut examples = Vec::new();
    for payload in payloads {
        for rotation in 0..COPY_WIDTH {
            for query in 0..COPY_WIDTH {
                let mut sequence = Vec::new();
                for offset in 0..COPY_WIDTH {
                    let step = if reverse {
                        COPY_WIDTH - 1 - offset
                    } else {
                        offset
                    };
                    let key = (rotation + step) % COPY_WIDTH;
                    sequence.extend([VALUES + key, payload[key]]);
                }
                sequence.extend([VOCABULARY - 1, VALUES + query, payload[query]]);
                examples.push(sequence);
            }
        }
    }
    examples
}

fn contrastive_pairs(sequences: &[Vec<usize>], hits: &[bool]) -> (usize, usize) {
    let mut correct = 0;
    let mut total = 0;
    let (groups, []) = sequences.as_chunks::<COPY_WIDTH>() else {
        panic!("incomplete query group");
    };
    let (outcomes, []) = hits.as_chunks::<COPY_WIDTH>() else {
        panic!("incomplete outcome group");
    };
    assert_eq!(groups.len(), outcomes.len());
    for (group, hits) in groups.iter().zip(outcomes) {
        for left in 0..COPY_WIDTH {
            for right in left + 1..COPY_WIDTH {
                if group[left][FIRST_TARGET + 1] != group[right][FIRST_TARGET + 1] {
                    total += 1;
                    correct += usize::from(hits[left] && hits[right]);
                }
            }
        }
    }
    (correct, total)
}

fn main() -> TokenResult<()> {
    let payloads = shuffled_copy_sequences(0);
    let train = queries(&payloads[..TRAIN_END], false);
    let validation = queries(&payloads[TRAIN_END..VALIDATION_END], false);
    let test = queries(&payloads[VALIDATION_END..], false);
    let reverse = queries(&payloads[VALIDATION_END..], true);
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: (FIRST_TARGET + 2) as u64,
        vocabulary_size: VOCABULARY as u64,
    };
    let attention = AttentionReadout {
        window: NonZeroUsize::new(FIRST_TARGET + 1).expect("positive window"),
        mix: 0.5,
        rotary_base: None,
    };
    let budget = NonZeroUsize::new(BATCH * (FIRST_TARGET + 1) * size.steps as usize)
        .expect("positive tape budget");
    let retention_rate = Sgd::new(0.1)?;
    println!("seed,mechanism,split,loss,correct,tokens,paired_correct,paired_total");
    for (split, sequences) in [
        ("validation", &validation),
        ("test", &test),
        ("test-reversed", &reverse),
    ] {
        let correct = sequences
            .iter()
            .filter(|sequence| {
                let mut counts = [0; VALUES];
                for index in (1..2 * COPY_WIDTH).step_by(2) {
                    counts[sequence[index]] += 1;
                }
                let majority = (0..VALUES)
                    .max_by_key(|&value| (counts[value], std::cmp::Reverse(value)))
                    .expect("nonempty value vocabulary");
                majority == sequence[FIRST_TARGET + 1]
            })
            .count();
        let (_, pairs) = contrastive_pairs(sequences, &vec![false; sequences.len()]);
        println!(
            "none,query-blind-majority,{split},,{correct},{},0,{pairs}",
            sequences.len()
        );
    }
    for seed in [11, 37, 91] {
        for mechanism in ["backbone", "attention", "delta"] {
            let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let mut memory = AssociativeReadout {
                retention: 0.95,
                mix: 0.5,
                write_rule: AssociativeWriteRule::Delta,
            };
            if mechanism == "attention" {
                model.enable_trainable_attention_scales()?;
            }
            for _ in 0..EPOCHS {
                for batch in train.chunks(BATCH) {
                    match mechanism {
                        "attention" => model.train_batch_with_attention_on_suffix(
                            batch,
                            attention,
                            FIRST_TARGET,
                        )?,
                        "delta" => model.train_batch_with_associative_memory_on_suffix(
                            batch,
                            &mut memory,
                            retention_rate,
                            budget,
                            FIRST_TARGET,
                        )?,
                        _ => model.train_batch_supervised_suffix(batch, FIRST_TARGET)?,
                    };
                }
            }
            let readout = match mechanism {
                "attention" => DeclarativeReadout::Attention {
                    options: attention,
                    selection: WindowAttentionSelection::Dense,
                },
                "delta" => DeclarativeReadout::Associative {
                    options: memory,
                    key_projection: NonZeroUsize::MIN.into(),
                },
                _ => DeclarativeReadout::Backbone,
            };
            for (split, sequences) in [
                ("validation", &validation),
                ("test", &test),
                ("test-reversed", &reverse),
            ] {
                let mut loss = 0.0;
                let mut correct = 0;
                let mut tokens = 0;
                let mut predictions_correct = Vec::with_capacity(sequences.len());
                for batch in sequences.chunks(BATCH) {
                    for (report, hits) in model.evaluate_declarative_batch_packed(
                        batch,
                        FIRST_TARGET,
                        readout.clone(),
                    )? {
                        loss += f64::from(report.loss) * report.tokens as f64;
                        correct += hits;
                        tokens += report.tokens;
                        predictions_correct.push(hits == 1);
                    }
                }
                let (paired_correct, paired_total) =
                    contrastive_pairs(sequences, &predictions_correct);
                println!(
                    "{seed},{mechanism},{split},{},{correct},{tokens},{paired_correct},{paired_total}",
                    loss / tokens as f64
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn recall_queries_balance_key_position_and_hold_out_reverse_orders() {
        let payload = vec![vec![0, 1, 2, 0]];
        let forward = queries(&payload, false);
        let reverse = queries(&payload, true);
        let mut positions = [[0; COPY_WIDTH]; COPY_WIDTH];
        for sequence in &forward {
            let query = sequence[FIRST_TARGET] - VALUES;
            let position = (0..COPY_WIDTH)
                .find(|&index| sequence[2 * index] == VALUES + query)
                .unwrap();
            positions[query][position] += 1;
            assert_eq!(sequence[FIRST_TARGET + 1], payload[0][query]);
        }
        assert_eq!(positions, [[1; COPY_WIDTH]; COPY_WIDTH]);
        assert_eq!(contrastive_pairs(&forward, &[true; 16]), (20, 20));
        let forward: BTreeSet<_> = forward.into_iter().collect();
        assert_eq!(forward.len(), COPY_WIDTH * COPY_WIDTH);
        assert!(
            reverse
                .into_iter()
                .all(|sequence| !forward.contains(&sequence))
        );
    }
}
