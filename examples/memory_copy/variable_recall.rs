//! Bounded ordered recall with a learned stop token on held-out payload lengths.

use super::grouped_retention::score_with;
use nerva::framework::mechanism::{OrderedAddresses, OrderedReadOrder};
use nerva_token::{
    AssociativeReadout, AssociativeWriteRule, ModelSize, OrderedAssociativeReadout,
    OrderedRecallAddresses, SplitMix64, TokenMemorySession, TokenModel, TokenResult,
};
use std::{num::NonZeroUsize, time::Instant};

const FILL: usize = 3;
const MARKER: usize = 4;
const STOP: usize = 5;
const VOCABULARY: usize = 6;
const CAPACITY: usize = 7;
const MAX_GENERATED: usize = CAPACITY + 2;
const TRAIN_LENGTHS: [usize; 2] = [4, 6];
const TRAIN_GAPS: [usize; 2] = [0, 16];
const TEST_LENGTHS: [usize; 5] = [3, 4, 5, 6, 7];
const TEST_GAPS: [usize; 3] = [16, 64, 1024];
const UPDATES: usize = 144;
const BATCH: usize = 36;

fn shuffle<T>(values: &mut [T], seed: u64) {
    let mut random = SplitMix64::new(seed);
    for i in (1..values.len()).rev() {
        values.swap(i, (random.next_u64() % (i as u64 + 1)) as usize);
    }
}

/// Keep all payloads sharing their first three symbols in the same split.
fn payloads(length: usize, groups: &[usize], limit: usize) -> Vec<Vec<usize>> {
    let mut rows = Vec::new();
    for mut id in 0..3_usize.pow(length as u32) {
        if !groups.contains(&(id % 27)) {
            continue;
        }
        rows.push(
            (0..length)
                .map(|_| {
                    let symbol = id % 3;
                    id /= 3;
                    symbol
                })
                .collect(),
        );
    }
    shuffle(&mut rows, 20261222 + length as u64);
    rows.truncate(limit);
    rows
}

fn example(value: &[usize], gap: usize, stop: bool) -> Vec<usize> {
    let mut sequence = value.to_vec();
    sequence.extend(std::iter::repeat_n(FILL, gap));
    sequence.push(MARKER);
    sequence.extend_from_slice(value);
    if stop {
        sequence.push(STOP);
    }
    sequence
}

enum Readout {
    Backbone,
    Ordered(OrderedAssociativeReadout),
}

impl Readout {
    fn session<'a>(&self, model: &'a mut TokenModel) -> TokenResult<TokenMemorySession<'a>> {
        match self {
            Self::Backbone => model.associative_memory_session(AssociativeReadout {
                mix: 0.0,
                retention: 1.0,
                write_rule: AssociativeWriteRule::Delta,
            }),
            Self::Ordered(readout) => model.ordered_associative_memory_session(readout.clone()),
        }
    }
}

struct Evaluation {
    split: &'static str,
    length: usize,
    gap: usize,
    rows: Vec<Vec<usize>>,
}

pub(super) fn run() -> TokenResult<()> {
    let mut groups: Vec<_> = (0..27).collect();
    shuffle(&mut groups, 20261222);
    let (train_groups, unseen) = groups.split_at(12);
    let (val_groups, test_groups) = unseen.split_at(7);
    let training: Vec<_> = TRAIN_LENGTHS
        .into_iter()
        .flat_map(|length| {
            let payloads = payloads(length, train_groups, BATCH);
            TRAIN_GAPS.into_iter().map(move |gap| {
                (
                    length + gap,
                    payloads
                        .iter()
                        .map(|row| example(row, gap, true))
                        .collect::<Vec<_>>(),
                )
            })
        })
        .collect();
    let mut evaluations = Vec::new();
    for (split, lengths, delays, groups) in [
        (
            "validation",
            TRAIN_LENGTHS.as_slice(),
            TRAIN_GAPS.as_slice(),
            val_groups,
        ),
        (
            "test",
            TEST_LENGTHS.as_slice(),
            TEST_GAPS.as_slice(),
            test_groups,
        ),
    ] {
        for &length in lengths {
            let payloads = payloads(length, groups, 24);
            for &gap in delays {
                evaluations.push(Evaluation {
                    split,
                    length,
                    gap,
                    rows: payloads
                        .iter()
                        .map(|row| example(row, gap, false))
                        .collect(),
                });
            }
        }
    }
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 2,
        context_length: (2 * CAPACITY + TEST_GAPS[2] + 2) as u64,
        vocabulary_size: VOCABULARY as u64,
    };
    let limit = NonZeroUsize::new(
        training
            .iter()
            .map(|(_, rows)| rows[0].len() - 1)
            .max()
            .unwrap(),
    )
    .unwrap();
    let options = AssociativeReadout {
        retention: 1.0,
        mix: 0.75,
        write_rule: AssociativeWriteRule::Delta,
    };
    println!(
        "seed,arm,train_updates,train_targets,train_seconds,state_floats,split,length,gap,examples,oracle_exact,oracle_swapped_exact,oracle_correct_tokens,stopped_exact,correct_stop_position,stopped,swap_margin"
    );
    for seed in [7, 29, 71] {
        let initial = TokenModel::from_size_with_seed(size, seed)?
            .into_model()
            .training_checkpoint()?;
        let ordered = |read_order| {
            Readout::Ordered(OrderedAssociativeReadout {
                options,
                addresses: OrderedRecallAddresses {
                    order: OrderedAddresses {
                        capacity: NonZeroUsize::new(CAPACITY).unwrap(),
                        read_order,
                    },
                    marker: MARKER,
                    write_mask: vec![true, true, true, false, false, false],
                },
            })
        };
        for (arm, mut readout) in [
            ("backbone", Readout::Backbone),
            ("fixed-first", ordered(OrderedReadOrder::First)),
            ("in-order", ordered(OrderedReadOrder::InOrder)),
        ] {
            let mut model = TokenModel::from_checkpoint(&initial)?;
            let state = readout.session(&mut model)?.stored_values();
            let start = Instant::now();
            let mut targets = 0;
            for update in 0..UPDATES {
                let (first, rows) = &training[update % training.len()];
                let report = match &mut readout {
                    Readout::Backbone => model.train_batch_supervised_suffix(rows, *first)?,
                    Readout::Ordered(readout) => model
                        .train_batch_with_ordered_associative_memory_on_suffix(
                            rows, readout, None, limit, *first,
                        )?,
                };
                targets += report.tokens;
            }
            let elapsed = start.elapsed().as_secs_f64();
            if targets != UPDATES * BATCH * 6 {
                return Err("unequal mixed-length training budget".into());
            }
            for evaluation in &evaluations {
                let Evaluation {
                    split,
                    length,
                    gap,
                    rows,
                } = evaluation;
                let prompt = length + gap + 1;
                let score = score_with(
                    &mut model,
                    rows,
                    prompt,
                    |model, prompt| readout.session(model)?.greedy(prompt, *length),
                    |model, sequence| readout.session(model)?.score_suffix(sequence, prompt - 1),
                )?;
                let mut stopped = 0;
                let mut stop_position = 0;
                let mut exact = 0;
                for row in rows {
                    let generated = readout.session(&mut model)?.greedy_until(
                        &row[..prompt],
                        MAX_GENERATED,
                        STOP,
                    )?;
                    let continuation = &generated[prompt..];
                    let ended = continuation.last() == Some(&STOP);
                    let ends_correctly = ended && continuation.len() == length + 1;
                    stopped += usize::from(ended);
                    stop_position += usize::from(ends_correctly);
                    exact +=
                        usize::from(ends_correctly && continuation[..*length] == row[prompt..]);
                }
                let cases = rows.len();
                println!(
                    "{seed},{arm},{UPDATES},{targets},{elapsed:.6},{state},{split},{length},{gap},{cases},{},{},{},{exact},{stop_position},{stopped},{:.9}",
                    score.exact,
                    score.swapped_exact,
                    score.generated_correct,
                    score.swap_margin / cases as f64
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_split_excludes_test_prefixes_from_training_across_lengths() {
        let mut groups: Vec<_> = (0..27).collect();
        shuffle(&mut groups, 20261222);
        let (train, test) = groups.split_at(12);
        let short = payloads(3, &test[7..], 24);
        let long = payloads(6, train, BATCH);
        assert_eq!(short.len(), 8);
        assert_eq!(long.len(), BATCH);
        for value in &short {
            assert!(long.iter().all(|other| other[..3] != value[..]));
            assert_eq!(
                example(value, 16, true)[20..],
                [value[0], value[1], value[2], STOP]
            );
        }
    }
}
