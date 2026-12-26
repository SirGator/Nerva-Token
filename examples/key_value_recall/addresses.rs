use super::*;
use nerva::framework::mechanism::{AssociationProjectionShape, LinearAssociationProjection};
use nerva_token::{AddressedAssociativeReadout, AssociativeAddresses, AssociativeTrainingRates, AssociativeWriteGate};
use std::time::Instant;

#[path = "h70.rs"]
pub(super) mod h70;
#[path = "h70_gate.rs"]
mod h70_gate;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Study {
    Matrix,
    Gate,
}

const TRAIN_DELAYS: [usize; 2] = [0, 16];
const TEST_DELAY: usize = 64;
const VALUE_TOKEN_SPLITS: [&str; 3] =
    ["test-value-token", "test-reversed-value-token", "test-held-out-value-token"];
const ADDRESS_TOKEN_SPLITS: [&str; 3] =
    ["test-address-token", "test-reversed-address-token", "test-held-out-address-token"];

fn delayed_rows(rows: &[Vec<usize>], delay: usize) -> Vec<Vec<usize>> {
    rows.iter()
        .map(|row| {
            let mut sequence = row[..FIRST_TARGET - 1].to_vec();
            sequence.extend(std::iter::repeat_n(VOCABULARY - 1, delay + 1));
            // Dedicated query symbols force cross-role retrieval from the write symbols.
            sequence.push(VOCABULARY + row[FIRST_TARGET] - VALUES);
            sequence.push(row[FIRST_TARGET + 1]);
            sequence
        })
        .collect()
}

type Split<'a> = (&'static str, &'a [Vec<usize>], &'a [Vec<usize>], usize);

fn alternate_writes(rows: &[Vec<usize>], delay: usize) -> Vec<(usize, Vec<usize>)> {
    let query_at = FIRST_TARGET + delay;
    let mut alternatives = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let written_key = VALUES + row[query_at] - VOCABULARY;
        let value_at = 2 * row[..2 * COPY_WIDTH]
            .as_chunks::<2>()
            .0
            .iter()
            .position(|pair| pair[0] == written_key)
            .expect("query addresses a written key")
            + 1;
        if let Some(alternate) = rows.iter().find(|other| {
            other[value_at] != row[value_at]
                && other[..value_at] == row[..value_at]
                && other[value_at + 1..=query_at] == row[value_at + 1..=query_at]
        }) {
            alternatives.push((index, alternate.clone()));
        }
    }
    alternatives
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScoringPath {
    Packed,
    CurrentToken,
    PreviousToken,
    CurrentTokenHoldFiller,
    PreviousTokenHoldFiller,
}

fn previous_write_positions(inputs: usize) -> Vec<bool> {
    (0..inputs).map(|index| index < 2 * COPY_WIDTH && index % 2 == 1).collect()
}

fn outcomes(
    model: &mut TokenModel,
    readout: &DeclarativeReadout,
    examples: &[Vec<usize>],
    delay: usize,
    path: ScoringPath,
) -> TokenResult<Vec<(f64, bool)>> {
    if path != ScoringPath::Packed {
        let DeclarativeReadout::AddressedAssociative(readout) = readout else {
            return Err("the previous-write intervention requires an addressed readout".into());
        };
        return examples.iter().map(|sequence| {
            let select = if matches!(path, ScoringPath::PreviousToken | ScoringPath::PreviousTokenHoldFiller) {
                previous_write_positions(sequence.len() - 1)
            } else {
                vec![false; sequence.len() - 1]
            };
            let mut session = if matches!(path, ScoringPath::CurrentTokenHoldFiller | ScoringPath::PreviousTokenHoldFiller) {
                let mut write_mask = [true; VOCABULARY + COPY_WIDTH];
                write_mask[VOCABULARY - 1] = false;
                model.masked_associative_memory_session(readout.clone(), &write_mask)?
            } else {
                model.addressed_associative_memory_session(readout.clone())?
            };
            let (report, correct) = session
                .score_suffix_with_previous_write_features(sequence, FIRST_TARGET + delay, &select)?;
            Ok((f64::from(report.loss), correct == 1))
        }).collect();
    }
    let mut outcomes = Vec::with_capacity(examples.len());
    for batch in examples.chunks(BATCH) {
        for (report, correct) in
            model.evaluate_declarative_batch_packed(batch, FIRST_TARGET + delay, readout.clone())?
        {
            if report.tokens != 1 || correct > 1 {
                return Err(
                    "keyed recall requires exactly one supervised target per sequence".into(),
                );
            }
            outcomes.push((f64::from(report.loss), correct == 1));
        }
    }
    Ok(outcomes)
}

struct Metrics {
    nll: f64,
    correct: usize,
    targets: usize,
    query_pair_correct: usize,
    query_pairs: usize,
    write_pair_correct: usize,
    write_pairs: usize,
    write_swap_margin: f64,
}

fn score(
    model: &mut TokenModel,
    splits: &[Split<'_>],
    readout: &DeclarativeReadout,
    path: ScoringPath,
    print: impl Fn(&str, usize, Metrics),
) -> TokenResult<()> {
    for &(name, original, examples, delay) in splits {
        let scores = outcomes(model, readout, examples, delay, path)?;
        let hits: Vec<_> = scores.iter().map(|&(_, hit)| hit).collect();
        let (query_pair_correct, query_pairs) = contrastive_pairs(original, &hits);
        let (indices, mut alternatives): (Vec<_>, Vec<_>) =
            alternate_writes(examples, delay).into_iter().unzip();
        if indices.is_empty() {
            return Err("each split must include a controlled earlier-write substitution".into());
        }
        let new_targets = outcomes(model, readout, &alternatives, delay, path)?;
        let write_pair_correct = indices
            .iter()
            .zip(new_targets)
            .filter(|&(&index, (_, hit))| hits[index] && hit)
            .count();
        for (&index, alternate) in indices.iter().zip(&mut alternatives) {
            *alternate.last_mut().expect("target token") =
                *examples[index].last().expect("target token");
        }
        let original_targets = outcomes(model, readout, &alternatives, delay, path)?;
        let write_swap_margin = indices
            .iter()
            .zip(original_targets)
            .map(|(&index, (nll, _))| nll - scores[index].0)
            .sum::<f64>()
            / indices.len() as f64;
        print(
            name,
            delay,
            Metrics {
                nll: scores.iter().map(|&(nll, _)| nll).sum::<f64>() / scores.len() as f64,
                correct: hits.iter().filter(|&&hit| hit).count(),
                targets: scores.len(),
                query_pair_correct,
                query_pairs,
                write_pair_correct,
                write_pairs: indices.len(),
                write_swap_margin,
            },
        );
    }
    Ok(())
}

type ValueKeys = [Vec<f32>; COPY_WIDTH];
type Payload = [usize; COPY_WIDTH];

fn value_keys(
    model: &mut TokenModel,
    projection: &LinearAssociationProjection,
    order: &[usize],
    previous: bool,
) -> TokenResult<(Payload, ValueKeys)> {
    model.reset_state()?;
    let mut payload = [0; COPY_WIDTH];
    let mut keys = std::array::from_fn(|_| Vec::new());
    for &[key, value] in order[..2 * COPY_WIDTH].as_chunks::<2>().0 {
        let address_features = model.forward(key)?.features;
        let value_features = model.forward(value)?.features;
        let source = if previous { &address_features } else { &value_features };
        payload[key - VALUES] = value;
        keys[key - VALUES] = projection.forward(source)?;
    }
    Ok((payload, keys))
}

fn cosine(left: &[f32], right: &[f32]) -> Option<f64> {
    let (dot, left_norm, right_norm) = left.iter().zip(right).fold(
        (0.0, 0.0, 0.0),
        |(dot, lhs, rhs), (&left, &right)| {
            let (left, right) = (f64::from(left), f64::from(right));
            (dot + left * right, lhs + left * left, rhs + right * right)
        },
    );
    let norm = (left_norm * right_norm).sqrt();
    (norm > 0.0).then(|| (dot / norm).clamp(-1.0, 1.0))
}

fn address_geometry(
    model: &mut TokenModel,
    projection: &LinearAssociationProjection,
    forward: &[Vec<usize>],
    orders: &[Vec<usize>],
    previous: bool,
) -> TokenResult<String> {
    let reference = forward.iter().step_by(COPY_WIDTH * COPY_WIDTH)
        .map(|row| value_keys(model, projection, row, previous))
        .collect::<TokenResult<std::collections::BTreeMap<_, _>>>()?;
    let mut overlap = 0.0;
    let mut overlap_pairs = 0;
    let mut drift = 0.0;
    let mut drift_pairs = 0;
    let mut zero_keys = 0;
    for row in orders.iter().step_by(COPY_WIDTH) {
        let (payload, keys) = value_keys(model, projection, row, previous)?;
        let original = &reference[&payload];
        for (index, key) in keys.iter().enumerate() {
            zero_keys += usize::from(key.iter().all(|&value| value == 0.0));
            if let Some(similarity) = cosine(key, &original[index]) {
                drift += 1.0 - similarity;
                drift_pairs += 1;
            }
            for other in &keys[index + 1..] {
                if let Some(similarity) = cosine(key, other) {
                    overlap += similarity.abs();
                    overlap_pairs += 1;
                }
            }
        }
    }
    let mean = |sum: f64, count| {
        if count == 0 { String::new() } else { format!("{:.9}", sum / f64::from(count)) }
    };
    Ok(format!(",{},{overlap_pairs},{},{drift_pairs},{zero_keys}",
               mean(overlap, overlap_pairs), mean(drift, drift_pairs)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LongRecall {
    Repeated,
    Varied,
    Shuffled(u64),
    HoldFiller,
}

#[derive(Clone, Copy)]
pub(super) struct LongRecallSettings {
    pub mode: LongRecall,
    pub unit_retention: bool,
}

pub(super) const HELD_OUT_FILLER_SEED: u64 = 0xb24e19;

fn long_delay_rows(rows: &[Vec<usize>], delay: usize, mode: LongRecall) -> Vec<Vec<usize>> {
    let mut delayed = delayed_rows(rows, delay);
    if matches!(mode, LongRecall::Varied | LongRecall::Shuffled(_)) {
        let mut fillers: Vec<_> = (0..delay).map(|index| VALUES + index % COPY_WIDTH).collect();
        if let LongRecall::Shuffled(seed) = mode {
            let mut rng = nerva_token::SplitMix64::new(seed);
            for block in fillers.chunks_exact_mut(COPY_WIDTH) {
                for index in (1..block.len()).rev() {
                    let other = (rng.next_u64() % (index as u64 + 1)) as usize;
                    block.swap(index, other);
                }
            }
        }
        for row in &mut delayed {
            row[2 * COPY_WIDTH..2 * COPY_WIDTH + delay].copy_from_slice(&fillers);
        }
    }
    delayed
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GateTraining {
    Fixed,
    Learned,
    LearnedMixedFillers,
    LearnedShuffledFillers,
}

fn gate_summary(
    model: &mut TokenModel,
    gate: &AssociativeWriteGate,
    rows: &[Vec<usize>],
) -> TokenResult<String> {
    let mut totals = [0.0; 3];
    let mut count = 0;
    for row in rows.iter().step_by(COPY_WIDTH * COPY_WIDTH) {
        model.reset_state()?;
        for (index, &token) in row.iter().take(2 * COPY_WIDTH + TEST_DELAY).enumerate() {
            let features = model.forward(token)?.features;
            let position = match index {
                1 => Some(0),
                index if index == 2 * COPY_WIDTH => Some(1),
                index if index == 2 * COPY_WIDTH + TEST_DELAY - 1 => Some(2),
                _ => None,
            };
            if let Some(position) = position {
                totals[position] += f64::from(gate.write_strength(&features)?);
            }
        }
        count += 1;
    }
    let [value, first, last] = totals.map(|value| value / f64::from(count));
    Ok(format!(",{value:.9},{first:.9},{last:.9}"))
}

pub(super) struct RecallData<'a> {
    pub train: &'a [Vec<usize>],
    pub alternate_train: Option<&'a [Vec<usize>]>,
    pub validation: &'a [Vec<usize>],
    pub test: &'a [Vec<usize>],
    pub reverse: &'a [Vec<usize>],
    pub held_out: Option<&'a [Vec<usize>]>,
}

pub(super) fn run(
    data: RecallData<'_>,
    write_rule: AssociativeWriteRule,
    previous_write_features: bool,
    train_previous_write_features: bool,
    long_recall: Option<LongRecallSettings>,
    gate_training: Option<GateTraining>,
    extended_gate_training: bool,
    probe: Option<(Study, u64)>,
) -> TokenResult<()> {
    let RecallData { train, alternate_train, validation, test, reverse, held_out } = data;
    let training_delays = if extended_gate_training { [0, 64] } else { TRAIN_DELAYS };
    let training_rows = |rows, mode| training_delays.map(|delay| long_delay_rows(rows, delay, mode));
    let train_rows = training_rows(train, LongRecall::Repeated);
    let alternate_train_rows = alternate_train.map(|rows| training_rows(rows, LongRecall::Repeated));
    let mixed_fillers = gate_training == Some(GateTraining::LearnedMixedFillers);
    let shuffled_fillers = gate_training == Some(GateTraining::LearnedShuffledFillers);
    let varied_train_rows = mixed_fillers.then(|| training_rows(train, LongRecall::Varied));
    let alternate_varied_rows = alternate_train.filter(|_| mixed_fillers)
        .map(|rows| training_rows(rows, LongRecall::Varied));
    let validation_rows = TRAIN_DELAYS.map(|delay| delayed_rows(validation, delay));
    let test_rows = [0, 16, TEST_DELAY].map(|delay| delayed_rows(test, delay));
    let reverse_rows = delayed_rows(reverse, TEST_DELAY);
    let held_out_rows = held_out.map(|rows| delayed_rows(rows, TEST_DELAY));
    let mut splits: Vec<Split<'_>> = vec![
        ("validation", validation, validation_rows[0].as_slice(), 0),
        ("validation", validation, &validation_rows[1], 16),
        ("test", test, &test_rows[0], 0),
        ("test", test, &test_rows[1], 16),
        ("test", test, &test_rows[2], TEST_DELAY),
        ("test-reversed", reverse, &reverse_rows, TEST_DELAY),
    ];
    if let Some((original, rows)) = held_out.zip(held_out_rows.as_deref()) {
        splits.push(("test-held-out-orders", original, rows, TEST_DELAY));
    }
    let long_rows: Vec<_> = if let Some(settings) = long_recall {
        let orders = held_out.ok_or("long recall requires held-out write orders")?;
        [256, 1024].into_iter().map(|delay| (delay, long_delay_rows(orders, delay, settings.mode))).collect()
    } else {
        Vec::new()
    };
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: (FIRST_TARGET + TEST_DELAY + 2) as u64,
        vocabulary_size: (VOCABULARY + COPY_WIDTH) as u64,
    };
    let limit = NonZeroUsize::new(FIRST_TARGET + training_delays[1] + 1).unwrap();
    let geometry_columns = held_out.map_or("", |_| {
        ",mean_abs_key_cosine,key_pairs,mean_key_cosine_distance,matched_keys,zero_keys"
    });
    let gate_columns = gate_training.map_or("", |_| ",gate_first_value,gate_first_filler,gate_last_filler");
    let seeds = if let Some((study, seed)) = probe.as_ref() {
        let header = match study {
            Study::Matrix => h70::HEADER,
            Study::Gate => h70_gate::HEADER,
        };
        println!("{header}");
        std::slice::from_ref(seed)
    } else {
        println!(
            "seed,arm,trained_address_coefficients,address_coefficients,state_floats,updates,train_targets,train_seconds,split,delay,nll,correct,targets,query_pair_correct,query_pairs,write_pair_correct,write_pairs,write_swap_margin{geometry_columns}{gate_columns}"
        );
        &[11, 37, 91][..]
    };
    for &seed in seeds {
        let checkpoint = TokenModel::from_size_with_seed(size, seed)?
            .into_model()
            .training_checkpoint()?;
        for (arm, train_addresses, separate) in [
            ("identity", false, false),
            ("shared", true, false),
            ("separate", true, true),
        ] {
            if probe.is_some() && !train_addresses {
                continue;
            }
            let mut model = TokenModel::from_checkpoint(&checkpoint)?;
            let width = NonZeroUsize::new(model.config().readout_width).unwrap();
            let shape = AssociationProjectionShape {
                input: width,
                output: width,
            };
            let coefficients = shape.coefficient_count()?;
            let identity = LinearAssociationProjection::new(
                shape,
                (0..coefficients)
                    .map(|index| f32::from(index / width == index % width))
                    .collect(),
            )?;
            let mut memory = AddressedAssociativeReadout {
                options: AssociativeReadout {
                    retention: 0.995,
                    mix: 0.5,
                    write_rule,
                },
                addresses: AssociativeAddresses::Linear {
                    query: separate.then(|| identity.clone()),
                    key: identity,
                },
                gate: gate_training.map(|_| AssociativeWriteGate {
                    weights: vec![0.0; width.get()],
                    bias: 9.0_f32.ln(),
                }),
            };
            let rates = AssociativeTrainingRates {
                addresses: train_addresses.then(|| Sgd::new(0.3)).transpose()?,
                gate: gate_training.filter(|mode| *mode != GateTraining::Fixed).map(|_| Sgd::new(0.3)).transpose()?,
                ..AssociativeTrainingRates::default()
            };
            let time = Instant::now();
            let mut updates = 0;
            let mut targets = 0;
            for epoch in 0..EPOCHS {
                let replace_fillers = epoch % 4 >= 2;
                let shuffled = (replace_fillers && shuffled_fillers).then(|| {
                    let source = if epoch % 2 == 0 { train } else { alternate_train.unwrap_or(train) };
                    training_rows(source, LongRecall::Shuffled(epoch as u64))
                });
                let rows = shuffled.as_ref().unwrap_or_else(|| {
                    match (epoch % 2, replace_fillers && mixed_fillers) {
                        (0, false) => &train_rows,
                        (_, false) => alternate_train_rows.as_ref().unwrap_or(&train_rows),
                        (0, true) => varied_train_rows.as_ref().expect("varied training rows"),
                        (_, true) => alternate_varied_rows.as_ref().or(varied_train_rows.as_ref())
                            .expect("varied training rows"),
                    }
                });
                for (short, long) in rows[0].chunks(BATCH).zip(rows[1].chunks(BATCH)) {
                    for (delay, batch) in training_delays.into_iter().zip([short, long]) {
                        let report = if train_previous_write_features {
                            model.train_batch_with_previous_associative_write_features(
                                batch, &mut memory, rates, limit, FIRST_TARGET + delay,
                                &previous_write_positions(FIRST_TARGET + delay + 1),
                            )?
                        } else {
                            model.train_batch_with_addressed_associative_memory_on_suffix(
                                batch, &mut memory, rates, limit, FIRST_TARGET + delay,
                            )?
                        };
                        targets += report.tokens;
                        updates += 1;
                    }
                }
            }
            let seconds = time.elapsed().as_secs_f64();
            if targets != EPOCHS * train.len() * TRAIN_DELAYS.len() {
                return Err("unequal keyed-recall training budget".into());
            }
            if let Some((study, _)) = probe {
                let orders = held_out.ok_or("H70 needs unseen orders")?;
                if study == Study::Gate {
                    return h70_gate::run(&mut model, &memory, train, orders, seed);
                }
                h70::run(&mut model, &memory, orders, seed, arm, updates, targets)?;
                continue;
            }
            let count = coefficients * (1 + usize::from(separate));
            let trained = count * usize::from(train_addresses);
            let mut geometry = std::collections::BTreeMap::new();
            if let Some(held_out) = held_out {
                let AssociativeAddresses::Linear { key, .. } = &memory.addresses else {
                    unreachable!("recall benchmark uses linear addresses");
                };
                let groups = [("test", test), ("test-reversed", reverse),
                              ("test-held-out-orders", held_out)];
                for (index, (name, orders)) in groups.into_iter().enumerate() {
                    let baseline = address_geometry(&mut model, key, test, orders, false)?;
                    if previous_write_features {
                        geometry.insert(VALUE_TOKEN_SPLITS[index], baseline.clone());
                        geometry.insert(ADDRESS_TOKEN_SPLITS[index],
                                        address_geometry(&mut model, key, test, orders, true)?);
                    }
                    geometry.insert(name, baseline);
                }
            }
            let gate_stats = memory.gate.as_ref().map(|gate| gate_summary(&mut model, gate, &test_rows[2]))
                .transpose()?.unwrap_or_default();
            let print = |split: &str, delay, metrics: Metrics| {
                    let geometry = if delay == TEST_DELAY {
                        geometry.get(split).map(String::as_str)
                    } else {
                        None
                    }.unwrap_or(if held_out.is_some() { ",,,,," } else { "" });
                    println!(
                        "{seed},{arm},{trained},{count},{coefficients},{updates},{targets},{seconds:.6},{split},{delay},{:.9},{},{},{},{},{},{},{:.9}{geometry}{gate_stats}",
                        metrics.nll,
                        metrics.correct,
                        metrics.targets,
                        metrics.query_pair_correct,
                        metrics.query_pairs,
                        metrics.write_pair_correct,
                        metrics.write_pairs,
                        metrics.write_swap_margin,
                    );
            };
            let readout = DeclarativeReadout::AddressedAssociative(memory);
            score(&mut model, &splits, &readout, ScoringPath::Packed, print)?;
            if previous_write_features {
                let sources = splits.iter().filter(|split| split.3 == TEST_DELAY);
                for (path, names) in [
                    (ScoringPath::CurrentToken, VALUE_TOKEN_SPLITS),
                    (ScoringPath::PreviousToken, ADDRESS_TOKEN_SPLITS),
                ] {
                    let matched = sources.clone().zip(names)
                        .map(|(&(_, original, rows, delay), name)| (name, original, rows, delay))
                        .collect::<Vec<_>>();
                    score(&mut model, &matched, &readout, path, print)?;
                }
            }
            if let Some((orders, settings)) = held_out.zip(long_recall) {
                let hold_filler = settings.mode == LongRecall::HoldFiller;
                let (name, path) = match (train_previous_write_features, hold_filler) {
                    (true, false) => ("test-held-out-address-token", ScoringPath::PreviousToken),
                    (false, false) => ("test-held-out-value-token", ScoringPath::CurrentToken),
                    (true, true) => ("test-held-out-address-token", ScoringPath::PreviousTokenHoldFiller),
                    (false, true) => ("test-held-out-value-token", ScoringPath::CurrentTokenHoldFiller),
                };
                let long_readout = if settings.unit_retention {
                    let mut modified = readout.clone();
                    let DeclarativeReadout::AddressedAssociative(readout) = &mut modified else {
                        unreachable!("recall benchmark uses an addressed readout");
                    };
                    readout.options.retention = 1.0;
                    modified
                } else {
                    readout
                };
                for (delay, rows) in &long_rows {
                    score(&mut model, &[(name, orders, rows, *delay)], &long_readout, path, print)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffled_fillers_keep_counts_and_share_prefixes_across_delays() {
        let examples = queries(&[vec![0, 2, 1, 0]], false);
        let short = long_delay_rows(&examples, 16, LongRecall::Shuffled(HELD_OUT_FILLER_SEED));
        let long = long_delay_rows(&examples, 32, LongRecall::Shuffled(HELD_OUT_FILLER_SEED));
        let cyclic = long_delay_rows(&examples, 16, LongRecall::Varied);
        let filler_start = 2 * COPY_WIDTH;
        assert_ne!(short[0], cyclic[0]);
        let training_order = long_delay_rows(&examples, 16, LongRecall::Shuffled(2));
        assert_ne!(short[0], training_order[0]);
        for ((short, long), cyclic) in short.iter().zip(long).zip(cyclic) {
            assert_eq!(short[..filler_start + 16], long[..filler_start + 16]);
            assert_eq!(short[filler_start + 16..], long[filler_start + 32..]);
            let mut reordered = short[filler_start..filler_start + 16].to_vec();
            let mut control = cyclic[filler_start..filler_start + 16].to_vec();
            reordered.sort_unstable();
            control.sort_unstable();
            assert_eq!(reordered, control);
        }
    }

    #[test]
    fn varied_fillers_preserve_the_written_pairs_marker_and_query() {
        let examples = queries(&[vec![0, 2, 1, 0]], false);
        let repeated = long_delay_rows(&examples, 4, LongRecall::Repeated);
        let varied = long_delay_rows(&examples, 4, LongRecall::Varied);
        for (control, other) in repeated.iter().zip(varied) {
            assert_eq!(control[..2 * COPY_WIDTH], other[..2 * COPY_WIDTH]);
            assert_eq!(control[2 * COPY_WIDTH + 4..], other[2 * COPY_WIDTH + 4..]);
            assert_eq!(other[2 * COPY_WIDTH..2 * COPY_WIDTH + 4],
                       [VALUES, VALUES + 1, VALUES + 2, VALUES + 3]);
        }
    }

    #[test]
    fn address_cosine_preserves_sign_and_excludes_zero_keys() {
        assert_eq!(cosine(&[2.0, 0.0], &[0.0, 3.0]), Some(0.0));
        assert_eq!(cosine(&[2.0, 0.0], &[-3.0, 0.0]), Some(-1.0));
        assert_eq!(cosine(&[0.0, 0.0], &[0.0, 3.0]), None);
    }

    #[test]
    fn write_substitution_changes_only_the_queried_value_and_target() {
        let rows = delayed_rows(
            &queries(&[vec![0, 2, 1, 0], vec![0, 2, 0, 0]], false),
            TEST_DELAY,
        );
        let alternates = alternate_writes(&rows, TEST_DELAY);
        assert_eq!(alternates.len(), 8);
        for (index, alternate) in alternates {
            let row = &rows[index];
            let changes: Vec<_> = row
                .iter()
                .zip(&alternate)
                .enumerate()
                .filter_map(|(i, (original, changed))| (original != changed).then_some(i))
                .collect();
            assert_eq!(changes.len(), 2);
            assert_eq!(changes[1], row.len() - 1);
            assert_eq!(row[changes[0]], row[changes[1]]);
            assert_eq!(alternate[changes[0]], alternate[changes[1]]);
        }
    }

    #[test]
    fn delaying_recall_preserves_writes_and_uses_a_disjoint_query_vocabulary() {
        let examples = queries(&[vec![0, 2, 1, 0]], false);
        for (original, delayed) in examples.iter().zip(delayed_rows(&examples, TEST_DELAY)) {
            assert_eq!(original[..FIRST_TARGET - 1], delayed[..FIRST_TARGET - 1]);
            assert_eq!(
                delayed[FIRST_TARGET + TEST_DELAY],
                VOCABULARY + original[FIRST_TARGET] - VALUES
            );
            assert_eq!(delayed.last(), original.last());
            assert!(
                delayed[FIRST_TARGET - 1..FIRST_TARGET + TEST_DELAY]
                    .iter()
                    .all(|&token| token == VOCABULARY - 1)
            );
        }
    }
}
