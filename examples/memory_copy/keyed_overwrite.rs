//! Delayed retrieval of overwritten and preserved values from the same prefix.

use nerva::{
    framework::mechanism::{
        AssociationProjectionShape, LinearAssociationProjection, OrderedAddresses, OrderedReadOrder,
    },
    training::Sgd,
};
use nerva_token::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeReadout,
    AssociativeTrainingRates, AssociativeWriteRule, KeyedAssociativeReadout, KeyedRecallAddresses,
    KeyedRole, ModelSize, OrderedAssociativeReadout, OrderedRecallAddresses, SplitMix64,
    TokenMemorySession, TokenModel, TokenResult,
};
use std::{num::NonZeroUsize, time::Instant};

const KEYS: usize = 3;
const VALUES: usize = 4;
const ENTRY: usize = VALUES;
const QUERY: usize = ENTRY + KEYS * VALUES;
const MARKER: usize = QUERY + KEYS;
const STOP: usize = MARKER + 1;
const FILL: usize = STOP + 1;
const VOCABULARY: usize = FILL + 1;
const TRAIN_GAPS: [usize; 2] = [4, 16];
const TEST_GAPS: [usize; 3] = [16, 64, 1024];
const UPDATES: usize = 192;
const CASES_PER_BATCH: usize = 16;
const MAX_GENERATED: usize = 4;
const QUERY_ORDERS: [[usize; KEYS]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Clone, Copy)]
struct Case {
    initial: [usize; KEYS],
    order: [usize; KEYS],
    replaced: usize,
    delta: usize,
}

impl Case {
    fn value(self, key: usize) -> usize {
        (self.initial[key] + if self.replaced == key { self.delta } else { 0 }) % VALUES
    }

    fn prompt(self, key: usize, gap: usize, offset: usize) -> Vec<usize> {
        let entry = |key, value| ENTRY + key * VALUES + (value + offset) % VALUES;
        let mut sequence = self
            .order
            .iter()
            .map(|&key| entry(key, self.initial[key]))
            .collect::<Vec<_>>();
        sequence.push(entry(self.replaced, self.value(self.replaced)));
        sequence.extend(std::iter::repeat_n(FILL, gap));
        sequence.extend([MARKER, QUERY + key]);
        sequence
    }
}

fn varied_tokens(seed: u64) -> impl Iterator<Item = usize> {
    let mut random = SplitMix64::new(seed);
    // Values and FILL are neutral to both address roles and the write mask.
    let alphabet = [0, 1, 2, 3, FILL];
    std::iter::from_fn(move || Some(alphabet[(random.next_u64() % alphabet.len() as u64) as usize]))
}

fn shuffled<T>(rows: &mut [T], seed: u64) {
    let mut random = SplitMix64::new(seed);
    for index in (1..rows.len()).rev() {
        rows.swap(index, (random.next_u64() % (index as u64 + 1)) as usize);
    }
}

fn cases(groups: &[usize]) -> Vec<Case> {
    let mut rows = Vec::new();
    for &group in groups {
        for base in 0..VALUES {
            for replaced in 0..KEYS {
                for delta in 1..VALUES {
                    let initial = [
                        base,
                        (base + group % VALUES) % VALUES,
                        (base + group / VALUES) % VALUES,
                    ];
                    let first = (base + delta + replaced) % KEYS;
                    let second = (first + 1 + group % 2) % KEYS;
                    let order = [first, second, KEYS - first - second];
                    rows.push(Case {
                        initial,
                        order,
                        replaced,
                        delta,
                    });
                }
            }
        }
    }
    rows
}

enum Readout {
    Backbone,
    Ordered(OrderedAssociativeReadout),
    Learned(AddressedAssociativeReadout),
    Keyed(KeyedAssociativeReadout),
}

fn write_mask() -> [bool; VOCABULARY] {
    std::array::from_fn(|token| (ENTRY..QUERY).contains(&token))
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
            Self::Learned(readout) => {
                model.masked_associative_memory_session(readout.clone(), &write_mask())
            }
            Self::Keyed(readout) => model.keyed_associative_memory_session(readout.clone()),
        }
    }
}

#[derive(Default)]
struct Score {
    joint_exact: usize,
    answer_count: usize,
    exact: usize,
    replaced_correct: usize,
    stale: usize,
    preserved_correct: usize,
    stopped_at_two: usize,
    counterfactual_correct: usize,
    counterfactual_both: usize,
    session_joint_exact: usize,
    session_replaced_correct: usize,
    session_preserved_correct: usize,
}

impl Score {
    fn update(
        &mut self,
        model: &mut TokenModel,
        readout: &Readout,
        case: Case,
        gap: usize,
    ) -> TokenResult<()> {
        let mut joint = true;
        for key in 0..KEYS {
            let value = case.value(key);
            let expected = [value, STOP];
            let generate = |model: &mut TokenModel, offset| -> TokenResult<Vec<usize>> {
                let prompt = case.prompt(key, gap, offset);
                let mut sequence =
                    readout
                        .session(model)?
                        .greedy_until(&prompt, MAX_GENERATED, STOP)?;
                Ok(sequence.split_off(prompt.len()))
            };
            let output = generate(model, 0)?;
            let shifted = generate(model, 1)?;
            let first_correct = output.first() == Some(&value);
            let exact = output == expected;
            let shifted_correct = shifted.first() == Some(&((value + 1) % VALUES));
            self.answer_count += 1;
            self.exact += usize::from(exact);
            self.stopped_at_two += usize::from(output.len() == 2 && output[1] == STOP);
            self.counterfactual_correct += usize::from(shifted_correct);
            self.counterfactual_both += usize::from(first_correct && shifted_correct);
            joint &= exact;
            if key == case.replaced {
                self.replaced_correct += usize::from(first_correct);
                self.stale += usize::from(output.first() == Some(&case.initial[key]));
            } else {
                self.preserved_correct += usize::from(first_correct);
            }
        }
        self.joint_exact += usize::from(joint);
        self.score_continuing_session(model, readout, case, gap, QUERY_ORDERS[3])?;
        Ok(())
    }

    fn score_continuing_session(
        &mut self,
        model: &mut TokenModel,
        readout: &Readout,
        case: Case,
        gap: usize,
        relative_order: [usize; KEYS],
    ) -> TokenResult<()> {
        let order = relative_order.map(|offset| (case.replaced + offset) % KEYS);
        let first = case.prompt(order[0], gap, 0);
        let mut session = readout.session(model)?;
        let mut joint = true;
        for (position, key) in order.into_iter().enumerate() {
            let query = [QUERY + key];
            let prompt = if position == 0 {
                first.as_slice()
            } else {
                &query
            };
            let all = session.greedy_until(prompt, MAX_GENERATED, STOP)?;
            let answer = &all[prompt.len()..];
            let value = case.value(key);
            joint &= answer == [value, STOP];
            if key == case.replaced {
                self.session_replaced_correct += usize::from(answer.first() == Some(&value));
            } else {
                self.session_preserved_correct += usize::from(answer.first() == Some(&value));
            }
        }
        self.session_joint_exact += usize::from(joint);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Training {
    FirstRead,
    Rewrite,
    Mixed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Study {
    Standard,
    QueryOrders,
    SessionUpdate {
        rewrite_gaps: &'static [usize],
        varied_filler: bool,
        query_marker: bool,
        reset_backbone: bool,
        memory_only: bool,
        training: Training,
        exact_write: bool,
    },
}

struct RewriteProbe {
    gap: usize,
    replace: bool,
    filler_seed: Option<u64>,
    query_marker: bool,
    reset_backbone: bool,
    memory_only: bool,
}

#[derive(Default)]
struct UpdateScore {
    before_exact: usize,
    after_exact: usize,
    stale: usize,
    preserved_exact: usize,
    all_exact: usize,
}

impl UpdateScore {
    fn evaluate(
        &mut self,
        model: &mut TokenModel,
        readout: &Readout,
        case: Case,
        gap: usize,
        probe: &RewriteProbe,
    ) -> TokenResult<()> {
        let key = case.replaced;
        let old = case.value(key);
        let new = if probe.replace { (old + 1) % VALUES } else { old };
        let mut session = readout.session(model)?;
        let answer = |session: &mut TokenMemorySession<'_>, prompt: &[usize]| -> TokenResult<Vec<usize>> {
            let mut output = session.greedy_until(prompt, MAX_GENERATED, STOP)?;
            Ok(output.split_off(prompt.len()))
        };
        let before = answer(&mut session, &case.prompt(key, gap, 0))? == [old, STOP];
        session.forward(ENTRY + key * VALUES + new)?;
        let stored = session.keyed_context_values().map(<[f32]>::to_vec);
        if let Some(seed) = probe.filler_seed {
            for token in varied_tokens(seed).take(probe.gap) {
                session.forward(token)?;
            }
        } else {
            for _ in 0..probe.gap {
                session.forward(FILL)?;
            }
        }
        if probe.reset_backbone {
            session.reset_backbone()?;
        }
        if probe.query_marker {
            session.forward(MARKER)?;
        }
        if let Some(stored) = stored {
            let current = session.keyed_context_values().ok_or("missing keyed context")?;
            if !stored.iter().map(|value| value.to_bits()).eq(current.iter().map(|value| value.to_bits())) {
                return Err("non-writing prefix changed the keyed association matrix at unit retention".into());
            }
        }
        let output = if probe.memory_only {
            let mut output = session.greedy_until_with_context_mix(&[QUERY + key], MAX_GENERATED, STOP, 1.0)?;
            output.split_off(1)
        } else {
            answer(&mut session, &[QUERY + key])?
        };
        let after = output == [new, STOP];
        let mut preserved = true;
        for other in (0..KEYS).filter(|&other| other != key) {
            let exact = answer(&mut session, &[QUERY + other])? == [case.value(other), STOP];
            self.preserved_exact += usize::from(exact);
            preserved &= exact;
        }
        self.before_exact += usize::from(before);
        self.after_exact += usize::from(after);
        self.stale += usize::from(probe.replace && output.first() == Some(&old));
        self.all_exact += usize::from(before && after && preserved);
        Ok(())
    }
}

pub(super) fn run(study: Study) -> TokenResult<()> {
    let mut groups: Vec<_> = (0..VALUES * VALUES).collect();
    shuffled(&mut groups, 20261222);
    let (training_groups, heldout) = groups.split_at(8);
    let (validation_groups, test_groups) = heldout.split_at(4);
    let mut train = cases(training_groups);
    shuffled(&mut train, 1001);
    let validation = cases(validation_groups);
    let test = cases(test_groups);
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 2,
        context_length: (KEYS + TEST_GAPS[2] + MAX_GENERATED + 3) as u64,
        vocabulary_size: VOCABULARY as u64,
    };
    let training = match study {
        Study::SessionUpdate { training, .. } => training,
        _ => Training::FirstRead,
    };
    let train_rewrites = training != Training::FirstRead;
    let exact_write = matches!(study, Study::SessionUpdate { exact_write: true, .. });
    let maximum_gap = TRAIN_GAPS[1];
    let limit = NonZeroUsize::new(if train_rewrites {
        KEYS + 2 * maximum_gap + 9
    } else {
        KEYS + maximum_gap + 4
    }).unwrap();
    let options = AssociativeReadout {
        mix: 0.75,
        retention: 1.0,
        write_rule: AssociativeWriteRule::Delta,
    };
    let rates = AssociativeTrainingRates {
        addresses: Some(Sgd::new(0.3)?),
        ..AssociativeTrainingRates::default()
    };
    if matches!(study, Study::SessionUpdate { .. }) {
        println!(
            "seed,arm,updates,train_targets,split,gap,rewrite_gap,filler,query_marker,reset_backbone,memory_only,train_rewrites,rewrite_targets,exact_write,write,cases,before_exact,after_exact,stale,preserved_exact,all_exact"
        );
    } else if study == Study::QueryOrders {
        println!(
            "seed,arm,updates,train_targets,split,gap,relative_order,cases,session_joint_exact,session_replaced_correct,session_preserved_correct"
        );
    } else {
        println!(
            "seed,arm,updates,train_targets,train_seconds,state_floats,address_coefficients,split,gap,cases,answers,exact,joint_exact,replaced_correct,stale,preserved_correct,stopped_at_two,counterfactual_correct,counterfactual_both,session_joint_exact,session_replaced_correct,session_preserved_correct"
        );
    }
    for seed in [7, 29, 71] {
        let backbone = TokenModel::from_size_with_seed(size, seed)?.into_model();
        let initial = backbone.training_checkpoint()?;
        let ordered = Readout::Ordered(OrderedAssociativeReadout {
            options,
            addresses: OrderedRecallAddresses {
                order: OrderedAddresses {
                    capacity: NonZeroUsize::new(KEYS + 1).unwrap(),
                    read_order: OrderedReadOrder::InOrder,
                },
                marker: MARKER,
                write_mask: write_mask().to_vec(),
            },
        });
        let width = NonZeroUsize::new(backbone.config().readout_width).unwrap();
        let shape = AssociationProjectionShape {
            input: width,
            output: width,
        };
        let coefficients = shape.coefficient_count()?;
        let identity = LinearAssociationProjection::new(
            shape,
            (0..coefficients)
                .map(|i| f32::from(i / width == i % width))
                .collect(),
        )?;
        let learned = Readout::Learned(AddressedAssociativeReadout {
            options,
            addresses: AssociativeAddresses::Linear {
                key: identity.clone(),
                query: Some(identity),
            },
            gate: None,
        });
        let keyed = Readout::Keyed(KeyedAssociativeReadout {
            options: AssociativeReadout {
                write_rule: if exact_write { AssociativeWriteRule::NormalizedDelta } else { options.write_rule },
                ..options
            },
            addresses: KeyedRecallAddresses {
                capacity: NonZeroUsize::new(KEYS).unwrap(),
                roles: (0..VOCABULARY)
                    .map(|token| match token {
                        ENTRY..QUERY => KeyedRole::Write((token - ENTRY) / VALUES),
                        QUERY..MARKER => KeyedRole::Read(token - QUERY),
                        _ => KeyedRole::Hold,
                    })
                    .collect(),
            },
        });
        for (arm, mut readout, address_params) in [
            ("backbone", Readout::Backbone, 0),
            ("ordered", ordered, 0),
            ("learned", learned, 2 * coefficients),
            ("keyed", keyed, 0),
        ] {
            let mut model = TokenModel::from_checkpoint(&initial)?;
            let state = readout.session(&mut model)?.stored_values();
            let mut targets = 0;
            let mut rewrite_targets = 0;
            let start = Instant::now();
            for step in 0..UPDATES {
                let gap = TRAIN_GAPS[step % TRAIN_GAPS.len()];
                let round = step / TRAIN_GAPS.len();
                // Both types see the same case batch at both gaps in mixed mode.
                let (rewrite, batch) = match training {
                    Training::FirstRead => (false, round),
                    Training::Rewrite => (true, round),
                    Training::Mixed => (round % 2 == 1, round / 2),
                };
                let mut sequences = Vec::with_capacity(CASES_PER_BATCH * KEYS);
                for index in 0..CASES_PER_BATCH {
                    let case =
                        train[(batch * CASES_PER_BATCH + index) % train.len()];
                    for key in 0..KEYS {
                        let mut sequence = case.prompt(key, gap, 0);
                        let previous_value = case.value(key);
                        sequence.extend([previous_value, STOP]);
                        if rewrite {
                            let replace = (batch + index + key) % 2;
                            let value = (previous_value + replace) % VALUES;
                            sequence.push(ENTRY + key * VALUES + value);
                            sequence.extend(varied_tokens(741_093 + (step * CASES_PER_BATCH + index) as u64).take(gap));
                            sequence.extend([MARKER, QUERY + key, value, STOP]);
                        }
                        sequences.push(sequence);
                    }
                }
                let first = sequences[0].len() - 3;
                let report = match &mut readout {
                    Readout::Backbone => model.train_batch_supervised_suffix(&sequences, first)?,
                    Readout::Ordered(readout) => model
                        .train_batch_with_ordered_associative_memory_on_suffix(
                            &sequences, readout, None, limit, first,
                        )?,
                    Readout::Learned(readout) => model
                        .train_batch_with_masked_associative_memory_on_suffix(
                            &sequences,
                            readout,
                            rates,
                            limit,
                            first,
                            &write_mask(),
                        )?,
                    Readout::Keyed(readout) => model
                        .train_batch_with_keyed_associative_memory_on_suffix(
                            &sequences, readout, None, limit, first,
                        )?,
                };
                targets += report.tokens;
                if rewrite {
                    rewrite_targets += report.tokens;
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            if targets != UPDATES * CASES_PER_BATCH * KEYS * 2 {
                return Err("unequal keyed-overwrite training budget".into());
            }
            for (split, delays, rows) in [
                ("validation", TRAIN_GAPS.as_slice(), validation.as_slice()),
                ("test", TEST_GAPS.as_slice(), test.as_slice()),
            ] {
                for &gap in delays {
                    if let Study::SessionUpdate { rewrite_gaps, varied_filler, query_marker, reset_backbone, memory_only, .. } = study {
                        let keyed = matches!(readout, Readout::Keyed(_));
                        let memory_only = memory_only && keyed;
                        let exact_write = exact_write && keyed;
                        let filler = if varied_filler { "varied" } else { "repeat" };
                        for &rewrite_gap in rewrite_gaps {
                            for (label, replace) in [("same", false), ("changed", true)] {
                                let mut score = UpdateScore::default();
                                for (index, &case) in rows.iter().enumerate() {
                                    score.evaluate(
                                        &mut model,
                                        &readout,
                                        case,
                                        gap,
                                        &RewriteProbe {
                                            gap: rewrite_gap,
                                            replace,
                                            filler_seed: varied_filler.then_some(93_071 + index as u64),
                                            query_marker,
                                            reset_backbone,
                                            memory_only,
                                        },
                                    )?;
                                }
                                println!(
                                    "{seed},{arm},{UPDATES},{targets},{split},{gap},{rewrite_gap},{filler},{query_marker},{reset_backbone},{memory_only},{train_rewrites},{rewrite_targets},{exact_write},{label},{},{},{},{},{},{}",
                                    rows.len(),
                                    score.before_exact,
                                    score.after_exact,
                                    score.stale,
                                    score.preserved_exact,
                                    score.all_exact,
                                );
                            }
                        }
                        continue;
                    }
                    if study == Study::QueryOrders {
                        for order in QUERY_ORDERS {
                            let mut score = Score::default();
                            for &case in rows {
                                score.score_continuing_session(
                                    &mut model, &readout, case, gap, order,
                                )?;
                            }
                            let [first, second, third] = order;
                            println!(
                                "{seed},{arm},{UPDATES},{targets},{split},{gap},{first}{second}{third},{},{},{},{}",
                                rows.len(),
                                score.session_joint_exact,
                                score.session_replaced_correct,
                                score.session_preserved_correct,
                            );
                        }
                        continue;
                    }
                    let mut score = Score::default();
                    for &case in rows {
                        score.update(&mut model, &readout, case, gap)?;
                    }
                    println!(
                        "{seed},{arm},{UPDATES},{targets},{elapsed:.6},{state},{address_params},{split},{gap},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        rows.len(),
                        score.answer_count,
                        score.exact,
                        score.joint_exact,
                        score.replaced_correct,
                        score.stale,
                        score.preserved_correct,
                        score.stopped_at_two,
                        score.counterfactual_correct,
                        score.counterfactual_both,
                        score.session_joint_exact,
                        score.session_replaced_correct,
                        score.session_preserved_correct,
                    );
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
    fn overwrite_order_and_counterfactual_are_controlled() {
        for case in cases(&[0, 4, 7, 9]) {
            assert_ne!(case.initial[case.replaced], case.value(case.replaced));
            let mut order = case.order;
            order.sort_unstable();
            assert_eq!(order, [0, 1, 2]);
            for key in 0..KEYS {
                let before = case.prompt(key, 16, 0);
                let shifted = case.prompt(key, 16, 1);
                assert_eq!(&before[KEYS + 1..], &shifted[KEYS + 1..]);
                assert_eq!(
                    before[KEYS],
                    ENTRY + case.replaced * VALUES + case.value(case.replaced)
                );
                if key != case.replaced {
                    assert_eq!(case.initial[key], case.value(key));
                }
            }
        }
    }

    #[test]
    fn shifting_values_keeps_all_counterfactuals_in_the_same_data_split() {
        let group = |values: [usize; KEYS]| {
            (values[1] + VALUES - values[0]) % VALUES
                + VALUES * ((values[2] + VALUES - values[0]) % VALUES)
        };
        for index in 0..VALUES * VALUES {
            for case in cases(&[index]) {
                assert_eq!(group(case.initial), index);
                assert_eq!(group(case.initial.map(|value| (value + 1) % VALUES)), index);
            }
        }
    }
}
