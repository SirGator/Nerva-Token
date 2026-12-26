#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, shuffled_copy_sequences};
use nerva::{
    framework::mechanism::{
        AssociationEvent, AssociationEventError, AssociationEvents, ExecutionMode,
        LinearAssociativeMemory, MapMechanismError, PlanSpec, PortRegistry,
    },
    training::Sgd,
};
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
    ordered_queries(payloads, |rotation, offset| {
        let step = if reverse { COPY_WIDTH - 1 - offset } else { offset };
        (rotation + step) % COPY_WIDTH
    })
}

const HELD_OUT_ORDERS: [[usize; COPY_WIDTH]; 4] = [
    [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2],
];

fn held_out_order_queries(payloads: &[Vec<usize>]) -> Vec<Vec<usize>> {
    HELD_OUT_ORDERS.iter().flat_map(|order| {
        ordered_queries(payloads, |rotation, offset| order[(rotation + offset) % COPY_WIDTH])
    }).collect()
}

fn ordered_queries(
    payloads: &[Vec<usize>],
    key_at: impl Fn(usize, usize) -> usize,
) -> Vec<Vec<usize>> {
    let mut examples = Vec::new();
    for payload in payloads {
        for rotation in 0..COPY_WIDTH {
            for query in 0..COPY_WIDTH {
                let mut sequence = Vec::new();
                for offset in 0..COPY_WIDTH {
                    let key = key_at(rotation, offset);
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

fn one_hot(width: usize, index: usize) -> Vec<f32> {
    let mut row = vec![0.0; width];
    row[index] = 1.0;
    row
}

fn association_events(sequence: &[usize]) -> Vec<AssociationEvent> {
    let mut events = Vec::new();
    for &[key, value] in sequence[..2 * COPY_WIDTH].as_chunks::<2>().0 {
        events.push(AssociationEvent::Key(one_hot(COPY_WIDTH, key - VALUES)));
        events.push(AssociationEvent::Value(one_hot(VALUES, value)));
    }
    events.push(AssociationEvent::Query(one_hot(
        COPY_WIDTH,
        sequence[FIRST_TARGET] - VALUES,
    )));
    events
}

#[path = "key_value_recall/addresses.rs"]
mod addresses;
#[path = "key_value_recall/projected.rs"]
mod projected;
#[path = "key_value_recall/edges.rs"]
mod edges;

fn explicit_reference(
    splits: [(&str, &[Vec<usize>]); 3],
    rule: AssociativeWriteRule,
) -> TokenResult<()> {
    let key_width = NonZeroUsize::new(COPY_WIDTH).expect("positive key vocabulary");
    let value_width = NonZeroUsize::new(VALUES).expect("positive value vocabulary");
    let mut registry = PortRegistry::<AssociationEventError>::default();
    registry.register(
        "events".into(),
        AssociationEvents::new(key_width, value_width),
    )?;
    registry.register(
        "memory".into(),
        MapMechanismError::new(
            LinearAssociativeMemory::new(key_width, value_width, 1.0)?.with_write_rule(rule),
            AssociationEventError::from,
        ),
    )?;
    let plan = registry.compile::<AssociationEvent, Vec<f32>>(
        &PlanSpec::Sequence(vec![
            PlanSpec::Call("events".into()),
            PlanSpec::Call("memory".into()),
        ]),
        ExecutionMode::TokenInference,
        2,
    )?;
    let name = match rule {
        AssociativeWriteRule::Additive => "explicit-additive",
        AssociativeWriteRule::Delta => "explicit-delta",
        AssociativeWriteRule::NormalizedDelta => "explicit-normalized-delta",
    };
    for (split, sequences) in splits {
        let mut hits = Vec::with_capacity(sequences.len());
        let mut session = plan.session()?;
        for sequence in sequences {
            session.reset()?;
            let mut value = None;
            for event in association_events(sequence) {
                value = Some(session.run(event)?);
            }
            let value = value.expect("query is always present");
            let prediction = (0..VALUES)
                .max_by(|&a, &b| value[a].total_cmp(&value[b]))
                .expect("nonempty value vocabulary");
            hits.push(prediction == sequence[FIRST_TARGET + 1]);
        }
        let (paired, total) = contrastive_pairs(sequences, &hits);
        let correct = hits.iter().filter(|&&hit| hit).count();
        println!(
            "none,{name},{split},,{correct},{},{paired},{total}",
            sequences.len()
        );
    }
    Ok(())
}

fn read_gate(coefficients: Vec<f32>) -> TokenResult<nerva_token::SynapticReadGate> {
    Ok(nerva_token::SynapticReadGate::new(
        coefficients.try_into().map_err(|_| "expected five read gate coefficients")?,
    )?)
}

fn main() -> TokenResult<()> {
    let payloads = shuffled_copy_sequences(0);
    let train = queries(&payloads[..TRAIN_END], false);
    let validation = queries(&payloads[TRAIN_END..VALIDATION_END], false);
    let test = queries(&payloads[VALIDATION_END..], false);
    let reverse = queries(&payloads[VALIDATION_END..], true);
    let mut arguments = std::env::args().skip(1);
    let mode = arguments.next();
    if let Some(command @ ("--h70-credit" | "--h70-credit-pair")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let context = arguments.next().ok_or("missing H70-O context")?;
        let path = if command == "--h70-credit" {
            Some(arguments.next().ok_or("missing H70-O budget output path")?)
        } else {
            None
        };
        if arguments.next().is_some() {
            return Err("unexpected extra H70-O argument".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::attribution::run(seed, &context, &train, &held_out, path.as_deref());
    }
    if let Some(command @ ("--h70-prediction" | "--h70-forecast-memory")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected only the H70-N graph seed".into());
        }
        return if command == "--h70-forecast-memory" {
            edges::forecast_memory::run(seed)
        } else {
            edges::surprise::run(seed)
        };
    }
    if let Some(command @ ("--h70-correction" | "--h70-plasticity")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let arm = arguments.next().ok_or("missing correction arm")?;
        if arguments.next().is_some() {
            return Err("expected graph seed and correction arm".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::correction::run(seed, &arm, &train, &held_out, command == "--h70-plasticity");
    }
    if let Some(command @ ("--h70-novelty" | "--h70-position" | "--h70-components")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected only the H70-M graph seed".into());
        }
        return edges::novelty::run(seed, command);
    }
    if mode.as_deref() == Some("--h70-release") {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected only the H70-L graph seed".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::repetition::release(seed, &train, &held_out);
    }
    if mode.as_deref() == Some("--h70-repetition") {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let rule = arguments.next().ok_or("missing write damping rule")?;
        let path = arguments.next().ok_or("missing accumulation output path")?;
        if arguments.next().is_some() {
            return Err("expected H70-L seed, write rule and accumulation output path".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::repetition::run(seed, &rule, &train, &held_out, &path);
    }
    if mode.as_deref() == Some("--h70-periodic") {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected only the H70-K graph seed".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::periodic::run(seed, &train, &held_out);
    }
    if mode.as_deref() == Some("--h70-diversity") {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let boundary = arguments.next().ok_or("missing query boundary")?;
        let masks = arguments.next().ok_or("missing H70-K mask output path")?;
        if arguments.next().is_some() {
            return Err("expected H70-K seed, query boundary and mask output path".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::diversity::run(seed, &boundary, &train, &held_out, &masks);
    }
    if let Some(command @ ("--h70-continuous" | "--h70-timeline" | "--h70-cross")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let arm = arguments.next().ok_or("missing H70-J arm")?;
        if arguments.next().is_some() {
            return Err("expected H70-J seed and arm".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return match command {
            "--h70-timeline" => edges::timeline::run(seed, &arm, &train, &held_out),
            "--h70-cross" => edges::cross::run(seed, &arm, &train, &held_out),
            _ => edges::continuous::run(seed, &arm, &train, &held_out),
        };
    }
    if mode.as_deref() == Some("--h70-dynamics-controls") {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected one graph seed".into());
        }
        return edges::dynamics::controls(seed, &train, &validation);
    }
    if let Some(command @ ("--h70-dynamics-loss" | "--h70-dynamics")) = mode.as_deref() {
        let seed = arguments.next().ok_or("missing graph seed")?.parse()?;
        let arm = arguments.next().ok_or("missing dynamics arm")?;
        let strengths = arguments.map(|s| s.parse::<f32>()).collect::<Result<Vec<_>, _>>()?;
        if command == "--h70-dynamics-loss" {
            let loss = edges::dynamics::loss(seed, &arm, &strengths, &train, &validation)?;
            println!("{loss}");
            return Ok(());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return edges::dynamics::run(seed, &arm, &strengths, &train, &held_out);
    }
    if mode.as_deref() == Some("--h70-read-validation") {
        let seed = arguments.next().ok_or("missing validation graph seed")?.parse()?;
        if arguments.next().is_some() {
            return Err("expected one validation graph seed".into());
        }
        return edges::read::validate_graph(seed, &train, &validation);
    }
    if mode.as_deref() == Some("--h70-read-activity") {
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        let seeds = arguments.map(|s| s.parse::<u64>()).collect::<Result<Vec<_>, _>>()?;
        return edges::read::activity(&seeds, &held_out);
    }
    if let Some(command @ ("--h70-fit-read" | "--h70-read" | "--h70-graph-loss" | "--h70-multigraph"
        | "--h70-fit-local" | "--h70-fit-joint" | "--h70-local"
        | "--h70-update" | "--h70-joint" | "--h70-transfer" | "--h70-constant")) = mode.as_deref()
    {
        let mut number = || -> TokenResult<u64> {
            Ok(arguments.next().ok_or("missing H70 seed")?.parse()?)
        };
        let seed = if matches!(command, "--h70-fit-local" | "--h70-fit-joint" | "--h70-fit-read") {
            None
        } else {
            Some(number()?)
        };
        let fillers = if matches!(command, "--h70-joint" | "--h70-constant" | "--h70-read" | "--h70-multigraph") {
            Some([number()?, number()?])
        } else {
            None
        };
        let coefficients = arguments.map(|s| s.parse::<f32>()).collect::<Result<Vec<_>, _>>()?;
        if let ("--h70-graph-loss", Some(seed)) = (command, seed) {
            let gate = if coefficients.is_empty() { None } else { Some(read_gate(coefficients)?) };
            println!("{}", edges::read::graph_loss(seed, gate, &train, &validation)?);
            return Ok(());
        }
        if matches!(command, "--h70-fit-read" | "--h70-read" | "--h70-multigraph") {
            let gate = read_gate(coefficients)?;
            if let (Some(seed), Some(fillers)) = (seed, fillers) {
                let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
                return edges::read::run(seed, fillers, gate, &train, &held_out, command == "--h70-multigraph");
            }
            println!("{}", edges::read::fit_loss(gate, &train, &validation)?);
            return Ok(());
        }
        let gate = nerva_token::SynapticWriteGate::new(
            coefficients.try_into().map_err(|_| "expected four local gate coefficients")?,
        )?;
        if let Some(seed) = seed {
            let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
            return match (command, fillers) {
                ("--h70-update", _) => edges::revision::run(seed, gate, &train, &held_out),
                (_, Some(seeds)) => edges::joint::run(
                    seed, seeds, gate, &train, &held_out, command == "--h70-constant",
                ),
                ("--h70-transfer", _) => edges::transfer::run(seed, gate, &train, &held_out),
                _ => edges::local::run(seed, gate, &train, &held_out),
            };
        }
        let loss = if command == "--h70-fit-joint" {
            edges::joint::fit_loss(gate, &train, &validation)?
        } else {
            edges::local::fit_loss(gate, &train, &validation)?
        };
        println!("{loss}");
        return Ok(());
    }
    let evaluation = arguments.next();
    if matches!(mode.as_deref(), Some("--h70-edges" | "--h70-stream" | "--h70-diagnosis")) {
        let seed = evaluation.ok_or("H70 needs a model seed")?.parse::<u64>()?;
        if arguments.next().is_some() {
            return Err("expected only the H70 model seed".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        if mode.as_deref() == Some("--h70-diagnosis") {
            return edges::diagnosis::run(seed, &train, &held_out);
        }
        if mode.as_deref() == Some("--h70-stream") {
            return edges::stream::run(seed, &train, &held_out);
        }
        return edges::run(seed, &train, &held_out);
    }
    let study = match mode.as_deref() {
        Some("--h70") => Some(addresses::Study::Matrix),
        Some("--h70-gate") => Some(addresses::Study::Gate),
        _ => None,
    };
    if let Some(study) = study {
        let seed = evaluation.ok_or("H70 requires one model seed")?.parse::<u64>()?;
        if arguments.next().is_some() {
            return Err("expected only the H70 model seed".into());
        }
        let held_out = held_out_order_queries(&payloads[VALIDATION_END..]);
        return addresses::run(
            addresses::RecallData {
                train: &train, alternate_train: None, validation: &validation,
                test: &test, reverse: &reverse, held_out: Some(&held_out),
            },
            AssociativeWriteRule::NormalizedDelta, true, true, None,
            Some(addresses::GateTraining::LearnedMixedFillers), false, Some((study, seed)),
        );
    }
    let gate = match evaluation.as_deref() {
        Some("--train-learned-write-gate") => Some(addresses::GateTraining::Learned),
        Some("--train-learned-write-gate-mixed-fillers") => Some(addresses::GateTraining::LearnedMixedFillers),
        Some("--train-learned-write-gate-shuffled-fillers") => Some(addresses::GateTraining::LearnedShuffledFillers),
        Some("--train-fixed-write-gate") => Some(addresses::GateTraining::Fixed),
        _ => None,
    };
    let train_previous = gate.is_some() || evaluation.as_deref() == Some("--train-previous-write-features");
    let compare_sources = train_previous || evaluation.as_deref() == Some("--previous-write-features");
    let delayed = match arguments.next().as_deref() {
        None => None,
        Some(flag) if compare_sources => {
            Some(match flag {
                "--long-recall" => addresses::LongRecall::Repeated,
                "--long-recall-varied" => addresses::LongRecall::Varied,
                "--long-recall-shuffled" => addresses::LongRecall::Shuffled(addresses::HELD_OUT_FILLER_SEED),
                "--long-recall-hold" => addresses::LongRecall::HoldFiller,
                _ => return Err(format!("unknown long recall option {flag}").into()),
            })
        }
        _ => return Err("long recall requires a write-feature comparison".into()),
    };
    let mut extended_gate_training = false;
    let mut unit_retention = false;
    for flag in arguments {
        match flag.as_str() {
            "--extended-gate-training" if gate.is_some() && delayed.is_some() && !extended_gate_training => {
                extended_gate_training = true;
            }
            "--unit-retention" if delayed.is_some() && !unit_retention => {
                unit_retention = true;
            }
            _ => return Err(format!("invalid option for the selected long recall study: {flag}").into()),
        }
    }
    let delayed = delayed.map(|mode| addresses::LongRecallSettings { mode, unit_retention });
    if evaluation.as_deref().is_some_and(|flag| {
        (flag != "--held-out-orders" && !compare_sources)
            || !mode.as_deref().is_some_and(|mode| mode.starts_with("--learned-addresses"))
    }) {
        return Err("unknown evaluation option for the selected study".into());
    }
    let projected_mode =
        match mode.as_deref() {
            Some(mode @ ("--learned-addresses" | "--learned-addresses-normalized"
                | "--learned-addresses-normalized-mixed-order")) => {
                let rule = if mode == "--learned-addresses" {
                    AssociativeWriteRule::Delta
                } else {
                    AssociativeWriteRule::NormalizedDelta
                };
                let alternate_train = (mode == "--learned-addresses-normalized-mixed-order")
                    .then(|| queries(&payloads[..TRAIN_END], true));
                let held_out = evaluation.is_some().then(|| held_out_order_queries(&payloads[VALIDATION_END..]));
                return addresses::run(
                    addresses::RecallData {
                        train: &train, alternate_train: alternate_train.as_deref(), validation: &validation,
                        test: &test, reverse: &reverse, held_out: held_out.as_deref(),
                    },
                    rule, compare_sources, train_previous, delayed, gate, extended_gate_training, None,
                );
            }
            Some("--projected") => Some(projected::Mode::Width),
            Some("--projected-overwrite") => Some(projected::Mode::Overwrite),
            Some("--projected-repeat") => Some(projected::Mode::RepeatedOverwrite),
            Some(_) => return Err(
                "expected --projected, --projected-overwrite, --projected-repeat, --learned-addresses, --learned-addresses-normalized, --learned-addresses-normalized-mixed-order or no argument"
                    .into(),
            ),
            None => None,
        };
    if let Some(mode) = projected_mode {
        return projected::run(&train, &validation, &test, &reverse, mode);
    }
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
    for rule in [AssociativeWriteRule::Additive, AssociativeWriteRule::Delta] {
        explicit_reference(
            [
                ("validation", &validation),
                ("test", &test),
                ("test-reversed", &reverse),
            ],
            rule,
        )?;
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
    fn read_gate_requires_five_valid_coefficients() {
        assert!(read_gate(vec![0.0; 4]).is_err());
        assert!(read_gate(vec![0.0; 6]).is_err());
        assert!(read_gate(vec![f32::NAN; 5]).is_err());
        let coefficients = [1.0, -2.0, 3.0, -4.0, 5.0];
        assert_eq!(read_gate(coefficients.to_vec()).unwrap().coefficients(), coefficients);
    }

    #[test]
    fn held_out_orders_cover_all_remaining_permutations() {
        let payload = vec![vec![0, 1, 2, 0]];
        let write_order = |row: Vec<usize>| row[..2 * COPY_WIDTH].iter()
            .step_by(2).copied().collect::<Vec<_>>();
        let seen: BTreeSet<_> = queries(&payload, false).into_iter()
            .chain(queries(&payload, true)).map(write_order).collect();
        let held_out: BTreeSet<_> = held_out_order_queries(&payload).into_iter()
            .map(write_order).collect();
        assert_eq!(seen.len(), 8);
        assert_eq!(held_out.len(), 16);
        assert!(seen.is_disjoint(&held_out));
    }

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
