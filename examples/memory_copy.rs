#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::{
    experiment::architecture_search::{ArchitectureSpace, Objectives, pareto_frontier},
    framework::mechanism::PlanSpec,
    training::Sgd,
};
use nerva_token::{ModelSize, MultiScaleReadout, TokenModel, TokenResult};
use std::{collections::BTreeMap, hint::black_box, num::NonZeroUsize, time::Instant};

const SEEDS: [u64; 5] = [7, 29, 71, 113, 227];
const DELAYS: [usize; 3] = [0, 16, 64];
const TRAIN_ROWS: usize = 54;
const VALIDATION_ROWS: usize = 12;
const EPOCHS: usize = 20;

fn parameter_count(model: &TokenModel, scales: usize) -> usize {
    let config = model.config();
    model.execution().edges().len()
        + VOCABULARY * (config.embedding_dim + config.readout_width + 1)
        + 2 // The continuous cell's shared memory and bias.
        + scales
}

fn main() -> TokenResult<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--search") => return search(false),
        Some("--profile") => return search(true),
        _ => {}
    }
    let epochs = std::env::args()
        .nth(1)
        .map_or(Ok(EPOCHS), |value| value.parse::<usize>())?;
    println!(
        "delay,seed,variant,updates,parameters,context_state_floats,split,targets,loss,accuracy,fast_retention,slow_retention"
    );
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let first = COPY_WIDTH + delay;
        let tape_budget = NonZeroUsize::new(train[0].len() - 1).unwrap();
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: train[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let backbone = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let checkpoint = backbone.training_checkpoint()?;
            for (variant, mix) in [("baseline", 0.0), ("multiscale", 0.35)] {
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let mut options = MultiScaleReadout {
                    mix,
                    retentions: vec![0.9, 0.99],
                };
                let rate = Sgd::new(0.1)?;
                for _ in 0..epochs {
                    model.train_batch_with_memory_on_suffix(
                        train,
                        &mut options,
                        rate,
                        tape_budget,
                        first,
                    )?;
                }
                let scales = if mix == 0.0 {
                    0
                } else {
                    options.retentions.len()
                };
                let count = parameter_count(&model, scales);
                let state = scales * model.config().readout_width;
                for (split, sequences) in [("validation", validation), ("test", test)] {
                    let (loss, accuracy, targets) = score(&mut model, sequences, &options, first)?;
                    println!(
                        "{delay},{seed},{variant},{epochs},{count},{state},{split},{targets},{:.6},{:.6},{:.6},{:.6}",
                        loss, accuracy, options.retentions[0], options.retentions[1],
                    );
                }
            }
        }
    }
    Ok(())
}

fn score(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    options: &MultiScaleReadout,
    first: usize,
) -> TokenResult<(f64, f64, usize)> {
    let mut loss = 0.0;
    let mut correct = 0;
    let mut targets = 0;
    for sequence in sequences {
        let (report, hits) = model.evaluate_memory_suffix(sequence, options.clone(), first)?;
        loss += f64::from(report.loss) * report.tokens as f64;
        targets += report.tokens;
        correct += hits;
    }
    Ok((
        loss / targets as f64,
        correct as f64 / targets as f64,
        targets,
    ))
}

struct TrainedCandidate {
    name: &'static str,
    replicas: Vec<(TokenModel, MultiScaleReadout)>,
    objectives: Objectives<2>,
    validation_accuracy: f64,
}

fn search(profile: bool) -> TokenResult<()> {
    const DELAY: usize = 64;
    let configs: [(&str, f32, &[f32]); 6] = [
        ("baseline", 0.0, &[0.9]),
        ("short", 0.35, &[0.5]),
        ("long", 0.35, &[0.99]),
        ("dual", 0.35, &[0.9, 0.99]),
        ("dual-low-mix", 0.15, &[0.9, 0.99]),
        ("dual-high-mix", 0.65, &[0.9, 0.99]),
    ];
    let space = ArchitectureSpace {
        template: PlanSpec::Call("readout".into()),
        choices: BTreeMap::from([(
            "readout".into(),
            configs
                .iter()
                .map(|(name, _, _)| PlanSpec::Call((*name).into()))
                .collect(),
        )]),
    };
    let data = shuffled_copy_sequences(DELAY);
    let (train, heldout) = data.split_at(TRAIN_ROWS);
    let (validation, test) = heldout.split_at(VALIDATION_ROWS);
    let first = COPY_WIDTH + DELAY;
    let tape_budget = NonZeroUsize::new(train[0].len() - 1).unwrap();
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: train[0].len() as u64,
        vocabulary_size: VOCABULARY as u64,
    };
    let mut initial = Vec::new();
    for seed in SEEDS {
        let model = TokenModel::from_size_with_seed(size, seed)?.into_model();
        initial.push(model.training_checkpoint()?);
    }

    let mut trained = Vec::new();
    if profile {
        println!(
            "variant,seed,train_ms,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns"
        );
    }
    for candidate in space.candidates(configs.len())? {
        let PlanSpec::Call(readout) = candidate.plan.specification() else {
            return Err("readout search requires one readout choice".into());
        };
        let &(name, mix, retentions) = configs
            .iter()
            .find(|(name, _, _)| *name == readout)
            .ok_or("unknown generated readout")?;
        let scales = if mix == 0.0 { 0 } else { retentions.len() };
        let mut replicas = Vec::new();
        let mut loss = 0.0;
        let mut accuracy = 0.0;
        let mut resources = [0; 2];
        for (seed, checkpoint) in SEEDS.into_iter().zip(&initial) {
            let mut model = TokenModel::from_checkpoint(checkpoint)?;
            resources = [
                parameter_count(&model, scales) as u128,
                (scales * model.config().readout_width * size_of::<f32>()) as u128,
            ];
            let mut options = MultiScaleReadout {
                mix,
                retentions: retentions.to_vec(),
            };
            let training_start = profile.then(Instant::now);
            for _ in 0..EPOCHS {
                model.train_batch_with_memory_on_suffix(
                    train,
                    &mut options,
                    Sgd::new(0.1)?,
                    tape_budget,
                    first,
                )?;
            }
            if let Some(start) = training_start {
                let train_ms = start.elapsed().as_secs_f64() * 1_000.0;
                let mut times = profile_inference(&mut model, validation, &options)?;
                let sum: u128 = times.iter().sum();
                let count = times.len();
                times.sort_unstable();
                let p50 = times[percentile_index(count, 50)];
                let p95 = times[percentile_index(count, 95)];
                let throughput = count as f64 * 1e9 / sum as f64;
                println!("{name},{seed},{train_ms:.3},{count},{throughput:.0},{p50},{p95}");
                continue;
            }
            let (seed_loss, seed_accuracy, _) = score(&mut model, validation, &options, first)?;
            loss += seed_loss;
            accuracy += seed_accuracy;
            replicas.push((model, options));
        }
        if profile {
            continue;
        }
        let count = replicas.len() as f64;
        trained.push(TrainedCandidate {
            name,
            replicas,
            objectives: Objectives {
                validation_loss: loss / count,
                resources,
            },
            validation_accuracy: accuracy / count,
        });
    }

    if profile {
        return Ok(());
    }
    let points: Vec<_> = trained
        .iter()
        .map(|candidate| candidate.objectives)
        .collect();
    let frontier = pareto_frontier(&points)?;
    println!(
        "variant,parameters,context_bytes,validation_loss,validation_accuracy,pareto,test_loss,test_accuracy"
    );
    for (index, candidate) in trained.iter_mut().enumerate() {
        let point = candidate.objectives;
        print!(
            "{},{},{},{:.6},{:.6},{}",
            candidate.name,
            point.resources[0],
            point.resources[1],
            point.validation_loss,
            candidate.validation_accuracy,
            frontier.contains(&index)
        );
        if frontier.contains(&index) {
            let mut loss = 0.0;
            let mut accuracy = 0.0;
            for (model, options) in &mut candidate.replicas {
                let (seed_loss, seed_accuracy, _) = score(model, test, options, first)?;
                loss += seed_loss;
                accuracy += seed_accuracy;
            }
            let count = candidate.replicas.len() as f64;
            println!(",{:.6},{:.6}", loss / count, accuracy / count);
        } else {
            println!(",,");
        }
    }
    Ok(())
}

fn profile_inference(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    options: &MultiScaleReadout,
) -> TokenResult<Vec<u128>> {
    let mut times = Vec::new();
    for repetition in 0..4 {
        for sequence in sequences {
            let mut session = model.memory_session(options.clone())?;
            for &token in &sequence[..sequence.len() - 1] {
                if repetition == 0 {
                    black_box(session.forward(token)?);
                } else {
                    let start = Instant::now();
                    black_box(session.forward(token)?);
                    times.push(start.elapsed().as_nanos());
                }
            }
        }
    }
    Ok(times)
}

fn percentile_index(count: usize, percentile: usize) -> usize {
    (count * percentile).div_ceil(100) - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn percentile_uses_nearest_rank() {
        assert_eq!(percentile_index(1, 95), 0);
        assert_eq!(percentile_index(100, 50), 49);
        assert_eq!(percentile_index(101, 95), 95);
    }

    #[test]
    fn splits_are_disjoint_and_delayed_targets_match_payloads() {
        let payloads = |delay| {
            let data = shuffled_copy_sequences(delay);
            let first_target = COPY_WIDTH + delay + 1;
            data.into_iter()
                .map(|sequence| {
                    assert_eq!(&sequence[..COPY_WIDTH], &sequence[first_target..]);
                    sequence[..COPY_WIDTH].to_vec()
                })
                .collect::<Vec<_>>()
        };
        let original = payloads(DELAYS[0]);
        assert_eq!(
            original.iter().collect::<BTreeSet<_>>().len(),
            original.len()
        );
        assert_eq!(original.len() - TRAIN_ROWS - VALIDATION_ROWS, 15);
        for delay in DELAYS {
            assert_eq!(payloads(delay), original);
        }
    }
}
