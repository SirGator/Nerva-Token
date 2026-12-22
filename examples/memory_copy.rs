#[path = "compare/copy_data.rs"]
mod copy_data;

#[path = "memory_copy/context_ablation.rs"]
mod context_ablation;
#[path = "memory_copy/grouped_retention.rs"]
mod grouped_retention;
#[path = "memory_copy/selective_writes.rs"]
mod selective_writes;
#[path = "memory_copy/masked_writes.rs"]
mod masked_writes;
#[path = "memory_copy/ordered_recall.rs"]
mod ordered_recall;
#[path = "memory_copy/variable_recall.rs"]
mod variable_recall;
#[path = "memory_copy/keyed_overwrite.rs"]
mod keyed_overwrite;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::{
    experiment::architecture_search::{ArchitectureSpace, Objectives, pareto_frontier},
    framework::mechanism::PlanSpec,
    training::Sgd,
};
use nerva_token::{
    AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, ModelSize,
    MultiScaleReadout, SequenceReport, TokenMemorySession, TokenModel, TokenResult,
};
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
    let mode = std::env::args().nth(1);
    match mode.as_deref() {
        Some("--grouped-retention") => return grouped_retention::run(),
        Some("--selective-writes") => return selective_writes::run(),
        Some("--masked-writes") => return masked_writes::run(),
        Some("--ordered-recall") => return ordered_recall::run(),
        Some("--variable-recall") => return variable_recall::run(),
        Some("--keyed-overwrite") => return keyed_overwrite::run(keyed_overwrite::Study::Standard),
        Some("--keyed-overwrite-query-orders") => return keyed_overwrite::run(keyed_overwrite::Study::QueryOrders),
        Some("--keyed-overwrite-session-update") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0],
                varied_filler: false,
                query_marker: false,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-delayed-session-update") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[256],
                varied_filler: false,
                query_marker: false,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-retention-curve") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: false,
                query_marker: false,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-varied-retention") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: false,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-marked-retention") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-reset-backbone") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: true,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-memory-only") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: false,
                memory_only: true,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-trained-rewrites") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::Rewrite,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-mixed-training") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::Mixed,
                exact_write: false,
            });
        }
        Some("--keyed-overwrite-exact-write") => {
            return keyed_overwrite::run(keyed_overwrite::Study::SessionUpdate {
                rewrite_gaps: &[0, 64, 256, 1024],
                varied_filler: true,
                query_marker: true,
                reset_backbone: false,
                memory_only: false,
                training: keyed_overwrite::Training::FirstRead,
                exact_write: true,
            });
        }
        Some("--declarative-context-ablation") => {
            return context_ablation::run(context_ablation::Study::Frozen);
        }
        Some("--declarative-context-joint") => {
            return context_ablation::run(context_ablation::Study::Joint);
        }
        Some("--declarative-context-cascade") => {
            return context_ablation::run(context_ablation::Study::Cascade);
        }
        Some("--declarative-context-parallel") => {
            return context_ablation::run(context_ablation::Study::Parallel);
        }
        Some("--declarative-context-routed") => {
            return context_ablation::run(context_ablation::Study::Routed);
        }
        Some("--declarative-context-gates") => {
            return context_ablation::run(context_ablation::Study::Gates);
        }
        Some("--declarative-context-fitted-gate") => {
            return context_ablation::run(context_ablation::Study::FittedGate);
        }
        Some("--search") => return search(None),
        Some("--associative") => return compare_associative(false, ProjectionStudy::Full),
        Some("--projected-associative") => {
            return compare_associative(false, ProjectionStudy::Mean);
        }
        Some("--affine-associative") => {
            return compare_associative(false, ProjectionStudy::MatchedAffine);
        }
        Some("--associative-profile-cuda") => {
            #[cfg(feature = "cuda")]
            return compare_associative(true, ProjectionStudy::Full);
            #[cfg(not(feature = "cuda"))]
            return Err("--associative-profile-cuda requires the cuda feature".into());
        }
        Some("--associative-scaling-cuda") => {
            #[cfg(feature = "cuda")]
            return profile_associative_scaling();
            #[cfg(not(feature = "cuda"))]
            return Err("--associative-scaling-cuda requires the cuda feature".into());
        }
        Some("--projected-associative-cuda") => {
            #[cfg(feature = "cuda")]
            return profile_projected_associative();
            #[cfg(not(feature = "cuda"))]
            return Err("--projected-associative-cuda requires the cuda feature".into());
        }
        Some("--profile") => return search(Some(Profile::Cpu)),
        Some("--profile-cuda") => {
            #[cfg(feature = "cuda")]
            return search(Some(Profile::PairedCuda));
            #[cfg(not(feature = "cuda"))]
            return Err("--profile-cuda requires the cuda feature".into());
        }
        _ => {}
    }
    let profile_declarative = mode.as_deref() == Some("--declarative-profile");
    let epochs = if profile_declarative { std::env::args().nth(2) } else { mode }
        .map_or(Ok(EPOCHS), |value| value.parse::<usize>())?;
    let header = "delay,seed,variant,updates,parameters,context_state_floats,split,targets,loss,accuracy,fast_retention,slow_retention";
    if profile_declarative {
        println!("{header},native_median_ms,declarative_median_ms,declarative_batch_median_ms");
    } else {
        println!("{header}");
    }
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
                    let ((loss, accuracy, targets), timing) = if profile_declarative {
                        let (metrics, [native, declarative, batch]) =
                            profile_declarative_paths(&mut model, sequences, &options, first)?;
                        (metrics, format!(",{native:.3},{declarative:.3},{batch:.3}"))
                    } else {
                        (score(&mut model, sequences, &options, first)?, String::new())
                    };
                    println!(
                        "{delay},{seed},{variant},{epochs},{count},{state},{split},{targets},{loss:.6},{accuracy:.6},{:.6},{:.6}{timing}",
                        options.retentions[0], options.retentions[1],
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
    score_with(sequences, |sequence| {
        model.evaluate_memory_suffix(sequence, options.clone(), first)
    })
}

type Score = (f64, f64, usize);

fn profile_declarative_paths(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    options: &MultiScaleReadout,
    first: usize,
) -> TokenResult<(Score, [f64; 3])> {
    let candidate = (options.mix != 0.0).then_some(options);
    let native = |model: &mut TokenModel| score(model, sequences, options, first);
    let declarative = |model: &mut TokenModel| {
        score_with(sequences, |sequence| {
            model.evaluate_declarative_suffix(sequence, first, candidate.cloned())
        })
    };
    let batch = |model: &mut TokenModel| {
        let reports = model.evaluate_declarative_batch(sequences, first, candidate.cloned())?;
        score_reports(reports.into_iter().map(Ok))
    };
    let paths = [
        &native as &dyn Fn(&mut TokenModel) -> TokenResult<Score>,
        &declarative,
        &batch,
    ];
    let expected = native(model)?;
    for warmup in &paths[1..] {
        if warmup(model)? != expected {
            return Err("native and declarative evaluation disagree".into());
        }
    }
    let mut timings = [[0.0; 3]; 5];
    for (trial, elapsed) in timings.iter_mut().enumerate() {
        for offset in 0..paths.len() {
            let path = (trial + offset) % paths.len();
            let start = Instant::now();
            let metrics = paths[path](model)?;
            elapsed[path] = start.elapsed().as_secs_f64() * 1_000.0;
            if metrics != expected {
                return Err("evaluation drifted from its reference scores".into());
            }
        }
    }
    let medians = std::array::from_fn(|path| {
        let mut durations = timings.map(|trial| trial[path]);
        durations.sort_by(f64::total_cmp);
        durations[2]
    });
    Ok((expected, medians))
}

fn score_with(
    sequences: &[Vec<usize>],
    mut evaluate: impl FnMut(&[usize]) -> TokenResult<(SequenceReport, usize)>,
) -> TokenResult<(f64, f64, usize)> {
    score_reports(sequences.iter().map(|sequence| evaluate(sequence)))
}

fn score_reports(
    reports: impl IntoIterator<Item = TokenResult<(SequenceReport, usize)>>,
) -> TokenResult<Score> {
    let mut loss = 0.0;
    let mut correct = 0;
    let mut targets = 0;
    for report in reports {
        let (report, hits) = report?;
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

#[derive(Clone)]
enum CopyReadout {
    Diagonal(MultiScaleReadout),
    Associative(AssociativeReadout, AssociativeKeyProjection),
}

impl CopyReadout {
    fn train(
        &mut self,
        model: &mut TokenModel,
        sequences: &[Vec<usize>],
        budget: NonZeroUsize,
        first: usize,
    ) -> TokenResult<()> {
        let optimizer = Sgd::new(0.1)?;
        match self {
            Self::Diagonal(options) => {
                model.train_batch_with_memory_on_suffix(
                    sequences, options, optimizer, budget, first,
                )?;
            }
            Self::Associative(options, block) => {
                model.train_batch_with_projected_associative_memory_on_suffix(
                    sequences, options, *block, optimizer, budget, first,
                )?;
            }
        }
        Ok(())
    }

    fn evaluate(
        &self,
        model: &mut TokenModel,
        sequence: &[usize],
        first: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        match self {
            Self::Diagonal(options) => {
                model.evaluate_memory_suffix(sequence, options.clone(), first)
            }
            Self::Associative(options, block) => model
                .evaluate_projected_associative_memory_suffix(sequence, *options, *block, first),
        }
    }

    #[cfg(feature = "cuda")]
    fn session<'a>(&self, model: &'a mut TokenModel) -> TokenResult<TokenMemorySession<'a>> {
        match self {
            Self::Diagonal(options) => model.memory_session(options.clone()),
            Self::Associative(options, block) => {
                model.projected_associative_memory_session(*options, *block)
            }
        }
    }

    fn resources(&self, width: usize) -> (usize, usize, Option<f32>) {
        match self {
            Self::Diagonal(options) if options.mix == 0.0 => (0, 0, None),
            Self::Diagonal(options) => (
                options.retentions.len(),
                width * options.retentions.len(),
                Some(options.retentions[0]),
            ),
            Self::Associative(options, block) => (
                1,
                width * block.encoded_width(width),
                Some(options.retention),
            ),
        }
    }
}

fn associative_configs() -> [(&'static str, CopyReadout); 4] {
    let diagonal = |mix| {
        CopyReadout::Diagonal(MultiScaleReadout {
            mix,
            retentions: vec![0.9],
        })
    };
    [
        ("baseline", diagonal(0.0)),
        ("diagonal", diagonal(0.35)),
        (
            "additive",
            associative_config(AssociativeWriteRule::Additive, 1),
        ),
        ("delta", associative_config(AssociativeWriteRule::Delta, 1)),
    ]
}

fn associative_config(write_rule: AssociativeWriteRule, block: usize) -> CopyReadout {
    projected_config(
        write_rule,
        AssociativeKeyProjection::BlockMean(NonZeroUsize::new(block).unwrap()),
    )
}

fn projected_config(
    write_rule: AssociativeWriteRule,
    projection: AssociativeKeyProjection,
) -> CopyReadout {
    CopyReadout::Associative(
        AssociativeReadout {
            mix: 0.35,
            retention: 0.9,
            write_rule,
        },
        projection,
    )
}

#[derive(Clone, Copy)]
enum ProjectionStudy {
    Full,
    Mean,
    MatchedAffine,
}

fn compare_associative(profile: bool, study: ProjectionStudy) -> TokenResult<()> {
    use AssociativeWriteRule::{Additive, Delta};

    let mut configs = associative_configs().to_vec();
    if matches!(
        study,
        ProjectionStudy::Mean | ProjectionStudy::MatchedAffine
    ) {
        configs.extend([
            ("additive-block-2", associative_config(Additive, 2)),
            ("additive-block-4", associative_config(Additive, 4)),
            ("delta-block-2", associative_config(Delta, 2)),
            ("delta-block-4", associative_config(Delta, 4)),
        ]);
    }
    match study {
        ProjectionStudy::Full => {}
        ProjectionStudy::Mean => configs.extend([
            ("additive-block-8", associative_config(Additive, 8)),
            ("delta-block-8", associative_config(Delta, 8)),
        ]),
        ProjectionStudy::MatchedAffine => {
            let affine = |rule, block| {
                projected_config(
                    rule,
                    AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(block).unwrap()),
                )
            };
            configs.extend([
                ("additive-affine-4", affine(Additive, 4)),
                ("additive-affine-8", affine(Additive, 8)),
                ("delta-affine-4", affine(Delta, 4)),
                ("delta-affine-8", affine(Delta, 8)),
            ]);
        }
    }
    if matches!(study, ProjectionStudy::Mean) {
        configs[4..].sort_unstable_by_key(|(name, _)| *name);
    }
    if profile {
        println!(
            "delay,seed,variant,backend,train_cpu_ms,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns,max_logit_delta"
        );
    } else {
        println!(
            "delay,seed,variant,updates,parameters,context_state_floats,pareto,split,targets,loss,accuracy,retention"
        );
    }
    for delay in [16, 64] {
        let data = shuffled_copy_sequences(delay);
        let (train, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let first = COPY_WIDTH + delay;
        let budget = NonZeroUsize::new(train[0].len() - 1).unwrap();
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: train[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        let checkpoints = SEEDS
            .into_iter()
            .map(|seed| {
                TokenModel::from_size_with_seed(size, seed)?
                    .into_model()
                    .training_checkpoint()
            })
            .collect::<TokenResult<Vec<_>>>()?;
        let mut results = Vec::new();
        let mut objectives = Vec::new();
        for (variant, config) in &configs {
            let mut replicas = Vec::new();
            for (seed, checkpoint) in SEEDS.into_iter().zip(&checkpoints) {
                let mut model = TokenModel::from_checkpoint(checkpoint)?;
                let mut readout = config.clone();
                let training_start = profile.then(Instant::now);
                for _ in 0..EPOCHS {
                    readout.train(&mut model, train, budget, first)?;
                }
                if let Some(start) = training_start {
                    #[cfg(feature = "cuda")]
                    {
                        let train_ms = start.elapsed().as_secs_f64() * 1_000.0;
                        let (cpu, cuda, delta) = profile_cuda_pair(
                            &mut model,
                            validation,
                            &|model| readout.session(model),
                            seed,
                            validation.len(),
                        )?;
                        for (backend, summary) in [("cpu", cpu), ("cuda", cuda)] {
                            println!(
                                "{delay},{seed},{variant},{backend},{train_ms:.3},{},{delta:.9}",
                                summary.csv()
                            );
                        }
                        continue;
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (start, seed);
                        return Err("paired profiling requires the cuda feature".into());
                    }
                }
                let scored = score_with(validation, |sequence| {
                    readout.evaluate(&mut model, sequence, first)
                })?;
                replicas.push((model, readout, scored));
            }
            if profile {
                continue;
            }
            let model = &replicas[0].0;
            let (retentions, state, _) = config.resources(model.config().readout_width);
            let parameters = parameter_count(model, retentions);
            objectives.push(Objectives {
                validation_loss: replicas
                    .iter()
                    .map(|(_, _, (loss, _, _))| loss)
                    .sum::<f64>()
                    / SEEDS.len() as f64,
                resources: [parameters as u128, state as u128],
            });
            results.push((variant, replicas));
        }
        let frontier = pareto_frontier(&objectives)?;
        for (index, ((variant, replicas), objective)) in
            results.into_iter().zip(objectives).enumerate()
        {
            let [parameters, state] = objective.resources;
            let pareto = frontier.contains(&index);
            for (seed, (mut model, readout, validated)) in SEEDS.into_iter().zip(replicas) {
                let tested = score_with(test, |sequence| {
                    readout.evaluate(&mut model, sequence, first)
                })?;
                let (_, _, retention) = readout.resources(model.config().readout_width);
                let retention = retention.map_or_else(String::new, |value| format!("{value:.6}"));
                for (split, (loss, accuracy, targets)) in
                    [("validation", validated), ("test", tested)]
                {
                    println!(
                        "{delay},{seed},{variant},{EPOCHS},{parameters},{state},{pareto},{split},{targets},{loss:.6},{accuracy:.6},{retention}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn profile_associative_scaling() -> TokenResult<()> {
    const DELAY: usize = 64;
    let data = shuffled_copy_sequences(DELAY);
    let validation = &data[TRAIN_ROWS..TRAIN_ROWS + VALIDATION_ROWS];
    let configs = associative_configs();
    println!(
        "neurons,edges,readout_width,context_state_floats,seed,variant,backend,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns,max_logit_delta"
    );
    for neurons in [32, 128, 512, 1024] {
        let size = ModelSize {
            neurons,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: validation[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let backbone = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let checkpoint = backbone.training_checkpoint()?;
            let edges = backbone.execution().edges().len();
            let width = backbone.config().readout_width;
            for (variant, readout) in &configs {
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let (_, context, _) = readout.resources(width);
                let (cpu, cuda, delta) = profile_cuda_pair(
                    &mut model,
                    validation,
                    &|model| readout.session(model),
                    seed,
                    validation.len(),
                )?;
                for (backend, summary) in [("cpu", cpu), ("cuda", cuda)] {
                    println!(
                        "{neurons},{edges},{width},{context},{seed},{variant},{backend},{},{delta:.9}",
                        summary.csv()
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn profile_projected_associative() -> TokenResult<()> {
    let data = shuffled_copy_sequences(64);
    let validation = &data[TRAIN_ROWS..TRAIN_ROWS + VALIDATION_ROWS];
    let options = AssociativeReadout {
        mix: 0.35,
        retention: 0.9,
        write_rule: AssociativeWriteRule::Delta,
    };
    println!(
        "neurons,edges,value_width,key_width,key_block,context_state_floats,seed,backend,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns,max_logit_delta"
    );
    for neurons in [512, 1024] {
        let size = ModelSize {
            neurons,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: validation[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let backbone = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let checkpoint = backbone.training_checkpoint()?;
            let edges = backbone.execution().edges().len();
            let width = backbone.config().readout_width;
            for block in [1, 4, 16] {
                let key_block = NonZeroUsize::new(block).unwrap();
                let key_width = width.div_ceil(block);
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let (cpu, cuda, delta) = profile_cuda_pair(
                    &mut model,
                    validation,
                    &|model| model.projected_associative_memory_session(options, key_block),
                    seed,
                    validation.len(),
                )?;
                for (backend, summary) in [("cpu", cpu), ("cuda", cuda)] {
                    println!(
                        "{neurons},{edges},{width},{key_width},{block},{},{seed},{backend},{},{delta:.9}",
                        width * key_width,
                        summary.csv()
                    );
                }
            }
        }
    }
    Ok(())
}

struct TrainedCandidate {
    name: &'static str,
    replicas: Vec<(TokenModel, MultiScaleReadout)>,
    objectives: Objectives<2>,
    validation_accuracy: f64,
}

#[derive(Clone, Copy)]
enum Profile {
    Cpu,
    #[cfg(feature = "cuda")]
    PairedCuda,
}

fn search(profile: Option<Profile>) -> TokenResult<()> {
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
    match profile {
        Some(Profile::Cpu) => println!(
            "variant,seed,train_ms,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns"
        ),
        #[cfg(feature = "cuda")]
        Some(Profile::PairedCuda) => println!(
            "variant,seed,backend,inference_tokens,inference_tokens_per_second,p50_token_ns,p95_token_ns,max_logit_delta"
        ),
        None => {}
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
            let training_start = profile.map(|_| Instant::now());
            for _ in 0..EPOCHS {
                model.train_batch_with_memory_on_suffix(
                    train,
                    &mut options,
                    Sgd::new(0.1)?,
                    tape_budget,
                    first,
                )?;
            }
            if let Some(profile) = profile {
                match profile {
                    Profile::Cpu => {
                        let train_ms = training_start.unwrap().elapsed().as_secs_f64() * 1_000.0;
                        let summary = profile_inference(
                            &mut model,
                            validation,
                            &|model: &mut TokenModel| model.memory_session(options.clone()),
                        )?;
                        print!("{name},{seed},{train_ms:.3},");
                        println!("{}", summary.csv());
                    }
                    #[cfg(feature = "cuda")]
                    Profile::PairedCuda => {
                        let (cpu, cuda, delta) = profile_cuda_pair(
                            &mut model,
                            validation,
                            &|model: &mut TokenModel| model.memory_session(options.clone()),
                            seed,
                            1,
                        )?;
                        for (backend, summary) in [("cpu", cpu), ("cuda", cuda)] {
                            println!("{name},{seed},{backend},{},{delta:.9}", summary.csv());
                        }
                    }
                }
                continue;
            }
            let (seed_loss, seed_accuracy, _) = score(&mut model, validation, &options, first)?;
            loss += seed_loss;
            accuracy += seed_accuracy;
            replicas.push((model, options));
        }
        if profile.is_some() {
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

    if profile.is_some() {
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
    start_session: &impl for<'a> Fn(&'a mut TokenModel) -> TokenResult<TokenMemorySession<'a>>,
) -> TokenResult<ProfileSummary> {
    let mut times = Vec::new();
    for repetition in 0..4 {
        for sequence in sequences {
            let mut session = start_session(model)?;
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
    let total_ns: u128 = times.iter().sum();
    let count = times.len();
    times.sort_unstable();
    Ok(ProfileSummary {
        count,
        throughput: count as f64 * 1e9 / total_ns as f64,
        p50: times[percentile_index(count, 50)],
        p95: times[percentile_index(count, 95)],
    })
}

struct ProfileSummary {
    count: usize,
    throughput: f64,
    p50: u128,
    p95: u128,
}

impl ProfileSummary {
    fn csv(&self) -> String {
        format!(
            "{},{:.0},{},{}",
            self.count, self.throughput, self.p50, self.p95
        )
    }
}

#[cfg(feature = "cuda")]
fn profile_cuda_pair(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    start_session: &impl for<'a> Fn(&'a mut TokenModel) -> TokenResult<TokenMemorySession<'a>>,
    seed: u64,
    parity_sequences: usize,
) -> TokenResult<(ProfileSummary, ProfileSummary, f32)> {
    let measure = |model: &mut TokenModel, cuda| -> TokenResult<_> {
        if cuda {
            model.use_cuda_with_compact_synapse_aggregation(0)?;
        } else {
            model.use_cpu();
        }
        let summary = profile_inference(model, sequences, start_session)?;
        let mut logits = Vec::new();
        for sequence in sequences.iter().take(parity_sequences) {
            let mut session = start_session(model)?;
            for &token in &sequence[..sequence.len() - 1] {
                logits.extend(session.forward(token)?.logits);
            }
        }
        Ok((summary, logits))
    };
    let ((cpu, cpu_logits), (cuda, cuda_logits)) = if seed % 4 == 1 {
        let cpu = measure(model, false)?;
        let cuda = measure(model, true)?;
        (cpu, cuda)
    } else {
        let cuda = measure(model, true)?;
        let cpu = measure(model, false)?;
        (cpu, cuda)
    };
    if cpu_logits.len() != cuda_logits.len()
        || cpu_logits
            .iter()
            .chain(&cuda_logits)
            .any(|x| !x.is_finite())
    {
        return Err("invalid logits in CPU/CUDA comparison".into());
    }
    let delta = cpu_logits
        .iter()
        .zip(cuda_logits)
        .map(|(&left, right)| (left - right).abs())
        .fold(0.0, f32::max);
    Ok((cpu, cuda, delta))
}

fn percentile_index(count: usize, percentile: usize) -> usize {
    (count * percentile).div_ceil(100) - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn compared_memory_families_count_retention_and_state_separately() {
        let baseline = CopyReadout::Diagonal(MultiScaleReadout {
            retentions: vec![0.9],
            mix: 0.0,
        });
        let diagonal = CopyReadout::Diagonal(MultiScaleReadout {
            retentions: vec![0.9],
            mix: 0.35,
        });
        assert_eq!(baseline.resources(8), (0, 0, None));
        assert_eq!(diagonal.resources(8), (1, 8, Some(0.9)));
        for rule in [AssociativeWriteRule::Additive, AssociativeWriteRule::Delta] {
            assert_eq!(associative_config(rule, 1).resources(8), (1, 64, Some(0.9)));
            assert_eq!(associative_config(rule, 4).resources(8), (1, 16, Some(0.9)));
            assert_eq!(associative_config(rule, 4).resources(7), (1, 14, Some(0.9)));
        }
    }

    #[test]
    fn affine_and_mean_controls_have_identical_state_budgets() {
        for (mean, affine) in [(2, 4), (4, 8)] {
            let rule = AssociativeWriteRule::Delta;
            let affine = projected_config(
                rule,
                AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(affine).unwrap()),
            );
            assert_eq!(
                associative_config(rule, mean).resources(8),
                affine.resources(8)
            );
        }
    }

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
