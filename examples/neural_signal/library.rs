//! Direct training on different presentations of the same prose pool.
#[path = "library/data.rs"]
mod data;
#[path = "library/ngram.rs"]
mod ngram;
#[cfg(feature = "cuda")]
#[path = "library/replay.rs"]
mod replay;

use super::{
    ActivityTrace, BATCH, LEN, NeuralTokenConfig, NeuralTokenModel, PhaseBudgets, PhaseScheduler,
    TokenResult, TrainingPhase, TransitionConfig, Trial, Weight, density::Density, top, trace,
};
use data::{Arm, Books, Library};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn score(trial: &mut Trial, books: &Books, stage: &str) -> TokenResult<f64> {
    let rule = if stage == "no-write" {
        ActivityTrace {
            scale: 0.,
            ..trial.trace
        }
    } else {
        trial.trace
    };
    let mut total = 0.;
    let mut n = 0;
    for (id, rows) in books {
        let mut hits = 0usize;
        let r =
            trial
                .model
                .evaluate_activity_language_observed(rule, rows, |_, target, step| {
                    hits += usize::from(top(&step.logits) == target);
                })?;
        assert_eq!(r.tokens, rows.len() * (LEN - 1));
        assert!(r.loss.is_finite());
        n += r.tokens;
        total += f64::from(r.loss) * r.tokens as f64;
        println!(
            "{}\t{stage}\t{id}\t{:?}\t{}\t{}\t{}\t{:.9}\t{hits}\t{:.6}",
            trial.label,
            trial.model.phase_scheduler().unwrap().phase(),
            trial.updates,
            trial.targets,
            r.tokens,
            r.loss,
            trial.seconds
        );
    }
    std::io::stdout().flush()?;
    Ok(total / n as f64)
}

pub fn run(args: &[String]) -> TokenResult<()> {
    #[cfg(feature = "cuda")]
    if let [flag, index, dir, file] = args
        && flag == "--replay"
    {
        return replay::compare(index.parse()?, Path::new(dir), Path::new(file));
    }
    if let [flag, name, split, dir] = args
        && flag == "--frequencies"
    {
        let arm = Arm::parse(name)?;
        if !matches!(split.as_str(), "test" | "validation") {
            return Err("invalid control split".into());
        }
        let data = Library::load(Path::new(dir), split == "test")?;
        let books = if split == "test" {
            &data.test
        } else {
            &data.valid
        };
        return ngram::evaluate(&data, arm, name, split, books);
    }
    #[cfg(feature = "cuda")]
    let (device, args) = match args {
        [flag, index, block, lanes, tail @ ..]
            if matches!(flag.as_str(), "--cuda-layout" | "--cuda-reuse") =>
        {
            let device = nerva::compute::CudaCompute::new(index.parse()?)?
                .with_activity_block_threads(block.parse()?)?
                .with_activity_row_lanes(lanes.parse()?)?;
            let device = if flag == "--cuda-reuse" {
                device.with_activity_index_reuse()
            } else {
                device
            };
            (Some(device), tail)
        }
        [flag, index, tail @ ..] if flag == "--cuda-batch" => (
            Some(nerva::compute::CudaCompute::new(index.parse()?)?),
            tail,
        ),
        _ => (None, args),
    };
    let [seed, n, k, profile, name, split, dir, file] = args else {
        return Err("expected --library [--cuda-batch N | --cuda-layout N THREADS LANES | --cuda-reuse N THREADS LANES] SEED CELLS K SCALE STRATEGY validation|test DIR MODEL".into());
    };
    let seed: u64 = seed.parse()?;
    let density = Density::new(n.parse()?, k.parse()?)?;
    let factors = density.factors(profile)?;
    let strategy = Arm::parse(name)?;
    if !matches!(split.as_str(), "test" | "validation") || Path::new(file).try_exists()? {
        return Err("invalid library split or existing model".into());
    }
    let data = Library::load(Path::new(dir), split == "test")?;
    let (mut graph, inputs, outputs) = density.build(seed)?;
    for syn in graph.synapses_mut() {
        let factor = factors.multiplier(syn.pre(), syn.post());
        syn.set_weight(Weight::new(syn.weight().get() * density.gain() * factor)?)?;
    }
    let mut model = NeuralTokenModel::from_network(
        graph,
        inputs,
        outputs,
        NeuralTokenConfig {
            temperature: 0.02,
            learning_rate: 0.008,
            seed,
            ..Default::default()
        },
    )?;
    model.enable_trainable_cell_biases()?;
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    let mut trial = Trial {
        model,
        #[cfg(feature = "cuda")]
        device,
        trace: trace()?,
        stories: false,
        profile: None,
        response: false,
        structural: None,
        updates: 0,
        targets: 0,
        seconds: 0.,
        label: format!(
            "{seed}\t{n}\t{k}\t{profile}\t{name}\t{}",
            strategy.unique().len()
        ),
    };
    println!(
        "seed\tcells\tk\tscale\tstrategy\tunique\tstage\tbook\tphase\tupdates\ttrain_targets\tscored\tnll\thits\ttrain_seconds"
    );
    score(&mut trial, &data.valid, "validation")?;
    for batch in strategy.order().chunks_exact(BATCH) {
        let rows: Vec<_> = batch.iter().map(|&i| data.train[i].clone()).collect();
        let start = Instant::now();
        let r = trial.train_batch(&rows)?;
        trial.seconds += start.elapsed().as_secs_f64();
        assert!(r.loss.is_finite() && r.tokens == BATCH * (LEN - 1));
        trial.updates += 1;
        trial.targets += r.tokens;
        if matches!(trial.updates, 1024 | 2048 | 4096) {
            let loss = score(&mut trial, &data.valid, "validation")?;
            if trial.updates < 4096 {
                assert!(
                    trial
                        .model
                        .observe_training_quality(-loss as f32, PhaseBudgets::default())?
                        .is_some()
                );
            }
        }
    }
    assert_eq!((trial.updates, trial.targets), (4096, 360448));
    assert_eq!(
        trial.model.phase_scheduler().unwrap().phase(),
        TrainingPhase::FineTuning
    );
    #[cfg(feature = "cuda")]
    if let Some(device) = &trial.device
        && let Some(stats) = device.activity_index_stats()?
    {
        let edges = trial.model.execution().edges();
        assert_eq!((stats.uploads, stats.reuses), (1, trial.updates as u64 - 1));
        assert_eq!(
            stats.resident_bytes,
            4 * (5 * edges.len() + 2 * (edges.rows() + 1))
        );
        eprintln!("training index {stats:?}");
        device.clear_activity_index()?;
    }
    trial.model.inference_checkpoint()?.write_with_tokenizer(
        &data.tokenizer,
        BufWriter::new(std::fs::File::create_new(file)?),
    )?;
    if !data.test.is_empty() {
        score(&mut trial, &data.test, "test")?;
        score(&mut trial, &data.test, "no-write")?;
    }
    Ok(())
}
