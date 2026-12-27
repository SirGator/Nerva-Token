//! H101. Direct ports at one million cells and 32,768 token IDs together.
use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SynapticWriteGate, TokenResult,
};
use std::io::{self, Write};
use std::time::Instant;

fn rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let rss = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(rss.parse()?)
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [neurons, vocab, degree, mode] = args.as_slice() else {
        return Err("expected NEURONS VOCAB DEGREE phased|fixed|cuda|cuda-compact".into());
    };
    let (neurons, vocab, degree): (usize, usize, usize) =
        (neurons.parse()?, vocab.parse()?, degree.parse()?);
    if vocab < 2 {
        return Err("the scale probe requires at least two tokens".into());
    }
    let start = Instant::now();
    let mut model =
        NeuralTokenModel::from_size(neurons, vocab, degree, NeuralTokenConfig::default())?;
    match mode.as_str() {
        "phased" | "fixed" => {}
        #[cfg(feature = "cuda")]
        "cuda" => model.use_cuda(0)?,
        #[cfg(feature = "cuda")]
        "cuda-compact" => model.use_cuda_with_compact_synapse_aggregation(0)?,
        _ => return Err("unknown mode or CUDA support not compiled".into()),
    }
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let emit = |model: &NeuralTokenModel,
                    phase: &str,
                    scored: usize,
                    nll: String,
                    born: usize,
                    formed: usize,
                    pruned: usize,
                    elapsed: f64|
     -> TokenResult<()> {
        let network = model.execution().network();
        println!(
            "{neurons}\t{vocab}\t{degree}\t{mode}\t{phase}\t{}\t{}\t{}\t{scored}\t{nll}\t{born}\t{formed}\t{pruned}\t{elapsed:.9}\t{}",
            network.neuron_count(),
            network.synapse_count(),
            model.port_bytes(),
            rss()?
        );
        io::stdout().flush()?;
        Ok(())
    };
    println!(
        "neurons\tvocab\tdegree\tmode\tphase\tlive_neurons\tedges\tport_bytes\tscored\tnll\tborn\tformed\tpruned\tseconds\tpeak_rss_kib"
    );
    emit(
        &model,
        "build",
        0,
        "NA".to_owned(),
        0,
        0,
        0,
        start.elapsed().as_secs_f64(),
    )?;
    let sequence = [vec![0, vocab / 2, vocab - 1]];
    let start = Instant::now();
    let mut logits = 0;
    let evaluation = model.evaluate_activity_language_observed(rule, &sequence, |_, _, step| {
        assert_eq!(step.logits.len(), vocab);
        assert!(step.logits.iter().all(|v| v.is_finite()));
        logits += step.logits.len();
    })?;
    if logits != 2 * vocab {
        return Err("scale run did not score the full vocabulary".into());
    }
    emit(
        &model,
        "inference",
        evaluation.tokens,
        format!("{:.9}", evaluation.loss),
        0,
        0,
        0,
        start.elapsed().as_secs_f64(),
    )?;
    if mode == "cuda-compact" {
        return Ok(());
    }
    if mode != "phased" {
        let start = Instant::now();
        let report = model.train_activity_language(rule, &sequence)?;
        return emit(
            &model,
            "fixed",
            report.tokens,
            format!("{:.9}", report.loss),
            0,
            0,
            0,
            start.elapsed().as_secs_f64(),
        );
    }
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..TransitionConfig::default()
    })?);
    let input = model.input_ids().to_vec();
    let output = model.output_ids().to_vec();
    let growth = GradientGrowth {
        minimum_descent: 0.,
        max_neurons: neurons + 1,
        initial_weight: Weight::new(0.02)?,
    };
    let pruning = GradientPruning {
        max_weight: Weight::new(0.25)?,
        max_importance: 1e-4,
        max_removals: 1,
    };
    let local = LocalOja {
        learning_rate: 0.0005,
    };
    for (phase, label) in [
        (TrainingPhase::Development, "development"),
        (TrainingPhase::Consolidation, "consolidation"),
        (TrainingPhase::FineTuning, "fine-tuning"),
    ] {
        assert_eq!(model.phase_scheduler().unwrap().phase(), phase);
        let start = Instant::now();
        let (report, plan) = model.train_activity_language_with_structure(
            rule,
            &sequence,
            Some(growth),
            Some(pruning),
            Some(local),
        )?;
        assert_eq!(model.input_ids(), input);
        assert_eq!(model.output_ids(), output);
        if phase != TrainingPhase::Development {
            assert!(plan.neurons.is_empty());
        }
        if phase == TrainingPhase::FineTuning {
            assert!(plan.is_empty());
        }
        emit(
            &model,
            label,
            report.tokens,
            format!("{:.9}", report.loss),
            plan.neurons.len(),
            plan.synapses.len(),
            plan.removed_synapses.len(),
            start.elapsed().as_secs_f64(),
        )?;
        model.observe_training_quality(-report.loss, PhaseBudgets::default())?;
    }
    let mut session = model.session(rule)?;
    session.push_token(0)?;
    let next = session.greedy_next()?;
    assert!(next < vocab);
    assert_eq!(session.ticks(), 8);
    Ok(())
}
