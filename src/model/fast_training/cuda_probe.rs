//! H95. CUDA cell transitions with the same host-side Fast detector and backward.
//! H96. Check the public training API across updates, restores and new inputs.
use super::*;
use crate::{ModelSize, SynapticWriteGate};
use std::time::Instant;

// First training story from examples/fast_language/corpus.rs, build(256,64,64).
const STORY: [usize; 23] = [
    0, 51, 79, 7, 83, 62, 3, 10, 127, 89, 23, 3, 40, 84, 22, 118, 14, 3, 11, 114, 91, 3, 1,
];

struct Pass {
    tape: FastTape,
    logits: Vec<f32>,
    loss: f32,
    gradients: Batch,
    micros: u128,
}

fn pass(model: &mut TokenModel, rule: ActivityTrace) -> TokenResult<Pass> {
    let input = &STORY[..STORY.len() - 1];
    let start = Instant::now();
    let rows = model.execution.edges().rows();
    let mut gradients = Batch::new(model.execution.edges().len(), model.host_parameters(), rows);
    let mut report = SequenceReport {
        tokens: 0,
        loss: 0.,
        spikes: 0,
    };
    let tape = FastTape::record(model, rule, input)?;
    let readout = model.sequence_parts().0;
    let mut seeds = Vec::with_capacity(input.len());
    let mut logits = Vec::with_capacity(input.len() * readout.vocab_size);
    for (tick, &target) in STORY[1..].iter().enumerate() {
        let output = &tape.outputs[(tick + 1) * K];
        let step = readout.project(output, K as u32, 0)?;
        let features = readout.accumulate_head(&mut gradients, &mut report, &step, target, K, rows);
        logits.extend(&step.logits);
        let raw = readout.gather_readout(std::iter::once(output.as_slice()));
        let gradient = readout.backward_readout_rows(&raw, features)?;
        seeds.push(readout.output_seed(&gradient, rows).rows);
    }
    tape.backward(model, rule, input, &seeds, &mut gradients);
    let micros = start.elapsed().as_micros();
    assert_eq!(report.tokens, input.len());
    Ok(Pass {
        tape,
        logits,
        loss: report.loss / report.tokens as f32,
        gradients,
        micros,
    })
}

fn maximum<'a>(a: impl Iterator<Item = &'a f32>, b: impl Iterator<Item = &'a f32>) -> f32 {
    a.zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

fn gradient(g: &Batch) -> impl Iterator<Item = f32> + '_ {
    g.graph
        .edge_weights()
        .iter()
        .chain(g.host.edge_weights())
        .copied()
        .chain([g.bias, g.memory])
}

fn gradient_error(cpu: &Pass, hybrid: &Pass) -> f64 {
    let (mut sq, mut norm) = (0., 0.);
    for (a, b) in gradient(&cpu.gradients).zip(gradient(&hybrid.gradients)) {
        sq += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(a).powi(2);
    }
    assert!(norm > 0.);
    (sq / norm).sqrt()
}

fn same_topology(a: &TokenModel, b: &TokenModel) {
    let (x, y) = (a.execution.edges(), b.execution.edges());
    assert_eq!(x.synapse_ids(), y.synapse_ids());
    assert_eq!(x.sources(), y.sources());
    assert_eq!(x.targets(), y.targets());
}

fn compare(cpu: &Pass, hybrid: &Pass) {
    let orig = cpu
        .tape
        .origin
        .iter()
        .flatten()
        .zip(hybrid.tape.origin.iter().flatten());
    let count = orig.clone().filter(|(a, _)| **a != NO_WRITE).count();
    let switched = orig
        .clone()
        .filter(|(a, b)| (**a == NO_WRITE) != (**b == NO_WRITE))
        .count();
    let different = orig.filter(|(a, b)| a != b).count();
    let activity = maximum(
        cpu.tape.outputs.iter().flatten(),
        hybrid.tape.outputs.iter().flatten(),
    );
    let trace = maximum(
        cpu.tape.checkpoints.iter().flatten(),
        hybrid.tape.checkpoints.iter().flatten(),
    );
    let logits = maximum(cpu.logits.iter(), hybrid.logits.iter());
    let loss = (cpu.loss - hybrid.loss).abs();
    let relative = gradient_error(cpu, hybrid);
    assert!(count > 0 && relative.is_finite() && loss.is_finite());
    println!(
        "\t{count}\t{switched}\t{different}\t{activity:.7e}\t{trace:.7e}\t{logits:.7e}\t{loss:.7e}\t{relative:.7e}"
    );
    // Different hard branches must never pass solely on small loss errors.
    assert_eq!((switched, different), (0, 0));
    assert!(activity <= 2e-5 && trace <= 2e-5 && logits <= 2e-5 && loss <= 2e-5);
    assert!(relative <= 2e-5);
}

fn fast_rule() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        threshold: 1e-5,
        release_fraction: 0.5,
        delayed: false,
    })
}

fn model(neurons: u64, seed: u64) -> TokenResult<TokenModel> {
    let size = ModelSize {
        neurons,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: 23,
        vocabulary_size: 135,
    };
    Ok(TokenModel::from_size_with_width_scaled_head(
        size,
        seed,
        1e-4,
        0.003 * 64. / (neurons / 4) as f32,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn fast_cuda_probe() -> TokenResult<()> {
    let rule = fast_rule()?;
    println!(
        "neurons\tseed\trep\tcpu_us\thybrid_us\treleases\tswitched\torigins\tactivity\ttrace_snapshots\tlogits\tloss\tgrad_relative_l2"
    );
    for neurons in [1000, 10000] {
        for seed in 13401..=13403 {
            let mut cpu = model(neurons, seed)?;
            cpu.validate_activity_training(rule)?;
            let mut hybrid = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            hybrid.use_cuda(0)?;
            // Warm both paths before timing. Counterbalance order by pair.
            pass(&mut cpu, rule)?;
            pass(&mut hybrid, rule)?;
            for rep in 1..=4 {
                let (reference, device) = if rep % 2 == 1 {
                    (pass(&mut cpu, rule)?, pass(&mut hybrid, rule)?)
                } else {
                    let device = pass(&mut hybrid, rule)?;
                    (pass(&mut cpu, rule)?, device)
                };
                print!(
                    "{neurons}\t{seed}\t{rep}\t{}\t{}",
                    reference.micros, device.micros
                );
                compare(&reference, &device);
            }
        }
    }
    Ok(())
}

// First four training rows and a separate validation row of the H94 corpus.
fn stories() -> (Vec<Vec<usize>>, Vec<usize>) {
    let second = [
        0, 4, 65, 127, 50, 74, 3, 34, 107, 89, 70, 3, 17, 8, 94, 102, 29, 3, 56, 99, 91, 3, 1,
    ];
    let mut rows = vec![
        STORY.to_vec(),
        STORY.to_vec(),
        second.to_vec(),
        second.to_vec(),
    ];
    rows[1][10] = 38;
    rows[1][19] = 77;
    rows[3][10] = 43;
    rows[3][19] = 112;
    (
        rows,
        vec![
            0, 46, 134, 48, 81, 63, 3, 16, 121, 89, 43, 3, 36, 82, 63, 97, 66, 3, 56, 112, 91, 3, 1,
        ],
    )
}

fn predictions(
    model: &mut TokenModel,
    rule: ActivityTrace,
    story: &[usize],
) -> TokenResult<Vec<f32>> {
    let mut logits = Vec::new();
    model.evaluate_activity_language_observed(rule, &[story.to_vec()], |_, _, s| {
        logits.extend(&s.logits)
    })?;
    assert_eq!(logits.len(), (story.len() - 1) * model.vocab_size());
    Ok(logits)
}

fn parameters(model: &TokenModel) -> Vec<f32> {
    let mut values = model.host_values();
    values.extend(model.execution.edges().amplitudes());
    let cells = model.execution.continuous_params().unwrap();
    values.extend([cells.bias, cells.memory]);
    values
}

fn moments(model: &TokenModel) -> Vec<f32> {
    let mut values = Vec::new();
    for opt in [&model.graph_optimizer, &model.host_optimizer] {
        values.extend(opt.first_moments());
        values.extend(opt.second_moments());
    }
    values
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn fast_cuda_updates() -> TokenResult<()> {
    let rule = fast_rule()?;
    let (rows, validation) = stories();
    println!("neurons\tseed\tbatch\torigins\tloss\tparameters\tmoments\tvalidation_logits");
    for neurons in [1000, 10000] {
        for seed in 13401..=13403 {
            let mut cpu = model(neurons, seed)?;
            let mut hybrid = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            hybrid.use_cuda(0)?;
            for (index, pair) in rows.chunks_exact(2).enumerate() {
                let mut different = 0;
                for row in pair {
                    let input = &row[..row.len() - 1];
                    let a = FastTape::record(&mut cpu, rule, input)?;
                    let b = FastTape::record(&mut hybrid, rule, input)?;
                    different += a
                        .origin
                        .iter()
                        .flatten()
                        .zip(b.origin.iter().flatten())
                        .filter(|(x, y)| x != y)
                        .count();
                }
                let saved = hybrid.training_checkpoint()?;
                let a = cpu.train_activity_language(rule, pair)?;
                let b = hybrid.train_activity_language(rule, pair)?;
                same_topology(&cpu, &hybrid);
                assert_eq!(a.tokens, 44);
                assert_eq!(b.tokens, 44);
                assert!(hybrid.execution.synaptic_trace().is_empty());
                for (x, y) in [
                    (&cpu.graph_optimizer, &hybrid.graph_optimizer),
                    (&cpu.host_optimizer, &hybrid.host_optimizer),
                ] {
                    assert_eq!(x.steps(), index as u64 + 1);
                    assert_eq!(x.steps(), y.steps());
                    assert_eq!(x.parameter_updates(), y.parameter_updates());
                }
                let loss = (a.loss - b.loss).abs();
                let weights = parameters(&hybrid);
                let state = moments(&hybrid);
                let dw = maximum(parameters(&cpu).iter(), weights.iter());
                let dm = maximum(moments(&cpu).iter(), state.iter());
                let device = predictions(&mut hybrid, rule, &validation)?;
                let logits = maximum(
                    predictions(&mut cpu, rule, &validation)?.iter(),
                    device.iter(),
                );
                println!(
                    "{neurons}\t{seed}\t{}\t{different}\t{loss:.8e}\t{dw:.8e}\t{dm:.8e}\t{logits:.8e}",
                    index + 1
                );
                assert_eq!(different, 0);
                assert!(loss <= 2e-5 && dw <= 2e-5 && dm <= 2e-5 && logits <= 2e-5);
                // A rebuild must retain the backend, just like explicitly restoring
                // the same post-update checkpoint with CUDA selected.
                hybrid.restore_training_checkpoint(&hybrid.training_checkpoint()?)?;
                tests::same_bits(&device, &predictions(&mut hybrid, rule, &validation)?);
                // Restore the pre-update checkpoint after observing a different
                // sequence. Require exact replay on the selected device.
                hybrid.restore_training_checkpoint(&saved)?;
                assert!(hybrid.cuda_backend().is_some());
                let replay = hybrid.train_activity_language(rule, pair)?;
                assert_eq!(b.loss.to_bits(), replay.loss.to_bits());
                tests::same_bits(&weights, &parameters(&hybrid));
                tests::same_bits(&state, &moments(&hybrid));
                tests::same_bits(&device, &predictions(&mut hybrid, rule, &validation)?);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn fast_cuda_controls() -> TokenResult<()> {
    let rule = fast_rule()?;
    let (rows, validation) = stories();
    println!(
        "neurons\tphase\tlogits\tparameters\tmoments\tmatched_logits\torigins\tgrad_relative_l2\tembedding\thead\tbias\twithin_tolerance"
    );
    for width in [128, 1000] {
        for phase in [false, true] {
            let mut cpu = model(width, 13401)?;
            if phase {
                cpu.use_phase_scheduler(PhaseScheduler::new(Default::default())?);
            }
            let mut hybrid = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            hybrid.use_cuda(0)?;
            for m in [&mut cpu, &mut hybrid] {
                m.train_activity_language(rule, &rows[..2])?;
                if phase {
                    let budget = PhaseBudgets {
                        updates: 1,
                        ..Default::default()
                    };
                    let t = m.observe_training_quality(-5., budget)?.unwrap();
                    assert_eq!(t.to, TrainingPhase::Consolidation);
                }
                m.restore_training_checkpoint(&m.training_checkpoint()?)?;
                m.train_activity_language(rule, &rows[2..])?;
            }
            assert!(hybrid.cuda_backend().is_some());
            assert_eq!(cpu.phase_scheduler(), hybrid.phase_scheduler());
            same_topology(&cpu, &hybrid);
            let device = predictions(&mut hybrid, rule, &validation)?;
            let delta = maximum(
                predictions(&mut cpu, rule, &validation)?.iter(),
                device.iter(),
            );
            let dw = maximum(parameters(&cpu).iter(), parameters(&hybrid).iter());
            let dm = maximum(moments(&cpu).iter(), moments(&hybrid).iter());
            // Transfer the device-trained weights back to the CPU. This
            // separates inference differences from accumulated parameter drift.
            let mut matched = TokenModel::from_checkpoint(&hybrid.training_checkpoint()?)?;
            let control = maximum(
                predictions(&mut matched, rule, &validation)?.iter(),
                device.iter(),
            );
            let a = pass(&mut cpu, rule)?;
            let b = pass(&mut hybrid, rule)?;
            let diff = a
                .tape
                .origin
                .iter()
                .flatten()
                .zip(b.tape.origin.iter().flatten())
                .filter(|(x, y)| x != y)
                .count();
            let grad = gradient_error(&a, &b);
            let embedding = maximum(cpu.embedding.iter(), hybrid.embedding.iter());
            let head = maximum(cpu.head.iter(), hybrid.head.iter());
            let bias = maximum(cpu.head_bias.iter(), hybrid.head_bias.iter());
            let pass = delta <= 2e-5
                && dw <= 2e-5
                && dm <= 2e-5
                && control <= 2e-5
                && grad <= 2e-5
                && diff == 0;
            println!(
                "{width}\t{phase}\t{delta:.8e}\t{dw:.8e}\t{dm:.8e}\t{control:.8e}\t{diff}\t{grad:.8e}\t{embedding:.8e}\t{head:.8e}\t{bias:.8e}\t{pass}"
            );
            // This diagnostic reports the training drift, including failures.
            // With identical weights the inference comparison must still pass.
            assert!(control <= 2e-5 && grad <= 2e-5 && diff == 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn fast_cuda_guards() -> TokenResult<()> {
    let rule = fast_rule()?;
    let (rows, _) = stories();
    let mut hybrid = model(128, 13401)?;
    hybrid.use_cuda_with_compact_synapse_aggregation(0)?;
    assert!(hybrid.train_activity_language(rule, &rows).is_err());
    hybrid.use_cuda(0)?;
    let growth = GradientGrowth {
        minimum_descent: 0.,
        max_neurons: 129,
        initial_weight: Weight::new(0.01)?,
    };
    assert!(
        hybrid
            .train_activity_language_with_structure(rule, &rows, Some(growth), None, None)
            .is_err()
    );
    assert_eq!(hybrid.host_optimizer.steps(), 0);
    assert_eq!(hybrid.execution.edges().rows(), 128);
    hybrid.use_cpu();
    let (_, plan) =
        hybrid.train_activity_language_with_structure(rule, &rows, Some(growth), None, None)?;
    assert_eq!(plan.neurons.len(), 1);
    Ok(())
}
