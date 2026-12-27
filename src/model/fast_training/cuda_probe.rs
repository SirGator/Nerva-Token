//! H95. CUDA cell transitions with the same host-side Fast detector and backward.
//! The public training API still requires CPU. Probe the actual private tape
//! before applying an optimizer step, so both sides see identical weights.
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
    let (mut sq, mut norm) = (0., 0.);
    for (a, b) in gradient(&cpu.gradients).zip(gradient(&hybrid.gradients)) {
        sq += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(a).powi(2);
    }
    let relative = (sq / norm).sqrt();
    assert!(count > 0 && norm > 0. && relative.is_finite() && loss.is_finite());
    println!(
        "\t{count}\t{switched}\t{different}\t{activity:.7e}\t{trace:.7e}\t{logits:.7e}\t{loss:.7e}\t{relative:.7e}"
    );
    // Different hard branches must never pass solely on small loss errors.
    assert_eq!((switched, different), (0, 0));
    assert!(activity <= 2e-5 && trace <= 2e-5 && logits <= 2e-5 && loss <= 2e-5);
    assert!(relative <= 2e-5);
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn fast_cuda_probe() -> TokenResult<()> {
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        threshold: 1e-5,
        release_fraction: 0.5,
        delayed: false,
    };
    println!(
        "neurons\tseed\trep\tcpu_us\thybrid_us\treleases\tswitched\torigins\tactivity\ttrace_snapshots\tlogits\tloss\tgrad_relative_l2"
    );
    for neurons in [1000, 10000] {
        for seed in 13401..=13403 {
            let size = ModelSize {
                neurons,
                layers: 4,
                degree: 16,
                steps: 4,
                context_length: 23,
                vocabulary_size: 135,
            };
            let mut cpu = TokenModel::from_size_with_width_scaled_head(
                size,
                seed,
                1e-4,
                0.003 * 64. / (neurons / 4) as f32,
                NonZeroUsize::new(64).unwrap(),
            )?
            .into_model();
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
