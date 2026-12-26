//! Resource benchmark for the four-tick Fast dynamics in context_generation.
use nerva_token::{
    ActivityTrace, EventStream, ModelSize, SynapticWriteGate, TokenModel, TokenResult,
};
use std::io::{self, Write};
use std::time::Instant;

const STEPS: usize = 4;
const SEED: u64 = 12201;
const FORWARD_TOKENS: usize = 79;
const TRAIN_TOKENS: usize = 16;

fn input() -> Vec<usize> {
    let fillers = [
        [19, 20, 21, 4],
        [19, 22, 23, 4],
        [19, 24, 25, 4],
        [19, 26, 27, 4],
        [19, 28, 29, 4],
        [19, 30, 31, 4],
        [19, 32, 33, 4],
        [19, 34, 35, 4],
    ];
    let order = [0, 3, 5, 1, 7, 2, 6, 4, 2, 1, 6, 5, 3, 0, 4, 7];
    let mut tokens = vec![0, 1, 2, 4, 5, 6, 9, 4];
    tokens.extend(order.into_iter().flat_map(|i| fillers[i]));
    tokens.extend([10, 11, 14, 4, 15, 16, 18]);
    assert_eq!(tokens.len(), FORWARD_TOKENS);
    tokens
}

fn present(stream: &mut EventStream<'_>, word: usize, writes: &mut u64) -> TokenResult<()> {
    for tick in 0..STEPS {
        stream.tick_observed((tick == 0).then_some(word), |_, _, _, _| *writes += 1)?;
    }
    Ok(())
}

fn trajectory(
    model: &mut TokenModel,
    rule: ActivityTrace,
    tokens: &[usize],
    wants_head: bool,
) -> TokenResult<Vec<f32>> {
    let mut stream = model.activity_stream(&[1.; STEPS], rule)?;
    let mut writes = 0;
    let mut max_activity: f32 = 0.;
    let start = Instant::now();
    for &word in tokens {
        present(&mut stream, word, &mut writes)?;
        for &value in stream.execution().outputs() {
            if !value.is_finite() {
                return Err("nonfinite neuron output".into());
            }
            max_activity = max_activity.max(value.abs());
        }
        if wants_head
            && stream
                .observe()?
                .logits
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err("nonfinite logits".into());
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let lane = stream.execution();
    let outputs = lane.outputs();
    let trace = lane.synaptic_trace();
    if trace
        .iter()
        .any(|value| !value.is_finite() || value.abs() > 0.9)
    {
        return Err("nonfinite or unbounded synaptic trace".into());
    }
    let rms =
        (outputs.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / outputs.len() as f64).sqrt();
    let occupied = trace.iter().filter(|&&s| s != 0.).count();
    let clipped = trace.iter().filter(|&&s| s.abs() >= 0.9).count();
    println!(
        "forward\t{}\t{}\t{elapsed:.9}\t{writes}\t{max_activity:.9}\t{rms:.9}\t{occupied}\t{clipped}\t{}",
        tokens.len(),
        stream.ticks(),
        stream.buffer_bytes()
    );
    io::stdout().flush()?;
    Ok(outputs.to_vec())
}

fn main() -> TokenResult<()> {
    let mut args = std::env::args().skip(1);
    let neurons: u64 = args.next().ok_or("expected NEURONS [--train]")?.parse()?;
    let train = match args.next().as_deref() {
        Some("--train") if args.next().is_none() => true,
        None => false,
        _ => return Err("expected NEURONS [--train]".into()),
    };
    let size = ModelSize {
        neurons,
        layers: 4,
        degree: 16,
        steps: STEPS as u64,
        context_length: 1040,
        vocabulary_size: 36,
    };
    let start = Instant::now();
    let mut model = TokenModel::from_size_with_learning_rates(size, SEED, 1e-4, 1e-3)?.into_model();
    let elapsed = start.elapsed().as_secs_f64();
    let lane = model.execution();
    println!(
        "build\t{}\t{}\t{}\t{}\t{elapsed:.9}\t{:.9}\t{:.9}",
        lane.edges().rows(),
        lane.edges().len(),
        model.input_ids().len(),
        model.readout_ids().len(),
        model.embedding_scale(),
        model.measurement().feature_rms,
    );
    io::stdout().flush()?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut tokens = input();
    if train {
        tokens.truncate(TRAIN_TOKENS);
        let last = trajectory(&mut model, rule, &tokens, false)?;
        // A backward smoke test with the gradient of half the mean squared
        // final activity. The loss is independent of the language task.
        let normalization = last.len() as f32;
        let seed = last
            .into_iter()
            .map(|value| value / normalization)
            .collect();
        let start = Instant::now();
        model.train_activity_batch(rule, &[tokens], &[vec![seed]])?;
        let elapsed = start.elapsed().as_secs_f64();
        println!("train\t{TRAIN_TOKENS}\t{elapsed:.9}");
        model.reset_state()?;
        model.clear_synaptic_trace();
        trajectory(&mut model, rule, &input()[..TRAIN_TOKENS], false)?;
    } else {
        trajectory(&mut model, rule, &tokens, true)?;
    }
    Ok(())
}
