//! Replay an identical sparse graph with a different CUDA row decomposition.
//! Only the untimed pass downloads the state and release histories.
use super::{
    BATCH, Instant, NeuralTokenConfig, NeuralTokenModel, TokenResult, VOCAB, Weight,
    density::Density, trace,
};
use nerva::compute::cuda::{CudaActivityInput, CudaActivityStreamConfig, CudaCompute};
use nerva::learning::ActivityReleaseConfig;

const SEED: u64 = 14801;
const PERIODS: usize = 22;
const TICKS: usize = 4;
const BLOCKS: [(u32, u32); 6] = [(1024, 1), (32, 1), (64, 1), (128, 1), (256, 1), (512, 1)];
const GROUPS: [(u32, u32); 7] = [
    (1024, 1),
    (128, 1),
    (128, 2),
    (128, 4),
    (128, 8),
    (128, 16),
    (128, 32),
];

fn build(n: usize, k: usize) -> TokenResult<NeuralTokenModel> {
    let opts = NeuralTokenConfig {
        seed: SEED,
        temperature: 0.02,
        learning_rate: 0.008,
        ..Default::default()
    };
    if k == 0 {
        return NeuralTokenModel::from_size(n, VOCAB, 16, opts);
    }
    let layout = Density::new(n, k)?;
    let scale = layout.factors(if n == 526 { "loop" } else { "raw" })?;
    let (mut graph, inputs, outputs) = layout.build(SEED)?;
    for syn in graph.synapses_mut() {
        let factor = scale.multiplier(syn.pre(), syn.post());
        syn.set_weight(Weight::new(syn.weight().get() * layout.gain() * factor)?)?;
    }
    NeuralTokenModel::from_network(graph, inputs, outputs, opts)
}

struct Timing {
    batch: f64,
    stream: f64,
    bits: Vec<u32>,
}

fn measure(gpu: &CudaCompute, net: &NeuralTokenModel, inspect: bool) -> TokenResult<Timing> {
    let drives: Vec<_> = (0..PERIODS * BATCH)
        .map(|i| {
            let token = (19 * i + i * i * 7) % VOCAB;
            Some(net.input_ids()[token])
        })
        .collect();
    let seeds: Vec<_> = (0..drives.len() * VOCAB)
        .map(|i| (i * 13 % 61) as f32 * 0.01 - 0.3)
        .collect();
    let rule = trace()?;
    let input = CudaActivityInput {
        periods: PERIODS,
        ticks_per_period: TICKS,
        drives: &drives,
        observe: net.output_ids(),
        amplitude: net.input_amplitude(),
        release: ActivityReleaseConfig::new(
            rule.peak_retention,
            rule.threshold,
            rule.release_fraction,
            rule.delayed,
        )?,
        gate: rule.gate,
        write_scale: rule.scale,
    };
    let mut bits = Vec::new();
    let start = Instant::now();
    let tape = gpu.record_activity(net.execution(), input)?;
    if inspect {
        bits.extend(tape.states()?.into_iter().map(f32::to_bits));
        bits.extend(tape.release_origins()?);
        bits.extend(tape.terminal_traces()?.into_iter().map(f32::to_bits));
        bits.extend(tape.observations().iter().map(|x| x.to_bits()));
    }
    let g = tape.backward(&seeds)?;
    let batch = start.elapsed().as_secs_f64();
    if inspect {
        for values in [g.weights, g.biases, g.memories] {
            assert!(values.iter().any(|&v| v != 0.));
            bits.extend(values.into_iter().map(f32::to_bits));
        }
    }
    let mut live = gpu.activity_stream(
        net.execution(),
        CudaActivityStreamConfig {
            amplitude: input.amplitude,
            observe: input.observe,
            release: input.release,
            gate: input.gate,
            write_scale: input.write_scale,
        },
    )?;
    // Also cover persistent inference, with a synchronized observation per token.
    let _ = live.observe()?;
    let start = Instant::now();
    for drive in drives {
        for _ in 0..TICKS {
            live.tick(drive)?;
        }
        let output = live.observe()?;
        if inspect {
            bits.extend(output.into_iter().map(f32::to_bits));
        }
    }
    let stream = start.elapsed().as_secs_f64();
    Ok(Timing {
        batch,
        stream,
        bits,
    })
}

pub fn run(args: &[String]) -> TokenResult<()> {
    let (index, rounds, layouts) = match args {
        [device, count] => (device, count, BLOCKS.as_slice()),
        [mode, device, count] if mode == "--gather" => (device, count, GROUPS.as_slice()),
        _ => return Err("expected --activity-launch [--gather] GPU ROUNDS".into()),
    };
    let device = CudaCompute::new(index.parse()?)?;
    let rounds = rounds.parse::<usize>()?;
    if rounds == 0 || !rounds.is_multiple_of(layouts.len()) {
        return Err("use one or more complete rotations of the launch order".into());
    }
    println!("neurons\tedges\tround\torder\tthreads\tlanes\tchecked_words\tbatch_ms\tstream_ms");
    for (n, k) in [(526, 2), (1000, 1), (1730, 2), (10_000, 0)] {
        let net = build(n, k)?;
        let edges = net.execution().edges().len();
        let mut reference = Vec::new();
        for r in 0..=rounds {
            for j in 0..layouts.len() {
                let (t, lanes) = layouts[(j + r) % layouts.len()];
                let gpu = device
                    .clone()
                    .with_activity_block_threads(t)?
                    .with_activity_row_lanes(lanes)?;
                let timing = measure(&gpu, &net, r == 0)?;
                if r == 0 {
                    if j == 0 {
                        reference = timing.bits;
                    } else if reference != timing.bits {
                        return Err(format!(
                            "different CUDA results for {n} cells, {t} threads, {lanes} lanes"
                        )
                        .into());
                    }
                    continue;
                }
                println!(
                    "{n}\t{edges}\t{r}\t{j}\t{t}\t{lanes}\t{}\t{:.6}\t{:.6}",
                    reference.len(),
                    timing.batch * 1000.,
                    timing.stream * 1000.
                );
            }
        }
    }
    Ok(())
}
