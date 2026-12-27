//! H99. Resource smoke tests on imported sparse NERVA graphs.
use nerva::core::{
    Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId, continuous::ContinuousParams,
};
use nerva::math::Position3D;
use nerva::primitives::Weight;
use nerva_token::{
    ActivityTrace, GraphOutput, SynapticWriteGate, TokenConfig, TokenModel, TokenResult,
};
use std::time::Instant;

const INPUTS: usize = 64;

fn network(neurons: usize, degree: usize, config: &TokenConfig) -> TokenResult<Network> {
    let mut net = Network::new();
    for i in 0..neurons {
        let polarity = if i >= 2 * INPUTS && i % 4 == 2 {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            NeuronId(i as u64),
            Position3D::new((i % 1024) as f32, (i / 1024) as f32, 0.),
            polarity,
            None,
            config.cell,
            SimTime::ZERO,
        )?)?;
    }
    let weight = Weight::new(0.1)?;
    for source in 0..neurons {
        for offset in 1..=degree {
            net.add_synapse(Synapse::new(
                SynapseId((source * degree + offset) as u64),
                NeuronId(source as u64),
                NeuronId(((source + offset) % neurons) as u64),
                weight,
                1,
                true,
            )?)?;
        }
    }
    Ok(net)
}

fn peak_rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let count = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(count.parse()?)
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [neurons, degree, vocab, arm, mode] = args.as_slice() else {
        return Err("expected NEURONS DEGREE VOCAB a|b|c score|train".into());
    };
    let (neurons, degree, vocab): (usize, usize, usize) =
        (neurons.parse()?, degree.parse()?, vocab.parse()?);
    let width = match arm.as_str() {
        "a" => 64,
        "b" => vocab,
        "c" => 32,
        _ => return Err("unknown architecture".into()),
    };
    if vocab <= 32
        || neurons / 2 < width.max(INPUTS)
        || degree == 0
        || degree >= neurons
        || neurons.checked_mul(degree).is_none()
        || !matches!(mode.as_str(), "score" | "train")
    {
        return Err("invalid scale dimensions or operation".into());
    }
    let config = TokenConfig {
        embedding_dim: INPUTS,
        readout_width: width,
        hidden_width: INPUTS,
        seed: 13501,
        calibration_tokens: 2,
        head_learning_rate: 0.003,
        ..TokenConfig::default()
    };
    let input = (0..INPUTS).map(|i| NeuronId((2 * i) as u64)).collect();
    let readout = (0..width).map(|i| NeuronId((2 * i + 1) as u64)).collect();
    let build = Instant::now();
    let graph = network(neurons, degree, &config)?;
    let params = ContinuousParams {
        memory: 0.3,
        ..ContinuousParams::default()
    };
    let mut model = TokenModel::from_network(vocab, config, graph, input, readout, params, 0.9)?;
    if arm == "b" {
        model.configure_graph_output(GraphOutput::Direct, true)?;
    }
    if arm == "c" {
        model.configure_graph_output(GraphOutput::Distributed { width, seed: 99100 }, true)?;
    }
    let build_seconds = build.elapsed().as_secs_f64();
    let build_rss = peak_rss()?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let story = [vec![0, vocab / 2, vocab - 1]];
    let start = Instant::now();
    let mut scored = 0;
    let mut finite = true;
    let score = model.evaluate_activity_language_observed(rule, &story, |_, _, step| {
        scored += step.logits.len();
        finite &= step.logits.iter().all(|x| x.is_finite());
    })?;
    let score_seconds = start.elapsed().as_secs_f64();
    if !finite || scored != 2 * vocab || !score.loss.is_finite() {
        return Err("invalid scale logits".into());
    }
    let train_seconds = if mode == "train" {
        let start = Instant::now();
        let report = if arm == "a" {
            model.train_activity_language(rule, &story)?
        } else {
            model.train_activity_language_fixed_output(rule, &story)?
        };
        if report.tokens != score.tokens || !report.loss.is_finite() {
            return Err("invalid scale training report".into());
        }
        format!("{:.9}", start.elapsed().as_secs_f64())
    } else {
        "NA".to_owned()
    };
    println!(
        "neurons\tedges\tvocab\tarm\tmode\twidth\tdecoder_bytes\tscored\tnll\tbuild_seconds\tscore_seconds\ttrain_seconds\tbuild_rss_kib\tpeak_rss_kib"
    );
    println!(
        "{neurons}\t{}\t{vocab}\t{arm}\t{mode}\t{width}\t{}\t{}\t{:.9}\t{build_seconds:.9}\t{score_seconds:.9}\t{train_seconds}\t{build_rss}\t{}",
        model.execution().edges().len(),
        vocab * (width + 1) * 4,
        score.tokens,
        score.loss,
        peak_rss()?
    );
    Ok(())
}
