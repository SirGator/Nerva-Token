//! H100. Single-process resource probe for a fixed input code on a sparse graph.
#[path = "fast_language/input_codes.rs"]
mod input_codes;
#[path = "fast_language/scale.rs"]
mod scale;

use nerva::core::{NeuronId, continuous::ContinuousParams};
use nerva_token::{ActivityTrace, SynapticWriteGate, TokenConfig, TokenModel, TokenResult};
use scale::{network, peak_rss};
use std::time::Instant;

const NEURONS: usize = 1_000_000;
const DEGREE: usize = 4;
const READOUT: usize = 64;

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [vocab, arm] = args.as_slice() else {
        return Err("expected VOCAB ARM".into());
    };
    let vocab: usize = vocab.parse()?;
    // The large identity alone needs 4 GiB as a dense FP32 table.
    let (width, train) = match (vocab, arm.as_str()) {
        (135, "c" | "d" | "e" | "f") => (251, true),
        (32768, "c") => (32768, false),
        (32768, "e" | "f") => (128, true),
        _ => return Err("expected 135 c|d|e|f or 32768 c|e|f".into()),
    };
    let config = TokenConfig {
        embedding_dim: width,
        readout_width: READOUT,
        hidden_width: READOUT,
        seed: 13501,
        calibration_tokens: 2,
        head_learning_rate: 0.003,
        ..TokenConfig::default()
    };
    let input = (0..width).map(|i| NeuronId((4 * i) as u64)).collect();
    let readout = (0..READOUT)
        .map(|j| NeuronId((4 * (j * width / READOUT) + 1) as u64))
        .collect();
    let params = ContinuousParams {
        memory: 0.3,
        ..ContinuousParams::default()
    };
    let start = Instant::now();
    let graph = network(NEURONS, DEGREE, &config)?;
    let mut model = TokenModel::from_network(vocab, config, graph, input, readout, params, 0.9)?;
    input_codes::install(&mut model, arm)?;
    let build_seconds = start.elapsed().as_secs_f64();
    let build_rss = peak_rss()?;
    let edges = model.execution().edges().len();
    if edges != NEURONS * DEGREE {
        return Err("wrong graph size".into());
    }
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let story = [vec![0, vocab / 2, vocab - 1]];
    let initial = [model.token_drive(0)?, model.token_drive(vocab / 2)?];
    let active = initial[0].iter().filter(|(_, x)| *x != 0.).count();
    for row in &initial {
        let norm = row
            .iter()
            .map(|(_, x)| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt();
        if row.len() != width
            || row.iter().filter(|(_, x)| *x != 0.).count() != active
            || !(0.899999..=0.900001).contains(&norm)
        {
            return Err("invalid scaled input code".into());
        }
    }
    let mut logits = 0;
    let mut finite = true;
    let start = Instant::now();
    let score = model.evaluate_activity_language_observed(rule, &story, |_, _, step| {
        logits += step.logits.len();
        finite &= step.logits.len() == vocab && step.logits.iter().all(|x| x.is_finite());
    })?;
    let score_seconds = start.elapsed().as_secs_f64();
    let score_rss = peak_rss()?;
    if !finite || logits != 2 * vocab || score.tokens != 2 || !score.loss.is_finite() {
        return Err("invalid scale logits".into());
    }

    let train_seconds = if train {
        let start = Instant::now();
        let report = model.train_activity_language_fixed_input(rule, &story)?;
        let seconds = start.elapsed().as_secs_f64();
        if report.tokens != score.tokens
            || report.loss != score.loss
            || initial != [model.token_drive(0)?, model.token_drive(vocab / 2)?]
        {
            return Err("training did not preserve the input or reproduce the initial loss".into());
        }
        format!("{seconds:.9}")
    } else {
        "NA".to_owned()
    };
    println!(
        "neurons\tedges\tvocab\tarm\tinput_width\tactive\tinput_bytes\treadout\tdecoder_bytes\tscored\tlogits\tnll\tupdates\tbuild_seconds\tscore_seconds\ttrain_seconds\tbuild_rss_kib\tscore_rss_kib\tpeak_rss_kib"
    );
    println!(
        "{NEURONS}\t{edges}\t{vocab}\t{arm}\t{width}\t{active}\t{}\t{READOUT}\t{}\t{}\t{logits}\t{:.9}\t{}\t{build_seconds:.9}\t{score_seconds:.9}\t{train_seconds}\t{build_rss}\t{score_rss}\t{}",
        vocab * width * 4,
        vocab * (READOUT + 1) * 4,
        score.tokens,
        score.loss,
        usize::from(train),
        peak_rss()?
    );
    Ok(())
}
