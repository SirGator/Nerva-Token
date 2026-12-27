//! H107. Perturb independent copies of H104's trained Paired graph at inference only.
use super::*;
use nerva::{
    learning::{ActivityReleaseConfig, ActivityReleaseDetector},
    runtime::iterative::IterativeExecution,
};
use std::io::Write;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Probe {
    Native,
    ZeroBias,
    ZeroMemory,
    StartMemory,
    StartWeights,
    BiasOnly,
    FlatOutput,
    FlatInner,
    FlatAll,
}

fn family(e: &Synapse) -> usize {
    match e.pre().0 as usize {
        i if i < N => 0, // stimulus -> source
        i if i < V => 1, // context -> receiver
        i if i < Y => 2, // new contact
        _ => 3,          // receiver -> output
    }
}

fn intervene(
    m: &NeuralTokenModel,
    initial: &Network,
    condition: Probe,
) -> TokenResult<IterativeExecution> {
    use Probe::*;
    let mut lane = m.execution().continuous_template()?.spawn(0)?;
    let mut cells = lane.continuous_params().unwrap();
    assert!(
        lane.continuous_bias_offsets().is_empty() && lane.continuous_memory_offsets().is_empty()
    );
    match condition {
        ZeroBias => cells.bias = 0.,
        ZeroMemory => cells.memory = 0.,
        StartMemory | BiasOnly => cells.memory = 0.3,
        _ => {}
    }
    lane.set_continuous_params(cells)?;
    if matches!(condition, StartWeights | BiasOnly) {
        lane.replace_network(initial.clone())?;
    } else if matches!(condition, FlatOutput | FlatInner | FlatAll) {
        let mut means = [0.; 4];
        let mut sizes = [0; 4];
        for e in lane.network().synapses() {
            means[family(e)] += f64::from(e.weight().get()) / N as f64;
            sizes[family(e)] += 1;
        }
        assert_eq!(sizes, [N; 4]);
        for e in lane.network_mut().synapses_mut() {
            let group = family(e);
            if condition == FlatAll || (condition == FlatOutput) == (group == 3) {
                e.set_weight(Weight::new(means[group] as f32)?)?;
            }
        }
        lane.refresh_edges()?;
    }
    Ok(lane)
}

// The same rectangular pulse, detector and write API as H104. The copy
// exposes parameter interventions without modifying the training owner.
fn response(
    lane: &mut IterativeExecution,
    drive: Option<(NeuronId, f32)>,
) -> TokenResult<Vec<f32>> {
    lane.reset()?;
    lane.clear_synaptic_trace();
    lane.set_synaptic_trace_read(true);
    let r = rule()?;
    let config =
        ActivityReleaseConfig::new(r.peak_retention, r.threshold, r.release_fraction, r.delayed)?;
    let mut detectors = [ActivityReleaseDetector::default(); CELLS];
    let mut origin = [0.; CELLS];
    for _ in 0..4 {
        lane.tick_inference(drive.as_slice())?;
        let selected: [bool; CELLS] = std::array::from_fn(|i| {
            let delta = lane.outputs()[i] - lane.state().previous_outputs()[i];
            detectors[i].sample(delta.abs(), config).released
        });
        lane.advance_gated_sources_observed(&origin, &selected, r.gate, r.scale, |_, _, _, _| {})?;
        for (i, active) in selected.into_iter().enumerate() {
            if active {
                origin[i] = lane.outputs()[i];
            }
        }
    }
    Ok(lane.outputs()[V..X].to_vec())
}

fn measure(
    out: &mut impl Write,
    m: &mut NeuralTokenModel,
    initial: &Network,
    target: &[usize; N],
    condition: Probe,
) -> TokenResult<usize> {
    let mut lane = intervene(m, initial, condition)?;
    let params = lane.continuous_params().unwrap();
    let mut read = |token: Option<usize>| -> TokenResult<Vec<f32>> {
        let row = response(
            &mut lane,
            token.map(|i| (m.input_ids()[i], m.input_amplitude())),
        )?;
        if condition == Probe::Native {
            let reference = probe(m, token)?;
            assert!(
                row.iter()
                    .zip(reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(row)
    };
    let quiet = read(None)?;
    let mut hits = 0;
    let mut contexts = 0;
    let mut loss = 0.;
    let mut signal = 0.;
    for (i, &j) in target.iter().enumerate() {
        let row = read(Some(i))?;
        let goal = N + j;
        hits += usize::from(wins(&row, goal));
        contexts += usize::from(wins(&read(Some(N + i))?, N + i));
        signal += f64::from(row[goal]) - f64::from(quiet[goal]);
        loss += row
            .iter()
            .map(|&v| ((f64::from(v) - f64::from(row[goal])) / 0.125).exp())
            .sum::<f64>()
            .ln();
    }
    let low = quiet[N..].iter().copied().fold(f32::INFINITY, f32::min);
    let high = quiet[N..].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = f64::from(high) - f64::from(low);
    if condition == Probe::ZeroBias {
        assert!(quiet.iter().all(|&x| x == 0.0));
    }
    if condition == Probe::FlatAll {
        assert_eq!(span, 0.0);
    }
    writeln!(
        out,
        "{condition:?}\t{:.9}\t{:.9}\t{hits}\t{contexts}\t{span:.9}\t{:.9}\t{:.9}",
        params.bias,
        params.memory,
        signal / N as f64,
        loss / N as f64
    )?;
    Ok(hits)
}

#[test]
fn h107_resting_response() -> TokenResult<()> {
    use Probe::*;
    let mut out = Vec::new();
    writeln!(
        out,
        "seed\trotation\tweight\tprobe\tbias\tmemory\thits\tcontexts\tquiet_span\tmean_delta\tnll"
    )?;
    for (weight, expected) in [(0.1, 61), (0.4, 116)] {
        let mut native = 0;
        for seed in 13501..=13503 {
            for rotation in 0..N {
                let mut m = model(seed)?;
                assert_eq!(m.temperature(), 0.125);
                let s = Schedule::new(seed, rotation);
                let (mut selector, _) = observe(&mut m, &s, Arm::Paired, weight)?;
                assert_eq!(m.form_activity_synapses(&mut selector)?, N);
                let initial = m.execution().network().clone();
                let batch: Vec<_> = s
                    .target
                    .iter()
                    .enumerate()
                    .map(|(i, j)| vec![i, N + j])
                    .collect();
                for _ in 0..64 {
                    m.train_activity_language(rule()?, &batch)?;
                }
                for condition in [
                    Native,
                    ZeroBias,
                    ZeroMemory,
                    StartMemory,
                    StartWeights,
                    BiasOnly,
                    FlatOutput,
                    FlatInner,
                    FlatAll,
                ] {
                    write!(&mut out, "{seed}\t{rotation}\t{weight}\t")?;
                    let hits = measure(&mut out, &mut m, &initial, &s.target, condition)?;
                    if condition == Native {
                        native += hits;
                    }
                }
            }
        }
        assert_eq!(native, expected);
    }
    if let Some(path) = std::env::var_os("H107_REST_TSV") {
        std::fs::write(path, out)?;
    }
    Ok(())
}
