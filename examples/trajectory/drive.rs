//! H84 follow-up. Compare sustained bias and a late intervention at fixed traces.
use super::*;

const BIAS: f32 = 0.01;
const OFF_START: usize = START + 1 + TIMES.len();
const QUERY: usize = OFF_START + 2;
const CUES: [&str; 4] = ["Wait", "Key", "Other", "Marker"];
const SUFFIXES: [&str; 4] = ["", "Off", "Reset", "ResetOff"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bias {
    Rest,
    Tonic,
    Late,
}

fn same_trace(a: &IterativeExecution, b: &IterativeExecution) {
    assert!(
        a.synaptic_trace()
            .iter()
            .map(|x| x.to_bits())
            .eq(b.synaptic_trace().iter().map(|x| x.to_bits()))
    );
}

fn observe(
    stream: &mut EventStream<'_>,
    drives: &[Vec<(NeuronId, f32)>],
    key: usize,
    new: usize,
    arm: Bias,
) -> TokenResult<Vec<Vec<f32>>> {
    present(stream, new)?;
    let graph = stream.execution();
    let mut views = vec![graph.outputs().to_vec()];
    let template = graph.continuous_template()?;
    let snapshot = graph.continuous_replay_point()?;
    let mut active = template.spawn_from_replay(&snapshot)?;
    let mut off = template.spawn_from_replay(&snapshot)?;
    off.set_synaptic_trace_read(false);
    if arm == Bias::Late {
        let mut params = graph.continuous_params().unwrap();
        params.bias = BIAS;
        active.set_continuous_params(params)?;
        off.set_continuous_params(params)?;
    }
    for tick in 1..=64 {
        active.tick_inference(&[])?;
        if TIMES.contains(&tick) {
            views.push(active.outputs().to_vec());
        }
    }
    for tick in 1..=64 {
        off.tick_inference(&[])?;
        if tick == 16 || tick == 64 {
            views.push(off.outputs().to_vec());
        }
    }
    same_trace(graph, &active);
    same_trace(graph, &off);

    // Checkpoint after 64 steps with reading on. Each further branch has
    // identical stored traces. Only the last four ticks may use a cue.
    let template = active.continuous_template()?;
    let snapshot = active.continuous_replay_point()?;
    let other = VALUES + (key - VALUES + 1) % 4;
    let inputs: [&[_]; 4] = [&[], &drives[key], &drives[other], &drives[MARKER]];
    for suffix in SUFFIXES {
        for input in inputs {
            let mut lane = template.spawn_from_replay(&snapshot)?;
            if suffix.starts_with("Reset") {
                lane.reset()?;
                assert!(lane.outputs().iter().all(|&x| x == 0.));
                assert_eq!(active.state().time(), lane.state().time());
            }
            lane.set_synaptic_trace_read(!suffix.ends_with("Off"));
            for _ in 0..4 {
                lane.tick_inference(input)?;
            }
            same_trace(graph, &lane);
            views.push(lane.outputs().to_vec());
        }
    }
    assert_eq!(views.len() + START, QUERY + CUES.len() * SUFFIXES.len());
    Ok(views)
}

pub(crate) fn run(seed: u64, name: &str) -> TokenResult<()> {
    let arm = match name {
        "Rest" => Bias::Rest,
        "Late" => Bias::Late,
        "Tonic" => Bias::Tonic,
        _ => return Err("expected Rest, Late or Tonic".into()),
    };
    let (mut model, _, gate) = setup(seed)?;
    let mut params = model.execution().continuous_params().unwrap();
    assert_eq!(params.bias, 0.);
    if arm == Bias::Tonic {
        params.bias = BIAS;
        model.use_continuous_backbone(params)?;
    }
    let drives = (0..=MARKER)
        .map(|id| model.token_drive(id))
        .collect::<TokenResult<Vec<_>>>()?;
    let data = KINDS
        .into_iter()
        .map(|kind| {
            samples(&mut model, observation(gate), kind, |stream, key, new| {
                observe(stream, &drives, key, new, arm)
            })
        })
        .collect::<TokenResult<Vec<_>>>()?;
    let quiet = (0..3)
        .map(|fold| common(&data, fold))
        .collect::<TokenResult<Vec<_>>>()?;
    let query = (0..3)
        .map(|fold| pooled(&data, fold, QUERY, CUES.len()))
        .collect::<TokenResult<Vec<_>>>()?;
    println!(
        "seed\tkind\tarm\tstage\ttrials\told\tnew\tboth\tfit_old\tfit_new\tfit_both\trms\tspread"
    );
    for (kind, rows) in KINDS.into_iter().zip(&data) {
        for (stage, view) in [
            ("Start", START),
            ("Quiet16", START + 3),
            ("Quiet64", START + TIMES.len()),
            ("Off16", OFF_START),
            ("Off64", OFF_START + 1),
        ] {
            println!(
                "{seed}\t{kind}\t{arm:?}\t{stage}\t{}",
                results(rows, view, &quiet)?
            );
        }
        for (index, suffix) in SUFFIXES.iter().enumerate() {
            for (cue, label) in CUES.iter().enumerate() {
                let view = QUERY + index * CUES.len() + cue;
                println!(
                    "{seed}\t{kind}\t{arm:?}\t{label}{suffix}\t{}",
                    results(rows, view, &query)?
                );
            }
        }
    }
    Ok(())
}

#[test]
fn from_rest_the_trace_affects_the_second_response_but_not_the_first() -> TokenResult<()> {
    let (mut model, _, gate) = setup(12101)?;
    let drives = (0..=MARKER)
        .map(|i| model.token_drive(i))
        .collect::<TokenResult<Vec<_>>>()?;
    let mut lane = Lane::new(&mut model, observation(gate))?;
    let Runner::Stream(stream) = &mut lane.runner else {
        unreachable!()
    };
    for id in [3, 0, 4, 1, 5, 0, 6, 2, 3] {
        present(stream, id)?;
    }
    let views = observe(stream, &drives, 3, 1, Bias::Rest)?;
    let wait = QUERY - START + CUES.len() * 2;
    assert!(views[wait].iter().all(|&x| x == 0.));
    assert_ne!(views[wait + 1], views[wait + 1 + CUES.len()]);
    let graph = stream.execution();
    let mut read = graph
        .continuous_template()?
        .spawn_from_replay(&graph.continuous_replay_point()?)?;
    read.reset()?;
    same_trace(graph, &read);
    let mut off = read
        .continuous_template()?
        .spawn_from_replay(&read.continuous_replay_point()?)?;
    off.set_synaptic_trace_read(false);
    read.tick_inference(&drives[3])?;
    off.tick_inference(&drives[3])?;
    assert_eq!(read.outputs(), off.outputs());
    read.tick_inference(&drives[3])?;
    off.tick_inference(&drives[3])?;
    assert_ne!(read.outputs(), off.outputs());
    Ok(())
}
