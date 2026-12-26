//! H83. Matched four-tick interventions, followed by read-only probe branches.
use super::*;
use nerva::core::NeuronId;

type Drive = [(NeuronId, f32)];
const STAGES: [&str; 14] = [
    "T1",
    "T2",
    "T3",
    "T4",
    "Key",
    "Wait",
    "Other1",
    "Other2",
    "Other3",
    "KeyOff",
    "WaitOff",
    "Other1Off",
    "Other2Off",
    "Other3Off",
];

fn assert_same(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

// The rectangular pulse has ended. No pending amplitude or future write is
// needed on these branches. Each starts at the same physical time.
fn cues(graph: &IterativeExecution, keys: [&Drive; 4]) -> TokenResult<Vec<Vec<f32>>> {
    let template = graph.continuous_template()?;
    let snapshot = graph.continuous_replay_point()?;
    let mut rows = Vec::new();
    for read in [true, false] {
        for drive in [keys[0], &[], keys[1], keys[2], keys[3]] {
            let mut probe = template.spawn_from_replay(&snapshot)?;
            probe.set_synaptic_trace_read(read);
            for _ in 0..4 {
                probe.tick_inference(drive)?;
            }
            assert_same(graph.synaptic_trace(), probe.synaptic_trace());
            rows.push(probe.outputs().to_vec());
        }
    }
    Ok(rows)
}

fn paired(
    stream: &mut EventStream<'_>,
    keys: [&Drive; 4],
    input: Option<usize>,
    drive: &Drive,
) -> TokenResult<Vec<Vec<f32>>> {
    let graph = stream.execution();
    let mut hold = graph
        .continuous_template()?
        .spawn_from_replay(&graph.continuous_replay_point()?)?;
    assert!(hold.synaptic_trace_read());
    let original = graph.synaptic_trace().to_vec();
    let mut fast_rows = Vec::new();
    let mut held_rows = Vec::new();
    for tick in 0..4 {
        stream.tick(if tick == 0 { input } else { None })?;
        hold.tick_inference(drive)?;
        let fast = stream.execution();
        assert_eq!(fast.state().time(), hold.state().time());
        if tick == 0 {
            assert_same(fast.outputs(), hold.outputs());
            assert_same(fast.slow_states(), hold.slow_states());
        }
        fast_rows.push(fast.outputs().to_vec());
        held_rows.push(hold.outputs().to_vec());
    }
    assert_same(&original, hold.synaptic_trace());
    fast_rows.extend(cues(stream.execution(), keys)?);
    held_rows.extend(cues(&hold, keys)?);
    fast_rows.extend(held_rows);
    Ok(fast_rows)
}

fn count(data: &[Sample], view: usize) -> TokenResult<(usize, usize)> {
    let (mut old, mut new) = (0, 0);
    for fold in 0..3 {
        let (prior, incoming) = fit_values(data, view, fold)?;
        for s in data.iter().filter(|s| s.fold == fold) {
            old += usize::from(prior.predict(&s.views[view]) == s.old);
            new += usize::from(incoming.predict(&s.views[view]) == s.new);
        }
    }
    Ok((old, new))
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let (mut model, _, gate) = setup(seed)?;
    let drives = (0..7)
        .map(|id| model.token_drive(id))
        .collect::<TokenResult<Vec<_>>>()?;
    let cfg = observation(gate);
    println!("seed\tkind\tinput\twrites\tstage\ttrials\told\tnew");
    for kind in ["Immediate", "Mixed", "Periodic"] {
        for input in ["Value", "Silent"] {
            let data = samples(&mut model, cfg, kind, |stream, key, new| {
                let keys =
                    std::array::from_fn(|j| drives[VALUES + (key - VALUES + j) % 4].as_slice());
                if input == "Value" {
                    paired(stream, keys, Some(new), &drives[new])
                } else {
                    paired(stream, keys, None, &[])
                }
            })?;
            assert_eq!(data.len(), 972);
            if input == "Silent" {
                for endings in data.as_chunks::<3>().0 {
                    assert!(endings.iter().all(|s| s.views == endings[0].views));
                }
            }
            for (branch, writes) in ["Fast", "Hold"].into_iter().enumerate() {
                for (offset, stage) in STAGES.iter().enumerate() {
                    let view = 1 + branch * STAGES.len() + offset;
                    let (old, new) = count(&data, view)?;
                    if input == "Silent" {
                        assert_eq!(new, 324);
                    }
                    println!(
                        "{seed}\t{kind}\t{input}\t{writes}\t{stage}\t{}\t{old}\t{new}",
                        data.len()
                    );
                }
            }
        }
    }
    Ok(())
}
