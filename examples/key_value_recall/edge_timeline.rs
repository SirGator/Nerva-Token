//! H70-J. Observe a stream without feeding markers or queries back into it.
//! The regular and paused paths share the payload, then process every filler.
use super::*;

const GAPS: [usize; 10] = [0, 1, 2, 4, 8, 16, 24, 32, 48, 64];
const MODES: [&str; 5] = ["Full", "Pause", "Restore", "NoMarker", "Decay"];

fn aged(lane: &IterativeExecution) -> Vec<f32> {
    lane.synaptic_trace().iter().map(|s| SLOW * s).collect()
}

fn pause_step(graph: &Graph, lane: &mut IterativeExecution, token: usize) -> TokenResult<()> {
    // Match run_gated_trace's order. Only the additive write is suppressed.
    lane.set_synaptic_trace_read(true);
    lane.run_inference(&graph.drives[token])?;
    lane.set_synaptic_trace_read(false);
    lane.set_synaptic_trace(aged(lane))?;
    Ok(())
}

fn checkpoint(
    graph: &Graph,
    gate: SynapticWriteGate,
    full: &IterativeExecution,
    pause: &IterativeExecution,
) -> TokenResult<[Vec<f32>; MODES.len()]> {
    let marked = |source: &IterativeExecution, restore: bool| -> TokenResult<Vec<f32>> {
        let mut lane = graph
            .template
            .spawn_from_replay(&source.continuous_replay_point()?)?;
        if restore {
            lane.set_synaptic_trace(pause.synaptic_trace().to_vec())?;
        }
        stream::local_step(graph, &mut lane, VOCABULARY - 1, Some(gate))?;
        Ok(lane.synaptic_trace().to_vec())
    };
    Ok([
        marked(full, false)?,
        marked(pause, false)?,
        marked(full, true)?,
        aged(full),
        aged(pause),
    ])
}

#[derive(Clone, Copy, Default)]
struct Counts {
    trials: usize,
    all_correct: usize,
    initial_correct: usize,
    kept: usize,
    correct: usize,
}

fn measure(
    graph: &Graph,
    gate: SynapticWriteGate,
    head: &Head,
    groups: &[[Vec<usize>; COPY_WIDTH]],
    noise: &[usize],
) -> TokenResult<[[Counts; MODES.len()]; GAPS.len()]> {
    let mut counts = [[Counts::default(); MODES.len()]; GAPS.len()];
    for group in groups {
        let mut full = continuous::prefix_lane(graph)?;
        for &token in &group[0][..2 * COPY_WIDTH] {
            stream::local_step(graph, &mut full, token, Some(gate))?;
        }
        let mut pause = graph
            .template
            .spawn_from_replay(&full.continuous_replay_point()?)?;
        let mut initial = [false; MODES.len()];
        let mut seen = 0;
        for (row, gap) in counts.iter_mut().zip(GAPS) {
            for &token in &noise[seen..gap] {
                stream::local_step(graph, &mut full, token, Some(gate))?;
                pause_step(graph, &mut pause, token)?;
            }
            seen = gap;
            let traces = checkpoint(graph, gate, &full, &pause)?;
            for ((cell, first), trace) in row.iter_mut().zip(&mut initial).zip(traces) {
                let responses = graph.read(&full, &trace, &[], true, 4)?;
                let correct = responses
                    .iter()
                    .zip(group)
                    .filter(|(output, query)| head.predict(output) == query[FIRST_TARGET + 1])
                    .count();
                let all = correct == COPY_WIDTH;
                if gap == 0 {
                    *first = all;
                }
                cell.trials += 1;
                cell.correct += correct;
                cell.all_correct += usize::from(all);
                cell.initial_correct += usize::from(*first);
                cell.kept += usize::from(*first && all);
            }
        }
    }
    Ok(counts)
}

pub(crate) fn run(
    seed: u64,
    arm: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    if !matches!(arm, "Open" | "Prefix") {
        return Err("expected Open or Prefix for H70-J timeline".into());
    }
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-J test group".into());
    };
    let graph = continuous::graph_for(seed, arm)?;
    let open = continuous::graph_for(seed, "Open")?;
    let gate = SynapticWriteGate::new(read::WRITE)?;
    let head = joint::train_lengths(&open, training, gate, joint::LONG)?;
    println!(
        "seed\tfiller_seed\tprefix\tdelay\tmode\ttrials\tall_correct\tinitial_correct\tkept\tcorrect"
    );
    for filler in continuous::FILLERS {
        let noise = revision::key_noise(filler);
        let counts = measure(&graph, gate, &head, groups, &noise)?;
        for (gap, row) in GAPS.into_iter().zip(counts) {
            for (mode, c) in MODES.into_iter().zip(row) {
                println!(
                    "{seed}\t{filler}\t{arm}\t{gap}\t{mode}\t{}\t{}\t{}\t{}\t{}",
                    c.trials, c.all_correct, c.initial_correct, c.kept, c.correct
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_leave_the_stream_intact_and_pause_only_writes() -> TokenResult<()> {
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let noise = revision::key_noise(2101);
        let gate = SynapticWriteGate::new(read::WRITE)?;
        for arm in ["Open", "Prefix"] {
            let graph = continuous::graph_for(2001, arm)?;
            let mut full = continuous::prefix_lane(&graph)?;
            for token in writes {
                stream::local_step(&graph, &mut full, token, Some(gate))?;
            }
            let mut pause = graph
                .template
                .spawn_from_replay(&full.continuous_replay_point()?)?;
            let mut decay = aged(&full);
            let mut seen = 0;
            for gap in GAPS {
                for &token in &noise[seen..gap] {
                    stream::local_step(&graph, &mut full, token, Some(gate))?;
                    pause_step(&graph, &mut pause, token)?;
                    decay.iter_mut().for_each(|s| *s *= SLOW);
                }
                seen = gap;
                let [marked, paused, restored, no_marker, aged_only] =
                    checkpoint(&graph, gate, &full, &pause)?;
                let mut direct = revision::branches(&graph, Some(gate), &writes, &noise[..gap])?;
                assert_eq!(graph.read(&full, &marked, &[], true, 4)?, direct(&[])?);
                assert_eq!(decay, aged_only);
                if gap == 0 {
                    assert_eq!(marked, paused);
                    assert_eq!(marked, restored);
                    assert_eq!(no_marker, aged_only);
                } else {
                    assert_ne!(no_marker, aged_only);
                    assert_ne!(marked, restored);
                    if gap == 1 {
                        assert_eq!(full.outputs(), pause.outputs());
                        assert_eq!(paused, restored);
                    }
                }
            }
        }
        Ok(())
    }
}
