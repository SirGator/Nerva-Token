//! H70-L: repeated transitions, write accumulation and local damping.
use super::*;
use nerva_token::WriteDamping;
use std::io::{BufWriter, Write};

const CYCLES: [[usize; COPY_WIDTH]; 6] = [
    [3, 4, 5, 6],
    [3, 4, 6, 5],
    [3, 5, 4, 6],
    [3, 5, 6, 4],
    [3, 6, 4, 5],
    [3, 6, 5, 4],
];
const HEADER: &str = "seed\tfiller_seed\trule\tdelay\tedges\tclip_events\tsaturated\tsum_raw\tsum_effective\tsum_net\tsum_drift_sq\tsum_initial_sq\tsum_depression";

fn histories() -> impl Iterator<Item = (u64, Vec<usize>)> {
    (0..12).flat_map(|slot| {
        let mut block = CYCLES[slot / 2];
        let first = VALUES + slot % COPY_WIDTH;
        let shift = block.iter().position(|&x| x == first).unwrap();
        block.rotate_left(shift);
        let id = 6201 + slot as u64;
        let mut rng = SplitMix64::new(id);
        let mut blocks = vec![block];
        while blocks.len() < 16 {
            let mut next = CYCLES[0];
            shuffle(&mut next, &mut rng);
            if blocks.last() != Some(&next) {
                blocks.push(next);
            }
        }
        [(0, 1), (100, 4), (200, 16)]
            .into_iter()
            .map(move |(offset, repeats)| {
                let noise = blocks[..16 / repeats]
                    .iter()
                    .flat_map(|b| b.repeat(repeats))
                    .collect();
                (id + offset, noise)
            })
    })
}

#[derive(Default)]
struct Drift {
    edges: usize,
    clip_events: usize,
    saturated: usize,
    raw: f64,
    effective: f64,
    net: f64,
    drift_sq: f64,
    initial_sq: f64,
    depression: f64,
}

/// Only measurement state. None of these accumulators are fed into the model.
fn track(
    graph: &Graph,
    gate: SynapticWriteGate,
    groups: &[[Vec<usize>; COPY_WIDTH]],
    noise: &[usize],
) -> TokenResult<[Drift; 2]> {
    let mut measurements: [Drift; 2] = Default::default();
    for group in groups {
        let mut lane = continuous::prefix_lane(graph)?;
        for &token in &group[0][..2 * COPY_WIDTH] {
            stream::local_step(graph, &mut lane, token, Some(gate))?;
        }
        let mut aged = lane.synaptic_trace().to_vec();
        let initial_sq: f64 = aged.iter().map(|&x| f64::from(x).powi(2)).sum();
        let mut signed = vec![0.0_f64; aged.len()];
        let (mut clip, mut raw, mut effective) = (0, 0.0, 0.0);
        let mut start = 0;
        for (m, end) in measurements.iter_mut().zip([16, 64]) {
            for &token in &noise[start..end] {
                lane.run_gated_trace_observed(&graph.drives[token], SLOW, gate, |i, old, u, v| {
                    aged[i] *= SLOW;
                    clip += usize::from((SLOW * old + v).abs() > 0.9);
                    raw += f64::from(u.abs());
                    effective += f64::from(v.abs());
                    signed[i] += f64::from(v);
                })?;
            }
            start = end;
            m.edges += aged.len();
            m.clip_events += clip;
            m.raw += raw;
            m.effective += effective;
            m.initial_sq += initial_sq;
            m.net += signed.iter().map(|v| v.abs()).sum::<f64>();
            m.depression += lane
                .write_depression()
                .iter()
                .map(|&d| f64::from(d))
                .sum::<f64>();
            for (&s, &a) in lane.synaptic_trace().iter().zip(&aged) {
                m.saturated += usize::from(s.abs() == 0.9);
                m.drift_sq += (f64::from(s) - f64::from(a)).powi(2);
            }
        }
    }
    Ok(measurements)
}

pub(crate) fn run(
    seed: u64,
    name: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    path: &str,
) -> TokenResult<()> {
    let damping = match name {
        "Off" => WriteDamping::Off,
        "Half" => WriteDamping::Half,
        "Agreement" => WriteDamping::Agreement,
        "Depression" => WriteDamping::Depression,
        _ => return Err("unknown H70-L write rule".into()),
    };
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-L group".into());
    };
    if training.len() != TRAIN_END * COPY_WIDTH * COPY_WIDTH || groups.len() != 240 {
        return Err("unexpected H70-L split".into());
    }
    let graph = continuous::graph_for(seed, "LiveOpen")?;
    let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(damping);
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "{HEADER}")?;
    // The first held-out order contains all 15 assignments in four rotations.
    let sample = &groups[..groups.len() / HELD_OUT_ORDERS.len()];
    for (id, noise) in histories() {
        for (delay, m) in [16, 64]
            .into_iter()
            .zip(track(&graph, gate, sample, &noise)?)
        {
            writeln!(
                out,
                "{seed}\t{id}\t{name}\t{delay}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                m.edges,
                m.clip_events,
                m.saturated,
                m.raw,
                m.effective,
                m.net,
                m.drift_sq,
                m.initial_sq,
                m.depression
            )?;
        }
    }
    out.flush()?;
    let heads = train(&graph, gate, training)?
        .into_iter()
        .enumerate()
        .map(|(i, head)| (format!("{name}-{}", i + 1), head))
        .collect();
    diversity::evaluate(seed, &graph, gate, groups, heads, histories(), None)
}

fn train(
    graph: &Graph,
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
) -> TokenResult<Vec<Head>> {
    (1..=3)
        .map(|rep| {
            let plan = diversity::schedule(rep, TRAIN_END * COPY_WIDTH);
            joint::train_schedule(graph, training, gate, joint::LONG, &plan)
        })
        .collect()
}

/// Diagnostic intervention on a fork. Keep the trace and all cell states.
pub(super) fn release_depression(lane: &mut IterativeExecution) -> TokenResult<()> {
    let trace = lane.synaptic_trace().to_vec();
    lane.clear_synaptic_trace();
    lane.set_synaptic_trace(trace)?;
    Ok(())
}

pub(crate) fn release(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-L group".into());
    };
    let mut graph = continuous::graph_for(seed, "LiveOpen")?;
    let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
    let heads = train(&graph, gate, training)?;
    // The intervention knows the revision boundary. It is never used in training.
    graph.release_before_revision = true;
    println!("{}", revision::HEADER);
    let filler = histories().filter(|(id, _)| !(6301..=6312).contains(id));
    for (id, noise) in std::iter::once((6201, Vec::new())).chain(filler) {
        let cells = revision::probe_many(&graph, Some(gate), &heads, groups, &noise, |_, _| {})?;
        for (index, cell) in cells.iter().enumerate() {
            cell.print(seed, id, noise.len(), &format!("Release-{}", index + 1));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn release_is_confined_to_the_revision_branch() -> TokenResult<()> {
        let mut graph = continuous::graph_for(6101, "LiveOpen")?;
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
        let noise = histories().next().unwrap().1;
        let (before, revised) = {
            let mut query = revision::branches(&graph, Some(gate), &writes, &noise)?;
            (query(&[])?, query(&[3, 2])?)
        };
        graph.release_before_revision = true;
        let mut query = revision::branches(&graph, Some(gate), &writes, &noise)?;
        let released = query(&[3, 2])?;
        assert_ne!(released, revised);
        assert_eq!(before, query(&[])?);
        assert_eq!(released, query(&[3, 2])?);
        let mut lane = continuous::prefix_lane(&graph)?;
        for &token in writes.iter().chain(&noise) {
            stream::local_step(&graph, &mut lane, token, Some(gate))?;
        }
        let trace = lane.synaptic_trace().to_vec();
        let cells = lane.outputs().to_vec();
        assert!(lane.write_depression().iter().any(|&v| v > 0.0));
        release_depression(&mut lane)?;
        assert!(lane.write_depression().is_empty());
        assert_eq!(trace, lane.synaptic_trace());
        assert_eq!(cells, lane.outputs());
        for token in [3, 2, VOCABULARY - 1] {
            stream::local_step(&graph, &mut lane, token, Some(gate))?;
        }
        assert_eq!(released, continuous::responses(&graph, &lane)?);
        Ok(())
    }

    #[test]
    fn repetition_preserves_counts_and_keeps_test_sequences_held_out() {
        let training: BTreeSet<_> = (1..=3)
            .flat_map(|rep| diversity::schedule(rep, TRAIN_END * COPY_WIDTH))
            .map(|id| revision::key_noise(id)[..16].to_vec())
            .collect();
        let data: Vec<_> = histories().collect();
        let mut starts = [0; COPY_WIDTH];
        let mut first_blocks = BTreeSet::new();
        assert_eq!(data.len(), 36);
        for triple in data.as_chunks::<3>().0 {
            let first = &triple[0].1[..COPY_WIDTH];
            starts[first[0] - VALUES] += 1;
            assert!(first_blocks.insert(first));
            assert_eq!(triple[1].1[..16], triple[2].1[..16]);
            for ((_, noise), repeats) in triple.iter().zip([1, 4, 16]) {
                assert_eq!(noise.len(), 64);
                assert!(!training.contains(&noise[..16]));
                assert_eq!(&noise[..COPY_WIDTH], first);
                let mut last = None;
                for (i, block) in noise.as_chunks::<COPY_WIDTH>().0.iter().enumerate() {
                    let mut keys = *block;
                    keys.sort();
                    assert_eq!(keys, CYCLES[0]);
                    assert_eq!(last == Some(block), i % repeats != 0);
                    last = Some(block);
                }
            }
        }
        assert_eq!(starts, [3; COPY_WIDTH]);
    }

    #[test]
    fn drift_uses_only_fillers_and_matches_a_direct_trace() -> TokenResult<()> {
        let graph = continuous::graph_for(6101, "LiveOpen")?;
        let rows = queries(&[vec![1, 0, 2, 1]], false);
        let sample = &rows.as_chunks::<COPY_WIDTH>().0[..1];
        let noise = histories().next().unwrap().1;
        for rule in [
            WriteDamping::Off,
            WriteDamping::Half,
            WriteDamping::Agreement,
            WriteDamping::Depression,
        ] {
            let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(rule);
            let mut lane = continuous::prefix_lane(&graph)?;
            for &token in &rows[0][..2 * COPY_WIDTH] {
                stream::local_step(&graph, &mut lane, token, Some(gate))?;
            }
            let mut aged = lane.synaptic_trace().to_vec();
            let mut seen = 0;
            for (m, end) in track(&graph, gate, sample, &noise)?.iter().zip([16, 64]) {
                for &token in &noise[seen..end] {
                    stream::local_step(&graph, &mut lane, token, Some(gate))?;
                    aged.iter_mut().for_each(|s| *s *= SLOW);
                }
                seen = end;
                let drift: f64 = lane
                    .synaptic_trace()
                    .iter()
                    .zip(&aged)
                    .map(|(&s, &a)| (f64::from(s) - f64::from(a)).powi(2))
                    .sum();
                assert_eq!(m.drift_sq, drift);
                assert_eq!(m.edges, 2048);
                assert!(m.raw >= m.effective && m.effective >= m.net && m.net > 0.0);
                assert_eq!(m.depression > 0.0, rule == WriteDamping::Depression);
            }
        }
        Ok(())
    }
}
