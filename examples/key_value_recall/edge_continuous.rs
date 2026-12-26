//! H70-J. Compare resting queries with uninterrupted processing. A live
//! query starts from a copy of the complete state after the marker.
use super::*;

const STRENGTHS: [f32; 4] = [0.125, 0.875, 0.0, 0.0];
pub(super) const FILLERS: [u64; 4] = [2101, 2103, 2107, 2109];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Boundary {
    Rest,
    Live,
    ResetTransmission,
    EraseTrace,
}

pub(super) fn graph_for(seed: u64, arm: &str) -> TokenResult<Graph> {
    use Boundary::*;
    let h = TransmissionDynamics::new(STRENGTHS)?;
    // Only resting queries install new dynamics. Live queries inherit them.
    let (prefix, fresh_query, boundary) = match arm {
        "Open" => (None, None, Rest),
        "Query" => (None, Some(h), Rest),
        "Prefix" => (Some(h), None, Rest),
        "Both" => (Some(h), Some(h), Rest),
        "LiveOpen" => (None, None, Live),
        "Live" => (Some(h), None, Live),
        "LiveInstant" => (Some(h.instantaneous()), None, Live),
        "LiveReset" => (Some(h), None, ResetTransmission),
        "LiveErased" => (Some(h), None, EraseTrace),
        _ => return Err(format!("unknown H70-J arm {arm}").into()),
    };
    let mut graph = Graph::new(seed)?;
    graph.prefix_dynamics = prefix;
    graph.query_dynamics = fresh_query;
    graph.boundary = boundary;
    Ok(graph)
}

pub(super) fn prefix_lane(graph: &Graph) -> TokenResult<IterativeExecution> {
    let mut lane = graph.template.spawn(0)?;
    lane.set_synaptic_read_gate(graph.reads.prefix);
    if let Some(config) = graph.prefix_dynamics {
        lane.set_transmission_dynamics(Some(config))?;
    }
    Ok(lane)
}

pub(super) fn responses(graph: &Graph, source: &IterativeExecution) -> TokenResult<Vec<Vec<f32>>> {
    if graph.boundary == Boundary::Rest {
        return graph.read(source, source.synaptic_trace(), &[], true, 4);
    }
    let mut lane = graph
        .template
        .spawn_from_replay(&source.continuous_replay_point()?)?;
    if graph.boundary == Boundary::ResetTransmission {
        lane.set_transmission_dynamics(lane.transmission_dynamics())?;
    } else if graph.boundary == Boundary::EraseTrace {
        lane.clear_synaptic_trace();
    }
    lane.set_synaptic_trace_read(true);
    lane.set_synaptic_read_gate(graph.reads.query);
    graph.read_keys(lane, 4)
}

pub(crate) fn run(
    seed: u64,
    arm: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    if arm == "LiveErased" {
        return Err("LiveErased is evaluated with the Live head in the Live run".into());
    }
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-J test group".into());
    };
    let mut graph = graph_for(seed, arm)?;
    let write = SynapticWriteGate::new(read::WRITE)?;
    let head = joint::train_lengths(&graph, training, write, joint::LONG)?;
    println!("{}", revision::HEADER);
    // LiveErased keeps cell activity and transmission history and must be
    // evaluated on every real prefix using the very same fitted head.
    for name in [Some(arm), (arm == "Live").then_some("LiveErased")]
        .into_iter()
        .flatten()
    {
        if name == "LiveErased" {
            graph.boundary = Boundary::EraseTrace;
        }
        let probe = |noise: &[usize]| revision::probe(&graph, Some(write), &head, groups, noise);
        let immediate = probe(&[])?;
        for filler in FILLERS {
            let noise = revision::key_noise(filler);
            for &delay in joint::LONG {
                if delay == 0 {
                    immediate.print(seed, filler, delay, name);
                } else {
                    probe(&noise[..delay])?.print(seed, filler, delay, name);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const WRITES: [usize; 8] = [3, 0, 4, 1, 5, 2, 6, 1];

    #[test]
    fn live_forks_equal_direct_continuation_for_every_key() -> TokenResult<()> {
        let write = SynapticWriteGate::new(read::WRITE)?;
        let h = TransmissionDynamics::new(STRENGTHS)?;
        let noise = revision::key_noise(2101);
        let suffix = [3, 2];
        let mut results = BTreeMap::new();
        for arm in ["Live", "LiveOpen", "LiveInstant", "LiveReset", "LiveErased"] {
            let graph = graph_for(881, arm)?;
            let mut query = revision::branches(&graph, Some(write), &WRITES, &noise)?;
            let expected = query(&suffix)?;
            assert_ne!(expected, query(&[3, 1])?, "{arm}");
            assert_eq!(expected, query(&suffix)?);
            for (index, response) in expected.iter().enumerate() {
                // Run the entire stream separately for each key, without
                // replay points, activity resets, or the branch helpers.
                let mut lane = graph.template.spawn(0)?;
                lane.set_transmission_dynamics(match arm {
                    "LiveOpen" => None,
                    "LiveInstant" => Some(h.instantaneous()),
                    _ => Some(h),
                })?;
                for &token in WRITES
                    .iter()
                    .chain(&noise)
                    .chain(&suffix)
                    .chain(&[VOCABULARY - 1])
                {
                    lane.run_gated_trace(&graph.drives[token], SLOW, write)?;
                }
                if arm == "LiveReset" {
                    lane.set_transmission_dynamics(Some(h))?;
                } else if arm == "LiveErased" {
                    lane.clear_synaptic_trace();
                }
                let trace = lane.synaptic_trace().to_vec();
                lane.set_synaptic_trace_read(true);
                let report = lane.run_inference(&graph.drives[VALUES + index])?;
                assert_eq!(report.steps, 4);
                assert_eq!(lane.synaptic_trace(), trace);
                assert_eq!(lane.outputs(), response, "{arm} key {index}");
            }
            results.insert(arm, expected);
        }
        for control in ["LiveReset", "LiveInstant", "LiveErased", "LiveOpen"] {
            assert_ne!(results[control], results["Live"], "{control}");
        }
        Ok(())
    }

    #[test]
    fn boundary_controls_share_the_same_prefix_trace() -> TokenResult<()> {
        let write = SynapticWriteGate::new(read::WRITE)?;
        let noise = revision::key_noise(2103);
        let mut traces = BTreeMap::new();
        for arm in [
            "Open",
            "Query",
            "Prefix",
            "Both",
            "Live",
            "LiveReset",
            "LiveErased",
        ] {
            let graph = graph_for(883, arm)?;
            let mut lane = prefix_lane(&graph)?;
            for &token in WRITES
                .iter()
                .chain(&noise[..16])
                .chain(&[4, 0, VOCABULARY - 1])
            {
                lane.run_gated_trace(&graph.drives[token], SLOW, write)?;
            }
            let trace = lane.synaptic_trace().to_vec();
            let response = responses(&graph, &lane)?;
            assert_eq!(trace, lane.synaptic_trace());
            if matches!(arm, "Open" | "Query" | "Prefix" | "Both") {
                let mut reference = Graph::new(883)?;
                if matches!(arm, "Query" | "Both") {
                    reference.query_dynamics = Some(TransmissionDynamics::new(STRENGTHS)?);
                }
                assert_eq!(response, reference.read(&lane, &trace, &[], true, 4)?);
            }
            traces.insert(arm, trace);
        }
        assert_eq!(traces["Open"], traces["Query"]);
        assert_ne!(traces["Prefix"], traces["Open"]);
        for arm in ["Both", "Live", "LiveReset", "LiveErased"] {
            assert_eq!(traces["Prefix"], traces[arm], "{arm}");
        }
        Ok(())
    }
}
