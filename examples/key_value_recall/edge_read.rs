//! H70-G and H70-H. Fit on continuous prefixes and isolated retrieval together.
//! Switching phases independently is a diagnostic intervention only.
use super::*;

pub(super) const WRITE: [f32; 4] = [-0.5, 12.0, 9.0, 8.0];
// Only for the post-selection diagnostics. The search takes its own parameters.
const SELECTED: [f32; 5] = [6.0, -12.0, 16.0, 0.0, 0.0];

#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub(super) struct Gates {
    pub(super) prefix: Option<SynapticReadGate>,
    pub(super) query: Option<SynapticReadGate>,
}

impl Gates {
    fn both(gate: SynapticReadGate) -> Self {
        Self {
            prefix: Some(gate),
            query: Some(gate),
        }
    }
}

fn arms(gate: SynapticReadGate) -> TokenResult<[(&'static str, Gates); 7]> {
    let [bias, _, _, magnitude, _] = gate.coefficients();
    let scalar = SynapticReadGate::new([bias, 0.0, 0.0, 0.0, 0.0])?;
    let trace = SynapticReadGate::new([bias, 0.0, 0.0, magnitude, 0.0])?;
    Ok([
        ("OpenRead", Gates::default()),
        ("Scalar", Gates::both(scalar)),
        ("TraceOnly", Gates::both(trace)),
        ("Adaptive", Gates::both(gate)),
        (
            "QueryOnly",
            Gates {
                prefix: None,
                query: Some(gate),
            },
        ),
        (
            "StaticQuery",
            Gates {
                prefix: None,
                query: Some(trace),
            },
        ),
        (
            "PrefixOnly",
            Gates {
                prefix: Some(gate),
                query: None,
            },
        ),
    ])
}

fn multigraph_arms(gate: SynapticReadGate) -> TokenResult<[(&'static str, Gates); 4]> {
    let [bias, _, _, magnitude, _] = gate.coefficients();
    let trace = SynapticReadGate::new([bias, 0.0, 0.0, magnitude, 0.0])?;
    Ok([
        ("OpenRead", Gates::default()),
        ("Pair", Gates::both(SynapticReadGate::new(SELECTED)?)),
        ("Static", Gates::both(trace)),
        ("Multi", Gates::both(gate)),
    ])
}

pub(crate) fn fit_loss(
    gate: SynapticReadGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    joint::validation_loss(
        SynapticWriteGate::new(WRITE)?,
        training,
        validation,
        joint::LONG,
        Gates::both(gate),
        &joint::FIT_SEEDS,
    )
}

/// One graph's contribution to the same validation objective as H70-G.
pub(crate) fn graph_loss(
    seed: u64,
    gate: Option<SynapticReadGate>,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    joint::validation_loss(
        SynapticWriteGate::new(WRITE)?,
        training,
        validation,
        joint::LONG,
        gate.map(Gates::both).unwrap_or_default(),
        &[seed],
    )
}

/// Hold every validation input and the original selection objective fixed.
/// Only the graph seed changes, with a matching readout per condition.
pub(crate) fn validate_graph(
    seed: u64,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<()> {
    let read = SynapticReadGate::new(SELECTED)?;
    let loss = |gate| graph_loss(seed, gate, training, validation);
    let scalar = SynapticReadGate::new([SELECTED[0], 0.0, 0.0, 0.0, 0.0])?;
    let open = loss(None)?;
    let constant = loss(Some(scalar))?;
    let adaptive = loss(Some(read))?;
    println!("{seed}\t{open}\t{constant}\t{adaptive}");
    Ok(())
}

pub(crate) fn run(
    seed: u64,
    fillers: [u64; 2],
    gate: SynapticReadGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    multigraph: bool,
) -> TokenResult<()> {
    let mut graph = Graph::new(seed)?;
    println!("{}", revision::HEADER);
    let configurations: &[_] = if multigraph {
        &multigraph_arms(gate)?
    } else {
        &arms(gate)?
    };
    for &(arm, reads) in configurations {
        graph.reads = reads;
        evaluate_arm(&graph, seed, &fillers, arm, training, test)?;
    }
    Ok(())
}

pub(super) fn evaluate_arm(
    graph: &Graph,
    seed: u64,
    fillers: &[u64],
    arm: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 test group".into());
    };
    let write = SynapticWriteGate::new(WRITE)?;
    let head = joint::train_lengths(graph, training, write, joint::LONG)?;
    let immediate = revision::probe(graph, Some(write), &head, groups, &[])?;
    let erased = matches!(arm, "Adaptive" | "Multi" | "H")
        .then(|| revision::erased(graph, &head, groups))
        .transpose()?;
    for &filler in fillers {
        let noise = revision::key_noise(filler);
        for &delay in joint::LONG {
            if delay == 0 {
                immediate.print(seed, filler, delay, arm);
            } else {
                revision::probe(graph, Some(write), &head, groups, &noise[..delay])?
                    .print(seed, filler, delay, arm);
            }
            if let Some(control) = &erased {
                control.print(seed, filler, delay, "Erased");
            }
        }
    }
    Ok(())
}

/// Exploratory check of the fitted QueryOnly rule, before any revision.
/// Count a threshold crossing only on the same edge and internal step,
/// with a nonzero trace and nonzero delivery for both keys.
pub(crate) fn activity(seeds: &[u64], test: &[Vec<usize>]) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-G test group".into());
    };
    if seeds.is_empty() {
        return Err("expected at least one H70-G graph seed".into());
    }
    let write = SynapticWriteGate::new(WRITE)?;
    let read = SynapticReadGate::new(SELECTED)?;
    println!("seed\tfiller_seed\tstep\tdeliveries\tbelow_half\tcomparable_edges\tswitching_edges");
    for &seed in seeds {
        let mut graph = Graph::new(seed)?;
        graph.reads.query = Some(read);
        for filler in [941, 947] {
            let noise = revision::key_noise(filler);
            let mut counts = [[0_u64; 4]; 3];
            for group in groups {
                let mut tokens = group[0][..2 * COPY_WIDTH].to_vec();
                tokens.extend_from_slice(&noise);
                tokens.push(VOCABULARY - 1);
                let prefix = stream::local_prefix(&graph, &tokens, None, Some(write))?;
                let trace = prefix.synaptic_trace();
                let expected = graph.read(&prefix, trace, &[], true, 4)?;
                let mut observations = vec![[[0_u8; 2]; 3]; trace.len()];
                for (i, response) in expected.iter().enumerate() {
                    let mut lane = graph.template.spawn(0)?;
                    lane.set_synaptic_trace(trace.to_vec())?;
                    lane.set_synaptic_trace_read(true);
                    lane.set_synaptic_read_gate(Some(read));
                    lane.set_halting(HaltingConfig::fixed(4))?;
                    let report = lane.run(&graph.drives[VALUES + i])?;
                    assert_eq!(&report.outputs, response);
                    assert_eq!(report.steps, 4);
                    assert!(report.step_reports[0].delivered.iter().all(|&a| a == 0.0));
                    let edges = lane.edges();
                    for (step, pair) in report.step_reports.windows(2).enumerate() {
                        for (e, &a) in pair[1].delivered.iter().enumerate() {
                            if a == 0.0 || trace[e] == 0.0 {
                                continue;
                            }
                            let magnitude =
                                |row: u32| f64::from(pair[0].outputs[row as usize].abs().min(1.0));
                            let x = magnitude(edges.sources()[e]);
                            let y = magnitude(edges.targets()[e]);
                            // Real-valued threshold evaluated on the observed FP32 activities.
                            let below = 12.0 * x > 6.0 + 16.0 * y;
                            observations[e][step][below as usize] += 1;
                        }
                    }
                }
                for edge in observations {
                    for (row, [high, low]) in counts.iter_mut().zip(edge) {
                        row[0] += u64::from(high + low);
                        row[1] += u64::from(low);
                        row[2] += u64::from(high + low >= 2);
                        row[3] += u64::from(high > 0 && low > 0);
                    }
                }
            }
            for (step, [sent, low, comparable, switching]) in counts.into_iter().enumerate() {
                println!(
                    "{seed}\t{filler}\t{}\t{sent}\t{low}\t{comparable}\t{switching}",
                    step + 2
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
    fn multigraph_controls_match_the_original_read_interventions() -> TokenResult<()> {
        let gate = SynapticReadGate::new([-2.0, 1.0, -4.0, 9.0, 8.0])?;
        let prior = BTreeMap::from(arms(SynapticReadGate::new(SELECTED)?)?);
        let current = BTreeMap::from(arms(gate)?);
        let multi = BTreeMap::from(multigraph_arms(gate)?);
        assert_eq!(multi["OpenRead"], prior["OpenRead"]);
        assert_eq!(multi["Pair"], prior["Adaptive"]);
        assert_eq!(multi["Static"], current["TraceOnly"]);
        assert_eq!(multi["Multi"], current["Adaptive"]);
        assert_ne!(multi["Multi"], multi["Pair"]);
        Ok(())
    }

    #[test]
    fn separate_graph_losses_reproduce_the_two_graph_objective() -> TokenResult<()> {
        let training = queries(&[vec![0, 1, 2, 0], vec![1, 1, 2, 0]], false);
        let validation = queries(&[vec![2, 0, 1, 2], vec![2, 0, 0, 2]], false);
        let gate = SynapticReadGate::new(SELECTED)?;
        let [a, b] = joint::FIT_SEEDS;
        let loss = |seed, read| graph_loss(seed, read, &training, &validation);
        let mean = (loss(a, Some(gate))? + loss(b, Some(gate))?) / 2.0;
        assert_eq!(mean, fit_loss(gate, &training, &validation)?);
        // A bias of 64 yields exactly 1 in the runtime's FP32 logistic.
        let open = SynapticReadGate::new([64.0, 0.0, 0.0, 0.0, 0.0])?;
        assert_eq!(loss(a, None)?, loss(a, Some(open))?);
        Ok(())
    }

    #[test]
    fn query_interventions_leave_the_prefix_unchanged() -> TokenResult<()> {
        let mut graph = Graph::new(881)?;
        let read = SynapticReadGate::new([1.0, -12.0, 16.0, -2.0, 4.0])?;
        let write = Some(SynapticWriteGate::new(WRITE)?);
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let filler = [3, 5, 6, 4];
        let suffix = [4, 2];
        let mut results = BTreeMap::new();
        for (arm, gates) in arms(read)? {
            graph.reads = gates;
            let mut query = revision::branches(&graph, write, &writes, &filler)?;
            let response = query(&suffix)?;
            assert_ne!(response, query(&[])?);
            assert_eq!(response, query(&suffix)?);

            // Independent, uninterrupted prefix through the same marker.
            let mut lane = graph.template.spawn(0)?;
            lane.set_synaptic_read_gate(gates.prefix);
            for token in writes
                .into_iter()
                .chain(filler)
                .chain(suffix)
                .chain([VOCABULARY - 1])
            {
                stream::local_step(&graph, &mut lane, token, write)?;
            }
            let trace = lane.synaptic_trace();
            assert_eq!(response, graph.read(&lane, trace, &[], true, 4)?);
            results.insert(arm, (trace.to_vec(), response));
        }
        for arm in ["QueryOnly", "StaticQuery"] {
            assert_eq!(results[arm].0, results["OpenRead"].0);
            assert_ne!(results[arm].1, results["OpenRead"].1);
        }
        assert_ne!(results["QueryOnly"].1, results["StaticQuery"].1);
        assert_ne!(results["Adaptive"].0, results["OpenRead"].0);
        assert_eq!(results["Adaptive"].0, results["PrefixOnly"].0);
        assert_ne!(results["Adaptive"].1, results["PrefixOnly"].1);
        Ok(())
    }
}
