//! H70-G. Fit on continuous prefixes and isolated retrieval together.
//! Switching phases independently is a diagnostic intervention only.
use super::*;

const WRITE: [f32; 4] = [-0.5, 12.0, 9.0, 8.0];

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
    )
}

pub(crate) fn run(
    seed: u64,
    fillers: [u64; 2],
    gate: SynapticReadGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-G test group".into());
    };
    let write = SynapticWriteGate::new(WRITE)?;
    let mut graph = Graph::new(seed)?;
    println!("{}", revision::HEADER);
    for (arm, reads) in arms(gate)? {
        graph.reads = reads;
        let head = joint::train_lengths(&graph, training, write, joint::LONG)?;
        let immediate = revision::probe(&graph, Some(write), &head, groups, &[])?;
        let erased = (arm == "Adaptive")
            .then(|| revision::erased(&graph, &head, groups))
            .transpose()?;
        for filler in fillers {
            let noise = revision::key_noise(filler);
            for &delay in joint::LONG {
                if delay == 0 {
                    immediate.print(seed, filler, delay, arm);
                } else {
                    revision::probe(&graph, Some(write), &head, groups, &noise[..delay])?
                        .print(seed, filler, delay, arm);
                }
                if let Some(control) = &erased {
                    control.print(seed, filler, delay, "Erased");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
