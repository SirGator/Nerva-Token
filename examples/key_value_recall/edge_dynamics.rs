//! H70-I. Only query lanes get an intervention. The shared write rule and
//! replay boundary remain exactly the open-read controls from H70-H.
use super::*;

const FILLERS: [u64; 4] = [1901, 1903, 1907, 1909];
const PREVIOUS: [f32; 5] = [6.0, 8.0, 4.0, 6.0, 0.0];

fn graph_for(seed: u64, arm: &str, strengths: &[f32]) -> TokenResult<Graph> {
    let mut graph = Graph::new(seed)?;
    match (arm, strengths) {
        ("A", []) => {}
        ("B", []) => graph.reads.query = Some(SynapticReadGate::new(PREVIOUS)?),
        ("C" | "D" | "E" | "F", []) => {
            let mut single = [0.0; 4];
            single[(arm.as_bytes()[0] - b'C') as usize] = 0.5;
            graph.query_dynamics = Some(TransmissionDynamics::new(single)?);
        }
        ("G" | "H" | "Instant", [c, d, e, f]) => {
            let dynamics = TransmissionDynamics::new([*c, *d, *e, *f])?;
            graph.query_dynamics = Some(match arm {
                "G" => TransmissionDynamics::new(
                    dynamics
                        .coefficients()
                        .map(|x| if x > 0.0 { 0.5 } else { 0.0 }),
                )?,
                "Instant" => dynamics.instantaneous(),
                _ => dynamics,
            });
        }
        _ => {
            return Err(
                "expected A to F without strengths or G, H, Instant with four strengths".into(),
            );
        }
    }
    Ok(graph)
}

pub(crate) fn loss(
    seed: u64,
    arm: &str,
    strengths: &[f32],
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    let graph = graph_for(seed, arm, strengths)?;
    joint::score_graph(
        &graph,
        SynapticWriteGate::new(read::WRITE)?,
        training,
        validation,
        joint::LONG,
    )
}

pub(crate) fn run(
    seed: u64,
    arm: &str,
    strengths: &[f32],
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let graph = graph_for(seed, arm, strengths)?;
    println!("{}", revision::HEADER);
    read::evaluate_arm(&graph, seed, &FILLERS, arm, training, test)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_query_dynamics_change_and_singles_match_search() -> TokenResult<()> {
        let tokens = [3, 0, 4, 1, 5, 2, 6, 1, 6, 5, 4, 3, 7];
        let write = Some(SynapticWriteGate::new(read::WRITE)?);
        let reference = graph_for(881, "A", &[])?;
        let stored = stream::local_prefix(&reference, &tokens, None, write)?;
        let trace = stored.synaptic_trace();
        let open = reference.read(&stored, trace, &[], true, 4)?;
        let mut responses = BTreeMap::new();
        for arm in ["A", "B", "C", "D", "E", "F", "G", "H", "Instant"] {
            let params: &[f32] = match arm {
                "G" | "H" | "Instant" => &[0.25, 0.75, 0.25, 0.0],
                _ => &[],
            };
            let graph = graph_for(881, arm, params)?;
            assert!(graph.reads.prefix.is_none());
            assert_eq!(graph.reads.query.is_some(), arm == "B");
            let lane = stream::local_prefix(&graph, &tokens, None, write)?;
            assert_eq!(lane.synaptic_trace(), trace);
            assert!(lane.transmission_dynamics().is_none());
            let mut query = revision::branches(&graph, write, &tokens[..8], &tokens[8..12])?;
            let result = query(&[])?;
            assert_eq!(result, graph.read(&lane, trace, &[], true, 4)?);
            let _ = query(&[3, 1])?;
            assert_eq!(result, query(&[])?);
            if arm != "A" {
                assert_ne!(result, open, "{arm}");
            }
            if let Some(axis) = "CDEF".find(arm) {
                let mut strengths = [0.0; 4];
                strengths[axis] = 0.5;
                let candidate = graph_for(881, "H", &strengths)?;
                assert_eq!(candidate.query_dynamics, graph.query_dynamics);
            }
            responses.insert(arm, result);
        }
        assert_ne!(responses["H"], responses["G"]);
        assert_ne!(responses["H"], responses["Instant"]);
        Ok(())
    }

    #[test]
    fn reject_invalid_interventions() {
        for (arm, parameters) in [
            ("A", &[0.5; 4][..]),
            ("H", &[0.5; 3][..]),
            ("G", &[f32::NAN; 4][..]),
            ("Instant", &[1.1; 4][..]),
            ("Erased", &[][..]),
        ] {
            assert!(graph_for(881, arm, parameters).is_err());
        }
    }

    #[test]
    fn balanced_fillers_are_distinct_at_each_positive_delay() {
        for length in [16, 64] {
            let fillers = FILLERS.map(|seed| revision::key_noise(seed)[..length].to_vec());
            for (i, tokens) in fillers.iter().enumerate() {
                assert!(!fillers[..i].contains(tokens));
                for key in VALUES..VALUES + COPY_WIDTH {
                    assert_eq!(
                        tokens.iter().filter(|&&t| t == key).count(),
                        length / COPY_WIDTH
                    );
                }
            }
        }
    }
}
