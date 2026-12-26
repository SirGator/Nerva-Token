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

/// Compare each pre-revision response with the same query on zero trace.
/// The erased response depends on the graph, dynamics and key only.
fn signal(graph: &Graph, validation: &[Vec<usize>]) -> TokenResult<(usize, usize, f64)> {
    let (groups, []) = validation.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-I validation group".into());
    };
    let empty = graph.template.spawn(0)?;
    let baseline = graph.read(&empty, &[], &[], true, 4)?;
    let write = Some(SynapticWriteGate::new(read::WRITE)?);
    let noises = joint::VALIDATION_NOISE.map(revision::key_noise);
    let mut equal = 0;
    let mut squared = 0.0;
    let mut count = 0;
    for (number, group) in groups.iter().enumerate() {
        let noise = &noises[number % COPY_WIDTH];
        let mut branch = revision::branches(graph, write, &group[0][..2 * COPY_WIDTH], noise)?;
        for (row, erased) in branch(&[])?.iter().zip(&baseline) {
            equal += usize::from(row == erased);
            for (&x, &y) in row.iter().zip(erased) {
                squared += (f64::from(x) - f64::from(y)).powi(2);
                count += 1;
            }
        }
    }
    if count == 0 || !squared.is_finite() {
        return Err("missing or nonfinite H70-I activation differences".into());
    }
    Ok((validation.len(), equal, (squared / count as f64).sqrt()))
}

pub(crate) fn controls(
    seed: u64,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<()> {
    let write = SynapticWriteGate::new(read::WRITE)?;
    let ablations = [
        [0.125, 0.0, 0.0, 0.0],
        [0.0, 0.875, 0.0, 0.0],
        [0.125, 0.875, 0.0, 0.0],
    ];
    let thresholds = [
        0.0,
        1.0 / 1024.0,
        1.0 / 256.0,
        1.0 / 64.0,
        1.0 / 16.0,
        0.125,
        0.25,
        0.5,
    ];
    for strengths in ablations
        .into_iter()
        .chain(thresholds.map(|f| [0.0, 0.0, 0.0, f]))
    {
        let graph = graph_for(seed, "H", &strengths)?;
        let nll = joint::score_graph(&graph, write, training, validation, joint::LONG)?;
        let (queries, equal, rms) = signal(&graph, validation)?;
        let [c, d, e, f] = strengths;
        println!("{seed}\t{c}\t{d}\t{e}\t{f}\t{nll}\t{queries}\t{equal}\t{rms}");
    }
    Ok(())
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
