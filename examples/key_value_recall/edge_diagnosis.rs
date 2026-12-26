//! H70-C: distinguish drift during the filler, a final marker write and
//! readout mismatch. All counterfactual queries start from rest.

use super::*;

const GAPS: [usize; 7] = [0, 1, 4, 16, 64, 256, 1024];
const RESET_AFTER: usize = 512;

fn decay(trace: &mut [f32]) {
    for s in trace {
        *s *= SLOW;
    }
}

/// Fork the marker so that a shorter query cannot affect a longer prefix.
/// The closed control starts at exactly the same post-payload state.
fn sweep(
    graph: &Graph,
    writes: &[usize],
    noise: &[usize],
    mut observe: impl FnMut(usize, &IterativeExecution, &[f32], &[f32]) -> TokenResult<()>,
) -> TokenResult<()> {
    let mut lane = graph.template.spawn(0)?;
    for &token in writes {
        lane.run_intrinsic_trace(&graph.drives[token], SLOW)?;
    }
    let mut closed = lane.synaptic_trace().to_vec();
    decay(&mut closed); // One extra step for the marker at every length.
    let mut seen = 0;
    for gap in GAPS {
        for &token in &noise[seen..gap] {
            if seen == RESET_AFTER {
                lane.reset()?;
            }
            lane.run_intrinsic_trace(&graph.drives[token], SLOW)?;
            decay(&mut closed);
            seen += 1;
        }
        let mut marker = graph
            .template
            .spawn_from_replay(&lane.continuous_replay_point()?)?;
        marker.run_intrinsic_trace(&graph.drives[VOCABULARY - 1], SLOW)?;
        observe(gap, &marker, lane.synaptic_trace(), &closed)?;
    }
    Ok(())
}

fn matched_heads(graph: &Graph, training: &[Vec<usize>]) -> TokenResult<BTreeMap<usize, Head>> {
    let noise = filler(*GAPS.last().unwrap(), 701);
    let mut features = BTreeMap::<usize, Vec<Vec<f32>>>::new();
    let (groups, []) = training.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 training prefix".into());
    };
    for group in groups {
        sweep(
            graph,
            &group[0][..2 * COPY_WIDTH],
            &noise,
            |gap, lane, _, _| {
                features.entry(gap).or_default().extend(graph.read(
                    lane,
                    lane.synaptic_trace(),
                    &[],
                    true,
                    4,
                )?);
                Ok(())
            },
        )?;
    }
    let targets: Vec<_> = training.iter().map(|row| row[FIRST_TARGET + 1]).collect();
    features
        .into_iter()
        .map(|(gap, rows)| Ok((gap, Head::fit(&rows, &targets)?)))
        .collect()
}

#[derive(Default)]
struct Observations {
    // One trace per prefix, four separate responses per trace.
    traces: Vec<Vec<f32>>,
    responses: Vec<Vec<f32>>,
}

impl Observations {
    fn record(
        &mut self,
        graph: &Graph,
        lane: &IterativeExecution,
        trace: Vec<f32>,
    ) -> TokenResult<()> {
        self.responses
            .extend(graph.read(lane, &trace, &[], true, 4)?);
        self.traces.push(trace);
        Ok(())
    }

    fn diagnostics(&self, closed: &Self, pairs: &[(usize, usize)]) -> [f64; 5] {
        let mut energy = 0.0;
        let mut drift = 0.0;
        let mut saturated = 0;
        let mut trace_diff = 0.0;
        let mut response_diff = 0.0;
        for (trace, reference) in self.traces.iter().zip(&closed.traces) {
            for &value in trace {
                energy += f64::from(value).powi(2);
                saturated += usize::from(value.abs() == 0.9);
            }
            drift += distance_squared(trace, reference);
        }
        for &(a, b) in pairs {
            trace_diff +=
                distance_squared(&self.traces[a / COPY_WIDTH], &self.traces[b / COPY_WIDTH]);
            response_diff += distance_squared(&self.responses[a], &self.responses[b]);
        }
        let edges = self.traces[0].len();
        let samples = (self.traces.len() * edges) as f64;
        [
            (energy / samples).sqrt(),
            (drift / samples).sqrt(),
            (trace_diff / (pairs.len() * edges) as f64).sqrt(),
            (response_diff / (pairs.len() * self.responses[0].len()) as f64).sqrt(),
            saturated as f64 / samples,
        ]
    }
}

fn distance_squared(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum()
}

#[derive(Default)]
struct Conditions {
    intrinsic: Observations,
    closed: Observations,
    before_marker: Observations,
}

pub(crate) fn run(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let graph = Graph::new(seed)?;
    let original = stream::local_head(&graph, training, None)?;
    let matched = matched_heads(&graph, training)?;
    let pairs = addresses::h70::write_pairs(test);
    let lane = graph.template.spawn(0)?;
    let zero = vec![0.0; lane.edges().len()];
    let silent = graph.read(&lane, &[], &[], true, 4)?;
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 test prefix".into());
    };
    let erased = Observations {
        traces: vec![zero; groups.len()],
        responses: silent.into_iter().cycle().take(test.len()).collect(),
    };
    println!(
        "seed\tfiller_seed\tdelay\tarm\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\ttrace_rms\tdrift_rms\tpair_trace_rms\tpair_response_rms\tsaturated_fraction"
    );
    for filler_seed in [901, 907] {
        let noise = filler(*GAPS.last().unwrap(), filler_seed);
        let mut by_gap = BTreeMap::<usize, Conditions>::new();
        for group in groups {
            sweep(
                &graph,
                &group[0][..2 * COPY_WIDTH],
                &noise,
                |gap, lane, before, closed| {
                    let obs = by_gap.entry(gap).or_default();
                    obs.intrinsic
                        .record(&graph, lane, lane.synaptic_trace().to_vec())?;
                    obs.closed.record(&graph, lane, closed.to_vec())?;
                    let mut marker_closed = before.to_vec();
                    decay(&mut marker_closed);
                    obs.before_marker.record(&graph, lane, marker_closed)
                },
            )?;
        }
        for (gap, obs) in by_gap {
            for (arm, data, head) in [
                ("Intrinsic", &obs.intrinsic, &original),
                ("Erased", &erased, &original),
                ("DecayOnly", &obs.closed, &original),
                ("BeforeMarker", &obs.before_marker, &original),
                ("Matched", &obs.intrinsic, &matched[&gap]),
                ("MatchedErased", &erased, &matched[&gap]),
            ] {
                assert_eq!(data.responses.len(), test.len());
                let hits: Vec<_> = data
                    .responses
                    .iter()
                    .zip(test)
                    .map(|(response, row)| head.predict(response) == row[FIRST_TARGET + 1])
                    .collect();
                let correct = hits.iter().filter(|&&hit| hit).count();
                let (query_correct, query_pairs) = contrastive_pairs(test, &hits);
                let write_correct = pairs.iter().filter(|&&(a, b)| hits[a] && hits[b]).count();
                let [rms, drift, trace, response, saturated] =
                    data.diagnostics(&obs.closed, &pairs);
                println!(
                    "{seed}\t{filler_seed}\t{gap}\t{arm}\t{correct}\t{}\t{query_correct}\t{query_pairs}\t{write_correct}\t{}\t{rms:.12e}\t{drift:.12e}\t{trace:.12e}\t{response:.12e}\t{saturated:.12e}",
                    hits.len(),
                    pairs.len()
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
    fn forks_match_independent_prefixes_and_decay_has_one_marker_step() -> TokenResult<()> {
        let graph = Graph::new(801)?;
        let writes = [5, 0, 3, 1, 4, 1, 6, 2];
        let noise = filler(1024, 901);
        let mut direct = graph.template.spawn(0)?;
        for &token in &writes {
            direct.run_intrinsic_trace(&graph.drives[token], SLOW)?;
        }
        let initial = direct.continuous_replay_point()?;
        let mut expected = direct.synaptic_trace().to_vec();
        let mut seen = 0;
        decay(&mut expected);
        sweep(&graph, &writes, &noise, |gap, lane, before, closed| {
            for _ in seen..gap {
                decay(&mut expected);
            }
            seen = gap;
            assert_eq!(closed, expected);
            direct.restore_continuous_replay_point(&initial)?;
            for (i, &token) in noise[..gap].iter().enumerate() {
                if i == 512 {
                    direct.reset()?;
                }
                direct.run_intrinsic_trace(&graph.drives[token], SLOW)?;
            }
            assert_eq!(before, direct.synaptic_trace());
            direct.run_intrinsic_trace(&graph.drives[VOCABULARY - 1], SLOW)?;
            assert_eq!(lane.synaptic_trace(), direct.synaptic_trace());
            Ok(())
        })
    }

    #[test]
    fn pair_metrics_use_only_the_changed_query_and_its_own_prefix() {
        let mut data = Observations {
            traces: vec![vec![0.0, 0.0], vec![0.5, -0.5]],
            responses: vec![vec![3.0]; 2 * COPY_WIDTH],
        };
        data.responses[COPY_WIDTH + 1][0] = 5.0;
        let [rms, drift, trace, response, saturated] =
            data.diagnostics(&data, &[(1, COPY_WIDTH + 1)]);
        assert_eq!(rms, 0.125_f64.sqrt());
        assert_eq!([drift, trace, response, saturated], [0.0, 0.5, 2.0, 0.0]);
    }
}
