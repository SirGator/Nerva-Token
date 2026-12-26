//! H70-N. Predict each target from its active incoming edges before the
//! next drive. The predictor carries one coefficient per edge across steps.
use super::*;
use nerva_token::WriteDamping;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Shadow,
    Predict,
    Uniform,
    Zero,
}

#[derive(Clone, Default)]
pub(super) struct History(Vec<f64>);

impl History {
    pub(super) fn cleared(&self) -> Self {
        Self(vec![0.0; self.0.len()])
    }

    pub(super) fn distance_sq(&self, other: &Self) -> f64 {
        assert_eq!(self.0.len(), other.0.len());
        self.0
            .iter()
            .zip(&other.0)
            .map(|(a, b)| (a - b).powi(2))
            .sum()
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct Observation {
    pub(super) expected: Vec<f64>,
    pub(super) actual: Vec<f64>,
    pub(super) weights: Vec<f64>,
}

impl Observation {
    fn errors<'a>(&'a self, prediction: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
        assert_eq!(prediction.len(), self.actual.len());
        self.actual
            .iter()
            .zip(prediction)
            .map(|(y, p)| (y - p).abs() / 2.0)
    }

    pub(super) fn error(&self, prediction: &[f64]) -> f64 {
        self.errors(prediction).sum::<f64>() / self.actual.len().max(1) as f64
    }

    pub(super) fn extra(&self, prediction: &[f64]) -> f64 {
        self.errors(prediction)
            .zip(&self.weights)
            .map(|(g, w)| g * w)
            .sum()
    }

    pub(super) fn gain(&self, prediction: &[f64]) -> f64 {
        let weight = self.weights.iter().sum::<f64>();
        if weight > 0.0 {
            self.extra(prediction) / weight
        } else {
            0.0
        }
    }
}

fn bounded(value: f32) -> f64 {
    f64::from(value.clamp(-1.0, 1.0))
}

pub(super) fn step(
    graph: &Graph,
    lane: &mut IterativeExecution,
    history: &mut History,
    token: usize,
    mode: Mode,
) -> TokenResult<Observation> {
    step_observed(graph, lane, history, token, mode, None)
}

/// H70-O. Record the three bounded trace endpoints and the contribution
/// of the predictor *before* it learns from the current target.
pub(super) fn credit_step(
    graph: &Graph,
    lane: &mut IterativeExecution,
    history: &mut History,
    token: usize,
    seed: u64,
) -> TokenResult<credit::Allocation> {
    let edges = recorded_step(graph, lane, history, token)?;
    Ok(credit::distribute(&edges, lane.edges().rows(), seed))
}

pub(super) fn recorded_step(
    graph: &Graph,
    lane: &mut IterativeExecution,
    history: &mut History,
    token: usize,
) -> TokenResult<Vec<credit::Edge>> {
    let mut edges = Vec::with_capacity(lane.edges().len());
    step_observed(graph, lane, history, token, Mode::Predict, Some(&mut edges))?;
    Ok(edges)
}

fn step_observed(
    graph: &Graph,
    lane: &mut IterativeExecution,
    history: &mut History,
    token: usize,
    mode: Mode,
    mut record: Option<&mut Vec<credit::Edge>>,
) -> TokenResult<Observation> {
    let drive = graph.drives.get(token).ok_or("invalid H70-N token")?;
    let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
    let edges = lane.edges();
    let rows = edges.rows();
    if !history.0.is_empty() && history.0.len() != edges.len() {
        return Err("H70-N history does not match the edge count".into());
    }
    history.0.resize(edges.len(), 0.0);
    let mut x = vec![0.0; edges.len()];
    let mut z = vec![0.0; rows];
    let mut energy = vec![0.0; rows];
    if lane.config().persistent_state {
        for (i, coefficient) in history.0.iter().enumerate() {
            if lane.gates()[i] > 0.0 && edges.channels()[i].carries_amplitude() {
                let j = edges.targets()[i] as usize;
                x[i] = bounded(lane.outputs()[edges.sources()[i] as usize]);
                z[j] += coefficient * x[i];
                energy[j] += x[i] * x[i];
            }
        }
    }
    let expected = z.iter().map(|p| p.clamp(-1.0, 1.0)).collect();
    let mut writes = Vec::with_capacity(edges.len());
    lane.run_gated_trace_observed(drive, SLOW, gate, |i, old, u, v0| {
        debug_assert_eq!(i, writes.len());
        writes.push((old, v0, u));
    })?;
    let actual = lane.outputs().iter().copied().map(bounded).collect();
    let mut weights = vec![0.0; rows];
    for (&target, &(_, v0, u)) in lane.edges().targets().iter().zip(&writes) {
        weights[target as usize] += (f64::from(u) - f64::from(v0)).abs();
    }
    let observation = Observation {
        expected,
        actual,
        weights,
    };
    if mode != Mode::Shadow {
        let uniform = (mode == Mode::Uniform).then(|| observation.gain(&observation.expected));
        let mut trace = Vec::with_capacity(writes.len());
        for (i, (&target, (old, v0, u))) in lane.edges().targets().iter().zip(writes).enumerate() {
            let j = target as usize;
            let delta = f64::from(u) - f64::from(v0);
            let p = if mode == Mode::Zero {
                0.0
            } else {
                observation.expected[j]
            };
            let g = uniform.unwrap_or_else(|| (observation.actual[j] - p).abs() / 2.0);
            let v = f64::from(v0) + delta * g;
            let reference = update(old, SLOW, v as f32);
            if let Some(records) = record.as_mut() {
                records.push(credit::Edge {
                    target: j,
                    base: lane.synaptic_trace()[i],
                    full: update(old, SLOW, u),
                    reference,
                    score: credit::score(observation.actual[j], z[j], history.0[i] * x[i]),
                });
            }
            trace.push(reference);
        }
        lane.set_synaptic_trace(trace)?;
    }
    // Fit against the raw projection, even if its bounded prediction saturated.
    for (i, coefficient) in history.0.iter_mut().enumerate() {
        let j = lane.edges().targets()[i] as usize;
        *coefficient += x[i] * (observation.actual[j] - z[j]) / (0.01 + energy[j]);
    }
    Ok(observation)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_bits(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        assert!(
            left.iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn credit_observes_pre_update_terms_and_preserves_predict() -> TokenResult<()> {
        let graph = continuous::graph_for(9101, "LiveOpen")?;
        let mut lane = continuous::prefix_lane(&graph)?;
        let mut history = History::default();
        for token in [3, 0, 4, 1, 5, 2, 6, 0]
            .into_iter()
            .chain(revision::key_noise(9201))
            .chain([3])
        {
            step(&graph, &mut lane, &mut history, token, Mode::Predict)?;
        }
        let mut control = graph
            .template
            .spawn_from_replay(&lane.continuous_replay_point()?)?;
        let prior = history.clone();
        let mut direct = prior.clone();
        let mut terms = Vec::new();
        let mut z = vec![0.0; lane.edges().rows()];
        for (i, &source) in lane.edges().sources().iter().enumerate() {
            let term = if lane.gates()[i] > 0.0 && lane.edges().channels()[i].carries_amplitude() {
                bounded(lane.outputs()[source as usize]) * prior.0[i]
            } else {
                0.0
            };
            terms.push(term);
            z[lane.edges().targets()[i] as usize] += term;
        }
        let obs = step(&graph, &mut control, &mut direct, 2, Mode::Predict)?;
        let mut captured = vec![];
        step_observed(
            &graph,
            &mut lane,
            &mut history,
            2,
            Mode::Predict,
            Some(&mut captured),
        )?;
        assert_eq!(direct.0, history.0);
        assert_ne!(prior.0, history.0);
        assert_same_bits(lane.outputs(), control.outputs());
        assert_same_bits(lane.synaptic_trace(), control.synaptic_trace());
        assert_same_bits(lane.write_depression(), control.write_depression());
        assert_eq!(captured.len(), terms.len());
        for (i, e) in captured.into_iter().enumerate() {
            let y = obs.actual[e.target];
            assert_eq!(
                e.score,
                (y - obs.expected[e.target]).abs()
                    - (y - (z[e.target] - terms[i]).clamp(-1.0, 1.0)).abs()
            );
            assert_eq!(e.reference, control.synaptic_trace()[i]);
            assert!((e.base.min(e.full)..=e.base.max(e.full)).contains(&e.reference));
        }
        Ok(())
    }

    #[test]
    fn swapped_forecasts_use_the_observed_targets_and_weights() {
        let mut sample = Observation {
            expected: vec![1.0, 1.0],
            actual: vec![-1.0, 1.0],
            weights: vec![3.0, 1.0],
        };
        assert_eq!(sample.error(&sample.expected), 0.5);
        assert_eq!(sample.extra(&sample.expected), 3.0);
        assert_eq!(sample.gain(&sample.expected), 0.75);
        assert_eq!(sample.gain(&[-1.0, -1.0]), 0.25);
        sample.weights.fill(0.0);
        assert_eq!(sample.gain(&sample.expected), 0.0);
    }

    #[test]
    fn shadow_matches_depression_and_forecasts_before_the_next_input() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let mut lane = graph.template.spawn(0)?;
        let mut direct = graph.template.spawn(0)?;
        let mut history = History::default();
        let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
        for token in [3, 0, 4, 1, 5, 2, 6, 1] {
            let obs = step(&graph, &mut lane, &mut history, token, Mode::Shadow)?;
            direct.run_gated_trace(&graph.drives[token], SLOW, gate)?;
            assert_same_bits(lane.outputs(), direct.outputs());
            assert_same_bits(lane.synaptic_trace(), direct.synaptic_trace());
            assert_same_bits(lane.write_depression(), direct.write_depression());
            assert!(
                obs.expected
                    .iter()
                    .chain(&obs.actual)
                    .all(|p| p.abs() <= 1.0)
            );
        }
        let a = step(&graph, &mut lane, &mut history.clone(), 0, Mode::Predict)?;
        let b = step(&graph, &mut direct, &mut history, 6, Mode::Predict)?;
        assert_ne!(a.actual, b.actual);
        assert!(a.expected.iter().any(|&p| p != 0.0));
        assert_eq!(a.expected, b.expected);
        direct.reset()?;
        let c = step(&graph, &mut direct, &mut history, 6, Mode::Shadow)?;
        assert!(c.expected.iter().all(|&p| p == 0.0));
        Ok(())
    }

    #[test]
    fn normalized_update_contracts_the_unclipped_residual() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let mut lane = graph.template.spawn(0)?;
        let mut history = History::default();
        step(&graph, &mut lane, &mut history, 3, Mode::Shadow)?;
        let x: Vec<_> = lane
            .edges()
            .sources()
            .iter()
            .map(|&i| bounded(lane.outputs()[i as usize]))
            .collect();
        let edge = (0..x.len())
            .max_by(|&i, &k| x[i].abs().total_cmp(&x[k].abs()))
            .unwrap();
        assert!(x[edge].abs() > 0.0);
        let j = lane.edges().targets()[edge] as usize;
        history.0[edge] = 2.0 / x[edge];
        let z = history.0[edge] * x[edge];
        let obs = step(&graph, &mut lane, &mut history, 0, Mode::Shadow)?;
        assert_eq!(obs.expected[j], 1.0);
        let mut energy = 0.0;
        let mut after = 0.0;
        for (i, &target) in lane.edges().targets().iter().enumerate() {
            if target as usize == j {
                energy += x[i] * x[i];
                after += history.0[i] * x[i];
            }
        }
        let residual = (obs.actual[j] - z) * 0.01 / (0.01 + energy);
        assert!((obs.actual[j] - after - residual).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn controls_only_change_release_and_uniform_matches_the_preclip_budget() -> TokenResult<()> {
        let graph = Graph::new(883)?;
        let mut lane = graph.template.spawn(0)?;
        let mut history = History::default();
        for token in [3, 0, 4, 1, 5, 2] {
            step(&graph, &mut lane, &mut history, token, Mode::Shadow)?;
        }
        let point = lane.continuous_replay_point()?;
        let fork = |mode| -> TokenResult<_> {
            let mut fork = graph.template.spawn_from_replay(&point)?;
            let mut h = history.clone();
            let obs = step(&graph, &mut fork, &mut h, 6, mode)?;
            Ok((fork, h.0, obs))
        };
        let (predict, b, obs) = fork(Mode::Predict)?;
        let (uniform, b_uniform, u) = fork(Mode::Uniform)?;
        let (zero, b_zero, z) = fork(Mode::Zero)?;
        assert_eq!(b, b_uniform);
        assert_eq!(b, b_zero);
        assert_eq!(obs, u);
        assert_eq!(obs, z);
        assert_ne!(predict.synaptic_trace(), uniform.synaptic_trace());
        assert_ne!(predict.synaptic_trace(), zero.synaptic_trace());
        let mean = obs.gain(&obs.expected);
        let (mut local, mut global) = (0.0, 0.0);
        let targets = lane.edges().targets().to_vec();
        let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
        lane.run_gated_trace_observed(&graph.drives[6], SLOW, gate, |i, old, raw, base| {
            let j = targets[i] as usize;
            let g = (obs.actual[j] - obs.expected[j]).abs() / 2.0;
            let delta = f64::from(raw) - f64::from(base);
            local += delta.abs() * g;
            global += delta.abs() * mean;
            for (arm, gain) in [
                (&predict, g),
                (&uniform, mean),
                (&zero, obs.actual[j].abs() / 2.0),
            ] {
                let v = f64::from(base) + delta * gain;
                assert_eq!(arm.synaptic_trace()[i], update(old, SLOW, v as f32));
            }
        })?;
        assert!(local > 0.0);
        assert!((local - global).abs() < 1e-12 * local);
        assert!((local - obs.extra(&obs.expected)).abs() < 1e-12 * local);
        for arm in [predict, uniform, zero] {
            assert_same_bits(lane.outputs(), arm.outputs());
            assert_same_bits(lane.write_depression(), arm.write_depression());
        }
        Ok(())
    }
}
