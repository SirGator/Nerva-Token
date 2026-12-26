//! H70-M. Local pattern adaptation on the same writes as H70-L.
use super::*;
use nerva_token::WriteDamping;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Shadow,
    Pattern,
    Matched,
}

/// Clone this together with the lane at each experimental fork.
#[derive(Clone, Default)]
pub(super) struct History(Vec<EdgeHistory>);

#[derive(Clone, Default)]
struct EdgeHistory {
    a_pre: f64,
    a_post: f64,
    b: f64,
    r: f64,
}

impl EdgeHistory {
    /// Return direction novelty and the two refractory gates, all evaluated
    /// against the state before this write.
    fn advance(&mut self, pre: f32, post: f32, raw: f64) -> (f64, f64, f64, [f64; 3]) {
        let x = f64::from(pre.clamp(-1.0, 1.0));
        let y = f64::from(post.clamp(-1.0, 1.0));
        let norm = (x * x + y * y).sqrt();
        let (x, y) = if norm == 0.0 {
            (0.0, 0.0)
        } else {
            (x / norm, y / norm)
        };
        let q = raw.abs() / (0.01 + raw.abs());
        let n = (((x - self.a_pre).powi(2) + (y - self.a_post).powi(2)) / 4.0).min(1.0);
        let g = (1.0 - self.r) * n;
        let g_q = (1.0 - self.r) * (q - self.b).powi(2);
        // Expand the squared mismatch using the reference before adaptation.
        let parts = [
            (x * x + y * y) / 4.0,
            (self.a_pre.powi(2) + self.a_post.powi(2)) / 4.0,
            -(self.a_pre * x + self.a_post * y) / 2.0,
        ];
        let rate = q / 4.0;
        self.a_pre = (1.0 - rate) * self.a_pre + rate * x;
        self.a_post = (1.0 - rate) * self.a_post + rate * y;
        self.b = (1.0 - rate) * self.b + rate * q;
        self.r = (self.r + (1.0 - self.r) * q) / 2.0;
        (n, g_q, g, parts)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Scores {
    pub(super) raw: f64,
    pub(super) base: f64,
    pub(super) amount: f64,
    pub(super) direction: f64,
    pub(super) no_refractory: f64,
    pub(super) pattern: f64,
    pub(super) released: f64,
    pub(super) geometry: [f64; 3],
}

pub(super) fn step(
    graph: &Graph,
    lane: &mut IterativeExecution,
    history: &mut History,
    token: usize,
    mode: Mode,
) -> TokenResult<Scores> {
    let drive = graph.drives.get(token).ok_or("invalid H70-M token")?;
    let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
    let count = lane.edges().len();
    if !history.0.is_empty() && history.0.len() != count {
        return Err("H70-M history does not match the edge count".into());
    }
    let previous = if lane.config().persistent_state {
        lane.outputs().to_vec()
    } else {
        vec![0.0; lane.outputs().len()]
    };
    let mut writes = Vec::with_capacity(count);
    lane.run_gated_trace_observed(drive, SLOW, gate, |i, old, u, v0| {
        debug_assert_eq!(i, writes.len());
        writes.push((old, u, v0));
    })?;
    history.0.resize_with(count, EdgeHistory::default);

    // Keep diagnostics and release weights in f64. Return only the final
    // additive write to the runtime's f32 retention and clipping arithmetic.
    let coupled = |(old, u, v0): (f32, f32, f32), g: f64| {
        let v = f64::from(v0) + (f64::from(u) - f64::from(v0)) * g;
        update(old, SLOW, v as f32)
    };
    let mut scores = Scores::default();
    let mut weight = 0.0;
    let mut trace = Vec::new();
    if mode != Mode::Shadow {
        trace.reserve_exact(count);
    }
    for (i, write @ (_, u, v0)) in writes.iter().copied().enumerate() {
        let pre = previous[lane.edges().sources()[i] as usize];
        let post = lane.outputs()[lane.edges().targets()[i] as usize];
        let (u, v0) = (f64::from(u), f64::from(v0));
        let (n, g_q, g, parts) = history.0[i].advance(pre, post, u);
        for (total, term) in scores.geometry.iter_mut().zip(parts) {
            *total += u.abs() * term;
        }
        let w = (u - v0).abs();
        weight += w;
        scores.raw += u.abs();
        scores.base += v0.abs();
        scores.direction += u.abs() * n;
        scores.amount += w * g_q;
        scores.no_refractory += w * n;
        scores.released += w * g;
        if mode == Mode::Pattern {
            trace.push(coupled(write, g));
        }
    }
    if scores.raw > 0.0 {
        scores.direction /= scores.raw;
        for total in &mut scores.geometry {
            *total /= scores.raw;
        }
    }
    if weight > 0.0 {
        scores.amount /= weight;
        scores.no_refractory /= weight;
        scores.pattern = scores.released / weight;
    }
    // Only this control distributes the same pre-clip L1 budget globally.
    if mode == Mode::Matched {
        trace.extend(
            writes
                .into_iter()
                .map(|write| coupled(write, scores.pattern)),
        );
    }
    if mode != Mode::Shadow {
        lane.set_synaptic_trace(trace)?;
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversal_after_adaptation_changes_direction_at_fixed_amount() {
        let mut edge = EdgeHistory::default();
        assert_eq!(edge.advance(0.0, 0.0, 0.0), (0.0, 0.0, 0.0, [0.0; 3]));
        for _ in 0..128 {
            edge.advance(0.6, 0.8, 0.04);
        }
        let (same, amount, familiar, _) = edge.clone().advance(0.6, 0.8, 0.04);
        let (opposite, equal_amount, novel, _) = edge.advance(-0.6, -0.8, 0.04);
        assert_eq!(amount, equal_amount);
        assert!(same < 1e-12 && familiar < 1e-12);
        assert!(opposite > 0.999 && novel > 0.5 && novel < opposite);
        assert_eq!(
            edge.clone().advance(1.0, -0.5, 0.04),
            edge.advance(7.0, -0.5, 0.04)
        );
    }

    fn assert_same_bits(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        assert!(
            left.iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn shadow_preserves_the_runtime_and_scores_stay_bounded() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let mut direct = graph.template.spawn(0)?;
        let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
        for mode in [Mode::Shadow, Mode::Pattern, Mode::Matched] {
            let mut lane = graph.template.spawn(0)?;
            let mut history = History::default();
            for (i, token) in [3, 0, 4, 1, 5, 2, 6, 1, 7]
                .repeat(3)
                .into_iter()
                .enumerate()
            {
                let s = step(&graph, &mut lane, &mut history, token, mode)?;
                if mode == Mode::Shadow {
                    direct.run_gated_trace(&graph.drives[token], SLOW, gate)?;
                    assert_same_bits(lane.outputs(), direct.outputs());
                    assert_same_bits(lane.synaptic_trace(), direct.synaptic_trace());
                    assert_same_bits(lane.write_depression(), direct.write_depression());
                }
                if i == 0 {
                    assert_eq!(s, Scores::default());
                }
                assert!(s.base >= 0.0 && s.base + s.released <= s.raw + 1e-12);
                assert!(s.released >= 0.0 && s.pattern <= s.no_refractory);
                assert!((s.geometry.iter().sum::<f64>() - s.direction).abs() < 1e-12);
                for value in [s.amount, s.direction, s.no_refractory, s.pattern] {
                    assert!((0.0..=1.0).contains(&value));
                }
                assert!(
                    history
                        .0
                        .iter()
                        .all(|e| e.a_pre.hypot(e.a_post) <= 1.0 + 1e-12
                            && (0.0..=1.0).contains(&e.b)
                            && (0.0..=0.5).contains(&e.r))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn matched_releases_the_same_budget_on_a_shared_prefix() -> TokenResult<()> {
        let graph = Graph::new(883)?;
        let mut lane = graph.template.spawn(0)?;
        let mut history = History::default();
        for token in [3, 0, 4, 1, 5, 2] {
            step(&graph, &mut lane, &mut history, token, Mode::Shadow)?;
        }
        let point = lane.continuous_replay_point()?;
        let mut pattern = graph.template.spawn_from_replay(&point)?;
        let mut matched = graph.template.spawn_from_replay(&point)?;
        let p = step(&graph, &mut pattern, &mut history.clone(), 6, Mode::Pattern)?;
        let m = step(&graph, &mut matched, &mut history.clone(), 6, Mode::Matched)?;
        assert_eq!(p, m);
        assert!(p.released > 0.0);
        let gate = SynapticWriteGate::new(read::WRITE)?.with_damping(WriteDamping::Depression);
        let mut budget = 0.0;
        lane.run_gated_trace_observed(&graph.drives[6], SLOW, gate, |i, s, u, v| {
            let delta = (f64::from(u) - f64::from(v)) * m.pattern;
            budget += delta.abs();
            assert_eq!(
                matched.synaptic_trace()[i],
                update(s, SLOW, (f64::from(v) + delta) as f32)
            );
        })?;
        assert!((budget - p.released).abs() <= 1e-12 * budget);
        assert_ne!(matched.synaptic_trace(), pattern.synaptic_trace());
        for coupled in [&pattern, &matched] {
            assert_same_bits(lane.outputs(), coupled.outputs());
            assert_same_bits(lane.write_depression(), coupled.write_depression());
            // This prefix has no clipping. Only f32 rounding separates
            // the measured trace differences from the pre-clip budget.
            let mut l1 = 0.0;
            for (&s, &base) in coupled.synaptic_trace().iter().zip(lane.synaptic_trace()) {
                assert!(s.abs() < 0.9 && base.abs() < 0.9);
                l1 += (f64::from(s) - f64::from(base)).abs();
            }
            assert!((l1 - budget).abs() <= 1e-5 * p.raw);
        }
        Ok(())
    }

    #[test]
    fn equal_drives_ignore_token_roles_and_absolute_time() -> TokenResult<()> {
        let mut graph = Graph::new(881)?;
        graph.drives[0] = graph.drives[3].clone();
        let mut first = graph.template.spawn(0)?;
        let mut later = graph.template.spawn(0)?;
        later.run_inference(&graph.drives[1])?;
        later.reset()?;
        assert_ne!(first.state().time(), later.state().time());
        let (mut a, mut b) = (History::default(), History::default());
        for (one, other) in [(0, 3), (2, 2), (3, 0), (0, 3), (6, 6)] {
            assert_eq!(
                step(&graph, &mut first, &mut a, one, Mode::Pattern)?,
                step(&graph, &mut later, &mut b, other, Mode::Pattern)?
            );
            assert_same_bits(first.synaptic_trace(), later.synaptic_trace());
        }
        Ok(())
    }
}
