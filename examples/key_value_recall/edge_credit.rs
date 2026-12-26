//! H70-O. Redistribute the post-clip release within each target and sign.
use super::SplitMix64;

#[derive(Clone, Copy, Debug)]
pub(super) struct Edge {
    pub(super) target: usize,
    pub(super) base: f32,
    pub(super) full: f32,
    pub(super) reference: f32,
    pub(super) score: f64,
}

impl Edge {
    fn group(self) -> usize {
        2 * self.target + usize::from(self.full > self.base)
    }

    fn distance(self, trace: f32) -> f64 {
        (f64::from(trace) - f64::from(self.base)).abs()
    }

    fn shifted(self, delta: f64) -> f32 {
        (f64::from(self.reference) + delta).clamp(
            f64::from(self.base.min(self.full)),
            f64::from(self.base.max(self.full)),
        ) as f32
    }
}

pub(super) fn score(y: f64, z: f64, term: f64) -> f64 {
    (y - z.clamp(-1.0, 1.0)).abs() - (y - (z - term).clamp(-1.0, 1.0)).abs()
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Allocation {
    /// Credit, Reverse, RandomA, RandomB.
    pub(super) traces: [Vec<f32>; 4],
    pub(super) pairs: usize,
    pub(super) budget: f64,
    pub(super) moved: f64,
    pub(super) advantage: f64,
    pub(super) max_error: f64,
}

#[derive(Default)]
struct Group {
    candidates: Vec<(usize, f64)>,
    reference: f64,
    actual: [f64; 4],
}

fn grouped(edges: &[Edge], targets: usize) -> (Vec<Group>, f64) {
    let mut groups: Vec<_> = (0..2 * targets).map(|_| Group::default()).collect();
    let mut budget = 0.0;
    for (i, &edge) in edges.iter().enumerate() {
        let group = &mut groups[edge.group()];
        let w = edge.distance(edge.full);
        let a = edge.distance(edge.reference);
        budget += a;
        group.reference += a;
        let room = a.min(w - a);
        if room > 0.0 {
            group.candidates.push((i, room));
        }
    }

    for group in &mut groups {
        group
            .candidates
            .sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    }
    (groups, budget)
}

fn active_pairs<'a>(
    group: &'a Group,
    edges: &'a [Edge],
) -> impl Iterator<Item = (usize, usize, f64)> + 'a {
    group
        .candidates
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|&[(i, _), (j, delta)]| {
            (edges[i].score != edges[j].score).then_some((i, j, delta))
        })
}

pub(super) fn distribute(edges: &[Edge], targets: usize, seed: u64) -> Allocation {
    let (mut groups, budget) = grouped(edges, targets);
    let mut result = Allocation {
        traces: std::array::from_fn(|_| edges.iter().map(|edge| edge.reference).collect()),
        budget,
        ..Default::default()
    };
    // Visit targets in order, negative before positive. Random orientation
    // depends on the sorted pair order, independently of score ranking.
    let mut rng = SplitMix64::new(seed);
    for group in &groups {
        for (i, j, delta) in active_pairs(group, edges) {
            let (left, right) = (edges[i], edges[j]);
            let shift = if left.full > left.base { delta } else { -delta };
            let credit = if left.score > right.score {
                shift
            } else {
                -shift
            };
            let random = if rng.next_u64() & 1 == 0 {
                shift
            } else {
                -shift
            };
            for (trace, offset) in result
                .traces
                .iter_mut()
                .zip([credit, -credit, random, -random])
            {
                trace[i] = left.shifted(offset);
                trace[j] = right.shifted(-offset);
            }
            result.pairs += 1;
            result.moved += delta;
            result.advantage += 2.0 * delta * (left.score - right.score).abs();
        }
    }

    // Measure after f32 conversion, including unpaired and saturated edges
    // in the same summation order as the reference.
    for (i, &edge) in edges.iter().enumerate() {
        let group = &mut groups[edge.group()];
        for (sum, trace) in group.actual.iter_mut().zip(&result.traces) {
            *sum += edge.distance(trace[i]);
        }
    }
    for group in groups {
        for sum in group.actual {
            result.max_error = result.max_error.max((sum - group.reference).abs());
        }
    }
    result
}

pub(super) struct Isolated {
    pub(super) traces: [[Vec<f32>; 2]; 2],
    pub(super) delta: f64,
    pub(super) gaps: [f64; 2],
    pub(super) max_error: f64,
}

/// Choose without using the target answer. The comparison pair must share
/// the same target neuron, sign and feasible displacement as the top pair.
pub(super) fn isolate(edges: &[Edge], targets: usize, seed: u64) -> Option<Isolated> {
    let (groups, _) = grouped(edges, targets);
    let mut best = None;
    let mut gap = 0.0;
    for group in &groups {
        if active_pairs(group, edges).nth(1).is_none() {
            continue;
        }
        for (i, j, room) in active_pairs(group, edges) {
            let diff = (edges[i].score - edges[j].score).abs();
            if diff > gap {
                best = Some((group, (i, j, room)));
                gap = diff;
            }
        }
    }
    let (group, top) = best?;
    let others: Vec<_> = active_pairs(group, edges)
        .filter(|p| p.0 != top.0)
        .collect();
    let other = others[(SplitMix64::new(seed).next_u64() % others.len() as u64) as usize];
    let delta = top.2.min(other.2);
    let mut max_error = 0.0_f64;
    let traces = [top, other].map(|(i, j, _)| {
        let (left, right) = (edges[i], edges[j]);
        let sign = if (left.score > right.score) == (left.full > left.base) {
            1.0
        } else {
            -1.0
        };
        [sign, -sign].map(|direction| {
            let mut trace: Vec<_> = edges.iter().map(|e| e.reference).collect();
            trace[i] = left.shifted(direction * delta);
            trace[j] = right.shifted(-direction * delta);
            let diff = left.distance(trace[i]) + right.distance(trace[j])
                - left.distance(left.reference)
                - right.distance(right.reference);
            max_error = max_error.max(diff.abs());
            trace
        })
    });
    Some(Isolated {
        traces,
        delta,
        gaps: [gap, (edges[other.0].score - edges[other.1].score).abs()],
        max_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(target: usize, base: f32, full: f32, reference: f32, score: f64) -> Edge {
        Edge {
            target,
            base,
            full,
            reference,
            score,
        }
    }

    #[test]
    fn isolated_pair_has_a_disjoint_control_with_equal_sign_target_and_step() {
        let edges = [
            edge(0, 0.5, -0.5, 0.0, 0.4),
            edge(0, 0.5, -0.5, 0.0, -0.3),
            edge(0, 0.5, -0.5, 0.25, 0.2),
            edge(0, 0.5, -0.5, 0.25, 0.1),
            // A larger gap without an eligible control, once by sign and once by target.
            edge(0, -0.5, 0.5, 0.0, 1.0),
            edge(0, -0.5, 0.5, 0.0, -1.0),
            edge(1, 0.5, -0.5, 0.0, 1.0),
            edge(1, 0.5, -0.5, 0.0, -1.0),
        ];
        let a = isolate(&edges, 2, 7).unwrap();
        assert_eq!(a.delta, 0.25);
        assert_eq!(a.gaps, [0.7, 0.1]);
        assert_eq!(a.max_error, 0.0);
        assert_eq!(a.traces[0][0], [-0.25, 0.25, 0.25, 0.25, 0., 0., 0., 0.]);
        assert_eq!(a.traces[0][1], [0.25, -0.25, 0.25, 0.25, 0., 0., 0., 0.]);
        assert_eq!(a.traces[1][0], [0., 0., 0., 0.5, 0., 0., 0., 0.]);
        assert_eq!(a.traces[1][1], [0., 0., 0.5, 0., 0., 0., 0., 0.]);
        assert!(isolate(&edges[2..], 2, 7).is_none());
    }

    #[test]
    fn remove_the_term_before_clipping_the_projection() {
        assert_eq!(score(0.25, 2.0, 1.5), 0.5);
        assert_eq!(score(-0.25, -2.0, -1.5), 0.5);
        assert_eq!(score(0.0, 2.0, 0.75), 0.0);
        assert_eq!(score(0.25, 0.25, 0.5), -0.5);
    }

    #[test]
    fn transfers_preserve_each_target_and_direction_and_match_movement() {
        let edges = [
            edge(0, -0.25, 0.5, 0.125, 0.25),
            edge(1, 0.0, 0.5, 0.25, 0.75),
            edge(0, 0.25, -0.5, 0.0, 0.25),
            edge(0, 0.0, 0.5, 0.125, 1.25),
            edge(0, -0.125, -0.875, -0.5, -0.25),
        ];
        let result = distribute(&edges, 2, 881);
        assert_eq!(result, distribute(&edges, 2, 881));
        assert_eq!(result.pairs, 2);
        assert_eq!(result.budget, 1.375);
        assert_eq!(result.moved, 0.375);
        assert_eq!(result.advantage, 0.5);
        assert_eq!(result.max_error, 0.0);
        let [credit, reverse, a, b] = &result.traces;
        assert_eq!(credit, &[0.0, 0.25, -0.25, 0.25, -0.25]);
        assert_eq!(reverse, &[0.25, 0.25, 0.25, 0.0, -0.75]);
        for trace in &result.traces {
            let mut distance = 0.0;
            for (i, &e) in edges.iter().enumerate() {
                assert!((e.base.min(e.full)..=e.base.max(e.full)).contains(&trace[i]));
                assert_eq!(a[i] + b[i], 2.0 * e.reference);
                distance += (f64::from(trace[i]) - f64::from(e.reference)).abs();
            }
            assert_eq!(distance, 2.0 * result.moved);
        }
        let mut rng = SplitMix64::new(881);
        for (i, j) in [(4, 2), (0, 3)] {
            let first = rng.next_u64() & 1 == 0;
            assert_eq!(edges[i].distance(a[i]) > edges[i].distance(b[i]), first);
            assert_eq!(edges[j].distance(a[j]) > edges[j].distance(b[j]), !first);
        }
    }

    #[test]
    fn room_then_index_breaks_ties_and_skips_saturated_edges() {
        assert_eq!(distribute(&[], 0, 7), Allocation::default());
        let edges = [
            edge(0, 0.0, 0.75, 0.125, -1.0),
            edge(0, 0.0, 0.75, 0.375, 0.5),
            edge(0, 0.0, 0.75, 0.25, 0.5),
            edge(0, 0.0, 0.75, 0.25, 1.0),
            edge(0, 0.0, 0.75, 0.125, -1.0),
            edge(0, 0.0, 0.9, -0.0, 0.5),
            edge(0, 0.0, 0.9, 0.9, -1.0),
            edge(0, -0.9, -0.9, -0.9, 1.0),
        ];
        // Pair (1, 2) ties on score. Pair (3, 0) moves. Index 4 is alone.
        let result = distribute(&edges, 1, 7);
        assert_eq!(result.pairs, 1);
        assert_eq!(result.moved, 0.125);
        assert_eq!(result.budget, 1.125 + f64::from(0.9_f32));
        assert_eq!(result.traces[0][3], 0.375);
        assert_eq!(result.traces[0][0], 0.0);
        for trace in &result.traces {
            assert!(trace.iter().all(|x| (-0.9..=0.9).contains(x)));
            for i in [1, 2, 4, 5, 6, 7] {
                assert_eq!(trace[i].to_bits(), edges[i].reference.to_bits());
            }
        }
    }

    #[test]
    fn rounding_is_measured_after_the_f64_transfer_per_group() {
        // Smaller than half an f32 step on both sides of 0.5.
        let tiny = 2.0_f32.powi(-27);
        let edges = [
            edge(0, 0.0, 0.75, 0.5, 1.0),
            edge(0, 0.0, 2.0 * tiny, tiny, 0.0),
            edge(0, 0.0, -0.75, -0.5, 1.0),
            edge(0, 0.0, -2.0 * tiny, -tiny, 0.0),
        ];
        let result = distribute(&edges, 1, 42);
        assert_eq!(result.pairs, 2);
        assert_eq!(result.moved, 2.0 * f64::from(tiny));
        assert_eq!(result.budget, 1.0 + result.moved);
        assert_eq!(result.max_error, f64::from(tiny));
    }
}
