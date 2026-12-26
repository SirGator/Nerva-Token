//! H70-N follow-up. Change only the predictor history, leaving the full lane intact.
use super::*;
use novelty::Counts;
use prediction::{History, Mode};
use surprise::{METRICS, Scores, normal};

struct Probe {
    same: [Scores; 3],
    changed: [Scores; 3],
    before: f64,
    after: f64,
}

fn probe(
    graph: &Graph,
    [k, l, m, _, v, w, z]: [usize; 7],
    late: bool,
    noise: &[usize],
) -> TokenResult<Probe> {
    let mut lane = continuous::prefix_lane(graph)?;
    let mut saved = History::default();
    let prefix = if late {
        [l, w, k, v, m, z]
    } else {
        [k, v, l, w, m, z]
    };
    for token in prefix {
        prediction::step(graph, &mut lane, &mut saved, token, Mode::Shadow)?;
    }
    let mut reset = saved.cleared();
    let before = saved.distance_sq(&reset);
    let mut ongoing = saved.clone();
    let mut alternate = graph
        .template
        .spawn_from_replay(&lane.continuous_replay_point()?)?;
    for &token in noise {
        let a = prediction::step(graph, &mut lane, &mut ongoing, token, Mode::Shadow)?;
        let b = prediction::step(graph, &mut alternate, &mut reset, token, Mode::Shadow)?;
        // Both predictors see exactly the same activity sequence.
        assert_eq!(a.actual, b.actual);
        assert_eq!(a.weights, b.weights);
    }
    let after = ongoing.distance_sq(&reset);
    assert!(after <= before + 1e-10);
    // Compare using the *same* lane after the fillers for all three forecasts.
    let point = lane.continuous_replay_point()?;
    let mut test = |mut history: History| -> TokenResult<_> {
        lane.restore_continuous_replay_point(&point)?;
        prediction::step(graph, &mut lane, &mut history, k, Mode::Shadow)?;
        let fork = lane.continuous_replay_point()?;
        let same = prediction::step(graph, &mut lane, &mut history.clone(), v, Mode::Shadow)?;
        lane.restore_continuous_replay_point(&fork)?;
        let change = prediction::step(graph, &mut lane, &mut history, w, Mode::Shadow)?;
        Ok([same, change])
    };
    let trials = [test(ongoing)?, test(saved)?, test(reset)?];
    for other in &trials[1..] {
        for (reference, arm) in trials[0].iter().zip(other) {
            assert_eq!(reference.actual, arm.actual);
            assert_eq!(reference.weights, arm.weights);
        }
    }
    Ok(Probe {
        same: std::array::from_fn(|i| normal(&trials[i][0])),
        changed: std::array::from_fn(|i| normal(&trials[i][1])),
        before,
        after,
    })
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let graph = continuous::graph_for(seed, "LiveOpen")?;
    println!(
        "seed\tfiller_seed\tdelay\tcomparison\tscore\ttrials\twins\tties\tleft_sum\tright_sum"
    );
    for (id, noise) in correction::prediction_histories() {
        for position in ["First", "Second"] {
            let mut rows = BTreeMap::new();
            for perm in novelty::permutations() {
                rows.insert(perm, probe(&graph, perm, position == "Second", &noise)?);
            }
            for (arm, prefix) in ["", "Restore", "Reset"].into_iter().enumerate() {
                let mut counts = [Counts::default(); 4];
                for (&[k, l, m, p, v, w, z], same) in &rows {
                    let change = &rows[&[k, l, m, p, w, v, z]];
                    for (i, c) in counts[..3].iter_mut().enumerate() {
                        c.observe(change.changed[arm][i], same.same[arm][i]);
                    }
                    // Each prefix appears exactly once, independent of the final response.
                    let end = [same.after, same.before, 0.0][arm];
                    counts[3].observe(end, same.before);
                }
                for (metric, c) in METRICS.into_iter().chain(["Retention"]).zip(counts) {
                    println!(
                        "{seed}\t{id}\t{}\t{prefix}{position}\t{metric}\t{}\t{}\t{}\t{}\t{}",
                        noise.len(),
                        c.trials,
                        c.wins,
                        c.ties,
                        c.left_sum,
                        c.right_sum
                    );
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
    fn restoring_before_any_filler_is_identity() -> TokenResult<()> {
        let graph = continuous::graph_for(8101, "LiveOpen")?;
        for late in [false, true] {
            let p = probe(&graph, [3, 4, 5, 6, 0, 1, 2], late, &[])?;
            assert_eq!(p.same[0], p.same[1]);
            assert_eq!(p.changed[0], p.changed[1]);
            assert_eq!(p.before, p.after);
            let q = probe(&graph, [3, 4, 5, 6, 0, 1, 2], late, &[3, 5, 6, 4])?;
            assert_eq!(q.before, p.before);
            assert!(q.after > 0.0 && q.after < q.before);
            assert_ne!(q.same[0], q.same[1]);
        }
        Ok(())
    }
}
