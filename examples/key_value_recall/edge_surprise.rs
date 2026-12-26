//! H70-N. Intervene on forecasts while holding realized activity and write history fixed.
use super::*;
use novelty::Counts;
use prediction::{History, Mode, Observation};

pub(super) const METRICS: [&str; 3] = ["Error", "Gain", "Extra"];
pub(super) type Scores = [f64; METRICS.len()];
type Comparison = (Scores, Scores);

fn score(obs: &Observation, prediction: &[f64]) -> Scores {
    [
        obs.error(prediction),
        obs.gain(prediction),
        obs.extra(prediction),
    ]
}

pub(super) fn normal(obs: &Observation) -> Scores {
    score(obs, &obs.expected)
}

fn paired(change: &Observation, same: &Observation) -> [Comparison; 3] {
    let zero = vec![0.0; same.actual.len()];
    let fixed = |p: &[f64]| {
        let c = score(change, p);
        let b = score(same, p);
        std::array::from_fn(|i| (c[i] + b[i]) / 2.0)
    };
    [
        (normal(change), normal(same)),
        (score(change, &zero), score(same, &zero)),
        // Left and right each see BOTH realized activities and weights.
        (fixed(&change.expected), fixed(&same.expected)),
    ]
}

struct Probe {
    key: Observation,
    same: Observation,
    change: Observation,
    fresh: Observation,
    distractor: Observation,
}

fn probe(
    graph: &Graph,
    [k, l, m, p, v, w, z]: [usize; 7],
    late: bool,
    noise: &[usize],
    repetitions: usize,
) -> TokenResult<Probe> {
    let mut lane = continuous::prefix_lane(graph)?;
    let mut history = History::default();
    let prefix = if late {
        [l, w, k, v, m, z]
    } else {
        [k, v, l, w, m, z]
    };
    for &token in prefix.repeat(repetitions).iter().chain(noise) {
        prediction::step(graph, &mut lane, &mut history, token, Mode::Shadow)?;
    }
    let fork = lane.continuous_replay_point()?;
    let mut unbound = history.clone();
    prediction::step(graph, &mut lane, &mut unbound, p, Mode::Shadow)?;
    let fresh = prediction::step(graph, &mut lane, &mut unbound, v, Mode::Shadow)?;
    lane.restore_continuous_replay_point(&fork)?;
    let key = prediction::step(graph, &mut lane, &mut history, k, Mode::Shadow)?;
    let point = lane.continuous_replay_point()?;
    let mut end = |token| {
        lane.restore_continuous_replay_point(&point)?;
        prediction::step(graph, &mut lane, &mut history.clone(), token, Mode::Shadow)
    };
    Ok(Probe {
        key,
        same: end(v)?,
        change: end(w)?,
        fresh,
        distractor: end(l)?,
    })
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let graph = continuous::graph_for(seed, "LiveOpen")?;
    println!(
        "seed\tfiller_seed\tdelay\tcomparison\tscore\ttrials\twins\tties\tleft_sum\tright_sum"
    );
    let conditions = correction::prediction_histories()
        .map(|(id, noise)| (id, noise, 1))
        .chain([(8401, vec![], 16)]);
    for (id, noise, repetitions) in conditions {
        let delay = noise.len() + (repetitions - 1) * 6;
        let mut rows = BTreeMap::new();
        for perm in novelty::permutations() {
            rows.insert(
                perm,
                [
                    probe(&graph, perm, false, &noise, repetitions)?,
                    probe(&graph, perm, true, &noise, repetitions)?,
                ],
            );
        }
        let mut counts = BTreeMap::new();
        for (&[k, l, m, p, v, w, z], same) in &rows {
            // Exchanging v and w maps a change branch to the same final (k,v).
            let changed = &rows[&[k, l, m, p, w, v, z]];
            let fresh = &rows[&[p, l, m, k, v, w, z]][0].fresh;
            let [first, zero_first, swap_first] = paired(&changed[0].change, &same[0].same);
            let [second, zero_second, swap_second] = paired(&changed[1].change, &same[1].same);
            for (name, (left, right)) in [
                ("Key", (normal(&changed[0].key), normal(&same[0].key))),
                ("First", first),
                ("Second", second),
                ("ZeroFirst", zero_first),
                ("ZeroSecond", zero_second),
                ("SwapFirst", swap_first),
                ("SwapSecond", swap_second),
                ("New", (normal(fresh), first.1)),
                ("Distractor", (first.0, normal(&changed[0].distractor))),
            ] {
                for (i, metric) in METRICS.into_iter().enumerate() {
                    counts
                        .entry((name, metric))
                        .or_insert_with(Counts::default)
                        .observe(left[i], right[i]);
                }
            }
        }
        for ((name, metric), c) in counts {
            println!(
                "{seed}\t{id}\t{delay}\t{name}\t{metric}\t{}\t{}\t{}\t{}\t{}",
                c.trials, c.wins, c.ties, c.left_sum, c.right_sum
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn only_predictions_vary_between_swap_sides() {
        let mut c = Observation {
            actual: vec![1.0, 0.0],
            expected: vec![-1.0, 1.0],
            weights: vec![1.0, 0.0],
        };
        let b = Observation {
            actual: vec![0.0, 1.0],
            expected: vec![1.0, 1.0],
            weights: vec![0.0, 2.0],
        };
        let [_, _, (left, right)] = paired(&c, &b);
        assert_eq!((left[1], right[1]), (0.5, 0.0));
        c.expected.clone_from(&b.expected);
        let [_, _, (left, right)] = paired(&c, &b);
        assert_eq!(left, right);
    }

    #[test]
    fn replay_matches_swapped_histories_in_both_positions() -> TokenResult<()> {
        let graph = continuous::graph_for(8101, "LiveOpen")?;
        for (late, block) in [(false, [3, 1, 4, 0, 5, 2]), (true, [4, 0, 3, 1, 5, 2])] {
            let swap = probe(&graph, [3, 4, 5, 6, 1, 0, 2], late, &[], 16)?;
            assert_eq!(swap.same.expected, swap.change.expected);
            assert_eq!(swap.same.expected, swap.distractor.expected);
            let mut lane = continuous::prefix_lane(&graph)?;
            let mut history = History::default();
            for token in block.repeat(16).into_iter().chain([3]) {
                prediction::step(&graph, &mut lane, &mut history, token, Mode::Shadow)?;
            }
            assert_eq!(
                swap.change,
                prediction::step(&graph, &mut lane, &mut history, 0, Mode::Shadow)?
            );
        }
        Ok(())
    }

    #[test]
    fn test_key_histories_are_disjoint_from_training() {
        let train: Vec<_> = diversity::schedule(1, TRAIN_END * COPY_WIDTH)
            .into_iter()
            .map(revision::key_noise)
            .collect();
        let unique: BTreeSet<_> = correction::prediction_histories()
            .map(|(_, noise)| noise)
            .collect();
        assert_eq!(unique.len(), 17);
        for noise in unique.into_iter().filter(|n| !n.is_empty()) {
            assert!(train.iter().all(|row| !row.starts_with(&noise)));
        }
    }
}
