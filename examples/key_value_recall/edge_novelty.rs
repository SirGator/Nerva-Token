//! H70-M. Paired, passive measurements with identical final key and value.
use super::*;
use pattern::{History, Mode, Scores};

pub(super) fn histories() -> impl Iterator<Item = (u64, Vec<usize>)> {
    histories_for(7201, [3, 6, 5, 4])
}

pub(super) fn histories_for(
    start: u64,
    cycle: [usize; 4],
) -> impl Iterator<Item = (u64, Vec<usize>)> {
    let mixed = (start..start + 4).map(|id| (id, revision::key_noise(id)));
    let periodic = (0..4).map(move |shift| {
        let mut block = cycle;
        block.rotate_left(shift);
        (start + 100 + shift as u64, block.repeat(16))
    });
    std::iter::once((0, vec![])).chain(
        mixed
            .chain(periodic)
            .flat_map(|(id, noise)| [16, 64].map(|delay| (id, noise[..delay].to_vec()))),
    )
}

const METRICS: [&str; 7] = [
    "Raw",
    "Base",
    "Amount",
    "Direction",
    "NoRefractory",
    "Pattern",
    "Released",
];
fn metrics(s: Scores) -> [f64; METRICS.len()] {
    [
        s.raw,
        s.base,
        s.amount,
        s.direction,
        s.no_refractory,
        s.pattern,
        s.released,
    ]
}

#[derive(Default, Copy, Clone)]
pub(super) struct Counts {
    pub(super) trials: usize,
    pub(super) wins: usize,
    pub(super) ties: usize,
    pub(super) left_sum: f64,
    pub(super) right_sum: f64,
}

impl Counts {
    pub(super) fn observe(&mut self, left: f64, right: f64) {
        self.trials += 1;
        self.wins += usize::from(left > right);
        self.ties += usize::from(left == right);
        self.left_sum += left;
        self.right_sum += right;
    }
}

struct Probe {
    key: Scores,
    confirm: Scores,
    change: Scores,
    distractor: Scores,
    new: Scores,
}

// Simulate each six-token prefix once. Swapping the first two values
// below pairs a change with a confirmation of exactly the same (k, v).
fn probe(
    graph: &Graph,
    noise: &[usize],
    [k, l, m, p, v, w, z]: [usize; 7],
    late: bool,
) -> TokenResult<Probe> {
    let mut lane = continuous::prefix_lane(graph)?;
    let mut history = History::default();
    let prefix = if late {
        [l, w, k, v, m, z]
    } else {
        [k, v, l, w, m, z]
    };
    for &token in prefix.iter().chain(noise) {
        pattern::step(graph, &mut lane, &mut history, token, Mode::Shadow)?;
    }
    let fork = lane.continuous_replay_point()?;
    let mut unbound = history.clone();
    pattern::step(graph, &mut lane, &mut unbound, p, Mode::Shadow)?;
    let new = pattern::step(graph, &mut lane, &mut unbound, v, Mode::Shadow)?;
    lane.restore_continuous_replay_point(&fork)?;
    let key = pattern::step(graph, &mut lane, &mut history, k, Mode::Shadow)?;
    let before_value = lane.continuous_replay_point()?;
    let mut end = |token| {
        lane.restore_continuous_replay_point(&before_value)?;
        pattern::step(graph, &mut lane, &mut history.clone(), token, Mode::Shadow)
    };
    Ok(Probe {
        key,
        confirm: end(v)?,
        change: end(w)?,
        distractor: end(l)?,
        new,
    })
}

pub(super) fn permutations() -> Vec<[usize; 7]> {
    let mut out = vec![];
    for k in 3..7 {
        for l in (3..7).filter(|&x| x != k) {
            for m in (3..7).filter(|&x| x != k && x != l) {
                let p = 18 - k - l - m;
                for v in 0..3 {
                    for w in (0..3).filter(|&x| x != v) {
                        out.push([k, l, m, p, v, w, 3 - v - w]);
                    }
                }
            }
        }
    }
    out
}

fn observe(group: &mut [Counts; METRICS.len()], left: Scores, right: Scores) {
    for (cell, (x, y)) in group
        .iter_mut()
        .zip(metrics(left).into_iter().zip(metrics(right)))
    {
        cell.observe(x, y);
    }
}

fn components(s: Scores) -> [f64; 5] {
    let [current, reference, alignment] = s.geometry;
    [
        current,
        reference,
        alignment,
        s.no_refractory - s.direction,
        s.pattern - s.no_refractory,
    ]
}

pub(crate) fn run(seed: u64, command: &str) -> TokenResult<()> {
    let decompose = command == "--h70-components";
    let positions = decompose || command == "--h70-position";
    let graph = continuous::graph_for(seed, "LiveOpen")?;
    if decompose {
        println!(
            "seed\tfiller_seed\tdelay\tcomparison\ttrials\tcurrent\treference\talignment\tdepression\trefractory"
        );
    } else {
        println!(
            "seed\tfiller_seed\tdelay\tcomparison\tscore\ttrials\twins\tties\tleft_sum\tright_sum"
        );
    }
    for (id, noise) in histories() {
        let mut rows = BTreeMap::new();
        let mut late = BTreeMap::new();
        for perm in permutations() {
            rows.insert(perm, probe(&graph, &noise, perm, false)?);
            if positions {
                late.insert(perm, probe(&graph, &noise, perm, true)?);
            }
        }
        let names: &[&str] = if positions {
            &["Correct", "Late", "Contrast"]
        } else {
            &["Correct", "Key", "New", "Distractor"]
        };
        let mut counts = vec![[Counts::default(); METRICS.len()]; names.len()];
        let mut deltas = [[0.0; 5]; 2];
        for (&[k, l, m, p, v, w, z], same) in &rows {
            let swap = &rows[&[k, l, m, p, w, v, z]];
            observe(&mut counts[0], swap.change, same.confirm);
            if positions {
                let changed = late[&[k, l, m, p, w, v, z]].change;
                let confirmed = late[&[k, l, m, p, v, w, z]].confirm;
                if decompose {
                    for (parts, (left, right)) in deltas
                        .iter_mut()
                        .zip([(swap.change, same.confirm), (changed, confirmed)])
                    {
                        for (sum, (a, b)) in parts
                            .iter_mut()
                            .zip(components(left).into_iter().zip(components(right)))
                        {
                            *sum += a - b;
                        }
                    }
                    continue;
                }
                observe(&mut counts[1], changed, confirmed);
                // Pair the four outcomes within each assignment before ranking.
                let (s11, s12, s21, s22) = (
                    metrics(same.confirm),
                    metrics(swap.change),
                    metrics(changed),
                    metrics(confirmed),
                );
                for (i, cell) in counts[2].iter_mut().enumerate() {
                    cell.observe((s12[i] + s21[i]) / 2.0, (s11[i] + s22[i]) / 2.0);
                }
            } else {
                let fresh = &rows[&[p, l, m, k, v, w, z]];
                observe(&mut counts[1], swap.key, same.key);
                observe(&mut counts[2], fresh.new, same.confirm);
                observe(&mut counts[3], swap.change, swap.distractor);
            }
        }
        if decompose {
            for (name, [x, a, dot, d, r]) in names.iter().zip(deltas) {
                println!(
                    "{seed}\t{id}\t{}\t{name}\t{}\t{x}\t{a}\t{dot}\t{d}\t{r}",
                    noise.len(),
                    rows.len()
                );
            }
            continue;
        }
        for (comparison, group) in names.iter().zip(counts) {
            for (metric, c) in METRICS.into_iter().zip(group) {
                println!(
                    "{seed}\t{id}\t{}\t{comparison}\t{metric}\t{}\t{}\t{}\t{}\t{}",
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn complete_and_disjoint_histories() {
        let training: Vec<_> = diversity::schedule(1, TRAIN_END * COPY_WIDTH)
            .into_iter()
            .map(revision::key_noise)
            .collect();
        let unique: BTreeSet<_> = histories().map(|(_, noise)| noise).collect();
        assert_eq!(unique.len(), 17);
        for noise in unique.into_iter().filter(|row| !row.is_empty()) {
            assert!(training.iter().all(|row| !row.starts_with(&noise)));
        }
        let perms: BTreeSet<_> = permutations().into_iter().collect();
        assert_eq!(perms.len(), 144);
        for &[k, l, m, p, v, w, z] in &perms {
            assert!(perms.contains(&[k, l, m, p, w, v, z]));
            assert!(perms.contains(&[p, l, m, k, v, w, z]));
        }
    }

    #[test]
    fn swapped_and_unbound_probes_match_full_replay() -> TokenResult<()> {
        let graph = continuous::graph_for(7101, "LiveOpen")?;
        let noise = [6, 4, 5, 3];
        let swap = probe(&graph, &noise, [3, 4, 5, 6, 1, 0, 2], false)?;
        let fresh = probe(&graph, &noise, [6, 4, 5, 3, 0, 1, 2], false)?;
        let late = probe(&graph, &noise, [3, 4, 5, 6, 1, 0, 2], true)?;
        for (prefix, token, expected) in [
            ([4, 0, 3, 1, 5, 2], 0, late.change),
            ([4, 0, 3, 1, 5, 2], 1, late.confirm),
            ([3, 1, 4, 0, 5, 2], 0, swap.change),
            ([3, 1, 4, 0, 5, 2], 4, swap.distractor),
            ([6, 0, 4, 1, 5, 2], 0, fresh.new),
        ] {
            let mut lane = continuous::prefix_lane(&graph)?;
            let mut history = History::default();
            for t in prefix.into_iter().chain(noise).chain([3]) {
                pattern::step(&graph, &mut lane, &mut history, t, Mode::Shadow)?;
            }
            assert_eq!(
                pattern::step(&graph, &mut lane, &mut history, token, Mode::Shadow)?,
                expected
            );
        }
        Ok(())
    }
}
