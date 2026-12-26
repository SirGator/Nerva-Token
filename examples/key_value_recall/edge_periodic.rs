//! H70-K follow-up. Change only 20 of the 216 training histories.
//! A held-out cycle includes all four possible starting phases.
use super::*;

const TEST: [usize; COPY_WIDTH] = [3, 5, 4, 6];
const ASCENDING: [usize; COPY_WIDTH] = [3, 4, 5, 6];
const COMMON: [[usize; COPY_WIDTH]; 4] = [[3, 4, 6, 5], [3, 5, 6, 4], [3, 6, 4, 5], [3, 6, 5, 4]];

fn periodic(mut block: [usize; COPY_WIDTH], shift: usize) -> Vec<usize> {
    block.rotate_left(shift);
    block.repeat(64 / COPY_WIDTH)
}

fn histories() -> impl Iterator<Item = (u64, Vec<usize>)> {
    (2701..=2716)
        .map(|id| (id, revision::key_noise(id)))
        .chain((0..COPY_WIDTH).map(|shift| (2801 + shift as u64, periodic(TEST, shift))))
}

fn plans(rep: u64) -> [(&'static str, Vec<Vec<usize>>); 3] {
    let seeds = diversity::schedule(rep, TRAIN_END * COPY_WIDTH);
    let random: Vec<_> = seeds.iter().copied().map(revision::key_noise).collect();
    let first = *seeds.iter().min().unwrap() + (seeds.len() - 20) as u64;
    let replace = |special| {
        let cycles = [special, COMMON[0], COMMON[1], COMMON[2], COMMON[3]];
        let mut mixed = random.clone();
        for (history, &id) in mixed.iter_mut().zip(&seeds) {
            if id >= first {
                let slot = (id - first) as usize;
                *history = periodic(cycles[slot / COPY_WIDTH], slot % COPY_WIDTH);
            }
        }
        mixed
    };
    let other = replace(ASCENDING);
    let seen = replace(TEST);
    [("Random", random), ("Other", other), ("Seen", seen)]
}

pub(crate) fn run(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-K test group".into());
    };
    if training.len() != TRAIN_END * COPY_WIDTH * COPY_WIDTH || groups.len() != 240 {
        return Err("unexpected H70-K split".into());
    }
    let graph = continuous::graph_for(seed, "LiveOpen")?;
    let gate = SynapticWriteGate::new(read::WRITE)?;
    let mut models = Vec::new();
    for rep in 1..=3 {
        for (name, plan) in plans(rep) {
            let head = joint::train_histories(&graph, training, gate, joint::LONG, &plan)?;
            models.push((format!("{name}-{rep}"), head));
        }
    }
    diversity::evaluate(seed, &graph, gate, groups, models, histories(), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn only_seen_contains_the_test_cycle_in_any_phase() {
        let test: BTreeSet<_> = histories().map(|(_, noise)| noise[..16].to_vec()).collect();
        assert_eq!(test.len(), 20);
        for rep in 1..=3 {
            let [(_, random), (_, other), (_, seen)] = plans(rep);
            for (plan, overlap) in [(&random, 0), (&other, 0), (&seen, 4)] {
                let prefixes: BTreeSet<_> = plan.iter().map(|n| n[..16].to_vec()).collect();
                assert_eq!(prefixes.len(), 216);
                assert_eq!(prefixes.intersection(&test).count(), overlap);
                for history in plan {
                    assert_eq!(history.len(), 64);
                    for block in history.as_chunks::<COPY_WIDTH>().0 {
                        let mut keys = *block;
                        keys.sort();
                        assert_eq!(keys, ASCENDING);
                    }
                }
            }
            for plan in [&other, &seen] {
                assert_eq!(plan.iter().zip(&random).filter(|(a, b)| a != b).count(), 20);
            }
            assert_eq!(other.iter().zip(&seen).filter(|(a, b)| a != b).count(), 4);
            for phase in 0..COPY_WIDTH {
                assert!(seen.contains(&periodic(TEST, phase)));
                assert!(other.contains(&periodic(ASCENDING, phase)));
            }
        }
    }
}
