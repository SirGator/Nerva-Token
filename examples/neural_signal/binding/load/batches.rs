//! Reorder the same complete repetitions of the training set.
//! One edge of the training-pair graph represents eight distinct rows.
use super::{SplitMix64, TokenResult, data};
use std::collections::BTreeSet;

const STEPS: usize = 1512;

fn factor(rows: &[Vec<usize>], size: usize) -> TokenResult<Vec<Vec<usize>>> {
    // At most 42 training pairs in this experiment. Decompose the allowed
    // pairs into rounds that cover the animals exactly once. The first
    // remaining pair fixes the next round up to a permutation of rounds.
    let pairs: Vec<_> = rows.chunks_exact(8).map(|p| [p[0][5], p[0][11]]).collect();
    let animals: BTreeSet<_> = pairs.iter().flatten().copied().collect();
    if animals.len() != size {
        return Err("unexpected animal set".into());
    }
    fn solve(pairs: &[[usize; 2]], animals: &BTreeSet<usize>, order: &mut Vec<usize>) -> bool {
        if order.len() == pairs.len() {
            return true;
        }
        let current = order.len() % (animals.len() / 2);
        let occupied: BTreeSet<_> = order[order.len() - current..]
            .iter()
            .flat_map(|&i| pairs[i])
            .collect();
        let wanted = animals.difference(&occupied).next().unwrap();
        for (i, pair) in pairs.iter().enumerate() {
            if order.contains(&i)
                || !pair.contains(wanted)
                || pair.iter().any(|a| occupied.contains(a))
            {
                continue;
            }
            order.push(i);
            if solve(pairs, animals, order) {
                return true;
            }
            order.pop();
            if current == 0 {
                break;
            }
        }
        false
    }
    let mut order = Vec::new();
    if !solve(&pairs, &animals, &mut order) {
        return Err("no complete round decomposition".into());
    }
    Ok(order.chunks_exact(size / 2).map(<[_]>::to_vec).collect())
}

pub(super) fn schedule(
    rows: &[Vec<usize>],
    size: usize,
    order: &str,
) -> TokenResult<Vec<Vec<usize>>> {
    if !matches!(size, 4 | 12) || !matches!(order, "grouped" | "random" | "paired" | "balanced") {
        return Err("unsupported batch composition".into());
    }
    let mut rng = SplitMix64::new(14700);
    let cycles = factor(rows, size)?;
    assert!((STEPS * size).is_multiple_of(rows.len()));
    let mut out = Vec::with_capacity(STEPS);
    for _ in 0..STEPS * size / rows.len() {
        let mut singles = Vec::new();
        match order {
            "grouped" => {
                let mut ids: Vec<_> = (0..rows.len() / 8).collect();
                data::shuffle(&mut rng, &mut ids);
                singles.extend(ids.into_iter().flat_map(|i| i * 8..i * 8 + 8));
            }
            "random" => {
                singles.extend(0..rows.len());
                data::shuffle(&mut rng, &mut singles);
            }
            "paired" => {
                let mut ids: Vec<_> = (0..rows.len()).filter(|i| i & 2 == 0).collect();
                data::shuffle(&mut rng, &mut ids);
                singles.extend(ids.into_iter().flat_map(|i| [i, i ^ 2]));
            }
            "balanced" => {
                let mut groups = Vec::new();
                for cycle in &cycles {
                    let mut group: [Vec<usize>; 4] =
                        std::array::from_fn(|_| Vec::with_capacity(size));
                    for &p in cycle {
                        let mut scene = [0, 1, 4, 5];
                        data::shuffle(&mut rng, &mut scene);
                        for (batch, code) in group.iter_mut().zip(scene) {
                            let i = p * 8 + code;
                            batch.extend([i, i ^ 2]);
                        }
                    }
                    groups.extend(group);
                }
                data::shuffle(&mut rng, &mut groups);
                singles.extend(groups.into_iter().flatten());
            }
            _ => unreachable!(),
        }
        out.extend(singles.chunks_exact(size).map(<[_]>::to_vec));
    }
    assert_eq!(out.len(), STEPS);
    Ok(out)
}

#[test]
fn no_batch_control_changes_the_data_and_balanced_batches_cover_every_animal() -> TokenResult<()> {
    for size in [4, 12] {
        let rows = super::scenes(&data::vocabulary(), size, super::Split::Train, None);
        for order in ["grouped", "random", "paired", "balanced"] {
            let batches = schedule(&rows, size, order)?;
            for epoch in batches.chunks_exact(rows.len() / size) {
                let mut indices: Vec<_> = epoch.iter().flatten().copied().collect();
                indices.sort_unstable();
                assert!(indices.into_iter().eq(0..rows.len()));
            }
            for batch in batches {
                assert_eq!(batch.len(), size);
                if matches!(order, "paired" | "balanced") {
                    assert!(batch.iter().all(|&i| batch.contains(&(i ^ 2))));
                }
                if order == "balanced" {
                    for j in [16, 22] {
                        assert_eq!(
                            batch
                                .iter()
                                .map(|&i| rows[i][j])
                                .collect::<BTreeSet<_>>()
                                .len(),
                            size
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
