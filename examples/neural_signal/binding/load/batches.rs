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
    schedule_steps(rows, size, order, STEPS)
}

pub(super) fn schedule_steps(
    rows: &[Vec<usize>],
    size: usize,
    order: &str,
    steps: usize,
) -> TokenResult<Vec<Vec<usize>>> {
    if !matches!(size, 4 | 12) || !matches!(order, "grouped" | "random" | "paired" | "balanced") {
        return Err("unsupported batch composition".into());
    }
    let mut rng = SplitMix64::new(14700);
    let cycles = factor(rows, size)?;
    assert!((steps * size).is_multiple_of(rows.len()));
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps * size / rows.len() {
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
    assert_eq!(out.len(), steps);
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

/// Replace examples only with members of the same training octet. The lower
/// bits encode assignment, question order and mention order, respectively.
/// When the first question changes, swap the assignment as well so that the
/// two target sounds stay exactly the same in this row of this update.
pub(super) fn constrained(
    rows: &[Vec<usize>],
    size: usize,
    arm: &str,
    duration: &str,
) -> TokenResult<Vec<Vec<usize>>> {
    if size != 12 || !matches!(duration, "half" | "all") {
        return Err("unsupported order schedule".into());
    }
    let mut batches = schedule(rows, size, "random")?;
    let limit = if duration == "all" { STEPS } else { STEPS / 2 };
    for batch in &mut batches[..limit] {
        for row in batch {
            let reverse = *row & 4 != 0;
            let query = *row & 2 != 0;
            match arm {
                "scene" => *row &= !4,
                "query" | "first" | "last" => {
                    let desired = match arm {
                        "query" => false,
                        "first" => reverse,
                        _ => !reverse,
                    };
                    if desired != query {
                        *row ^= 3;
                    }
                }
                _ => return Err("unknown order constraint".into()),
            }
        }
    }
    Ok(batches)
}

#[test]
fn constrained_courses_keep_both_sounds_unchanged_in_every_example() -> TokenResult<()> {
    let v = data::vocabulary();
    let rows = super::scenes(&v, 12, super::Split::Train, None);
    let baseline = schedule(&rows, 12, "random")?;
    for arm in ["scene", "query", "first", "last"] {
        let half = constrained(&rows, 12, arm, "half")?;
        let all = constrained(&rows, 12, arm, "all")?;
        assert_eq!(half[..STEPS / 2], all[..STEPS / 2]);
        assert_eq!(half[STEPS / 2..], baseline[STEPS / 2..]);
        let mut counts = vec![0; rows.len()];
        for (&i, &j) in baseline.iter().flatten().zip(all.iter().flatten()) {
            assert_eq!(i / 8, j / 8);
            let old = &rows[i];
            let new = &rows[j];
            assert_eq!([old[16], old[22]], [new[16], new[22]]);
            assert!(match arm {
                "scene" => v[new[2]] == "Tor",
                "query" => v[new[14]] == "Tor",
                "first" => new[2] == new[14],
                _ => new[8] == new[14],
            });
            counts[j] += 1;
        }
        assert_eq!(counts.iter().filter(|&&c| c == 108).count(), 168);
        assert_eq!(counts.iter().filter(|&&c| c == 0).count(), 168);
    }
    Ok(())
}

/// Reorder the two location descriptions while preserving all answer
/// tokens. The second half uses exactly the reference permutation.
pub(super) fn practice(
    rows: &[Vec<usize>],
    size: usize,
    arm: &str,
) -> TokenResult<Vec<Vec<usize>>> {
    if size != 12 || rows.len() != 336 {
        return Err("practice expects the 42 training combinations".into());
    }
    let mut batches = schedule_steps(rows, size, "random", STEPS * 4)?;
    let mut rng = SplitMix64::new(14711);
    for (epoch, group) in batches[..STEPS * 2]
        .chunks_exact_mut(rows.len() / size)
        .enumerate()
    {
        for row in group.iter_mut().flatten() {
            let brook = match arm {
                "mixed" => continue,
                "gate" => false,
                "brook" => true,
                "blocks" => epoch >= 54,
                "alternate" => epoch % 2 == 1,
                "fade" => {
                    let mixed = (epoch as u64).saturating_sub(26).min(54);
                    if rng.next_u64() % 54 < mixed {
                        continue;
                    }
                    false
                }
                _ => return Err("unknown practice schedule".into()),
            };
            *row = (*row & !4) | (usize::from(brook) << 2);
        }
    }
    Ok(batches)
}

#[test]
fn practice_does_not_change_the_answers_or_final_training_order() -> TokenResult<()> {
    let v = data::vocabulary();
    let rows = super::scenes(&v, 12, super::Split::Train, None);
    let baseline = practice(&rows, 12, "mixed")?;
    let random = schedule(&rows, 12, "random")?;
    assert_eq!(&baseline[..STEPS], &random);
    for arm in ["mixed", "gate", "brook", "blocks", "alternate", "fade"] {
        let batches = practice(&rows, 12, arm)?;
        assert_eq!(&batches[STEPS * 2..], &baseline[STEPS * 2..]);
        let mut counts = vec![0; rows.len()];
        for (&i, &j) in baseline.iter().flatten().zip(batches.iter().flatten()) {
            assert_eq!(i & !4, j & !4);
            assert_eq!(rows[i][12..], rows[j][12..]);
            counts[j] += 1;
        }
        let gates = batches
            .iter()
            .flatten()
            .filter(|&&i| v[rows[i][2]] == "Tor")
            .count();
        match arm {
            "mixed" | "blocks" | "alternate" => assert!(counts.iter().all(|&n| n == 216)),
            "gate" => assert_eq!(gates, 54_432),
            "brook" => assert_eq!(gates, 18_144),
            "fade" => assert!((36_288..54_432).contains(&gates)),
            _ => unreachable!(),
        }
    }
    Ok(())
}

pub(super) fn interval(
    rows: &[Vec<usize>],
    size: usize,
    arm: &str,
) -> TokenResult<Vec<Vec<usize>>> {
    interval_steps(rows, size, arm, STEPS * 8)
}

/// All schedules share their first development window and random stream.
pub(super) fn interval_steps(
    rows: &[Vec<usize>],
    size: usize,
    arm: &str,
    updates: usize,
) -> TokenResult<Vec<Vec<usize>>> {
    if updates != STEPS * 8 && updates != STEPS * 16 {
        return Err("unsupported interval duration".into());
    }
    if size != 12 || rows.len() != 336 {
        return Err("interval study requires twelve animals".into());
    }
    let mut batches = schedule_steps(rows, size, "random", updates)?;
    if arm == "mixed" {
        return Ok(batches);
    }
    let (first, length) = if let Some(width) = arm.strip_prefix("gate") {
        (0, width)
    } else if let Some(width) = arm.strip_prefix("brook") {
        (1, width)
    } else {
        return Err("unknown interval program".into());
    };
    let width: usize = length.parse()?;
    if !matches!(width, 27 | 54 | 108) {
        return Err("unknown interval length".into());
    }
    let steps = width * rows.len() / size;
    for (i, section) in batches[..STEPS * 4].chunks_exact_mut(steps).enumerate() {
        let brook = first ^ (i % 2);
        for row in section.iter_mut().flatten() {
            *row = (*row & !4) | (brook << 2);
        }
    }
    Ok(batches)
}

#[test]
fn interval_variations_only_change_the_order_of_context() -> TokenResult<()> {
    let v = data::vocabulary();
    let rows = super::scenes(&v, 12, super::Split::Train, None);
    let baseline = interval(&rows, 12, "mixed")?;
    let old = practice(&rows, 12, "blocks")?;
    assert_eq!(baseline.len(), 12096);
    for width in [27, 54, 108] {
        let gate = interval(&rows, 12, &format!("gate{width}"))?;
        let brook = interval(&rows, 12, &format!("brook{width}"))?;
        if width == 54 {
            assert_eq!(gate[..3024], old[..3024]);
        }
        for program in [&gate, &brook] {
            let mut exposures = vec![0; rows.len()];
            for (&i, &j) in program.iter().flatten().zip(baseline.iter().flatten()) {
                exposures[i] += 1;
                assert_eq!(i & !4, j & !4);
                assert_eq!(&rows[i][12..], &rows[j][12..]);
            }
            assert!(exposures.iter().all(|&n| n == 432));
            assert_eq!(program[6048..], baseline[6048..]);
        }
        for (i, (a, b)) in gate[..6048].iter().zip(&brook).enumerate() {
            for (&j, &k) in a.iter().zip(b) {
                assert_eq!(j ^ k, 4);
                assert_eq!(v[rows[j][2]] == "Tor", i / (width * 28) % 2 == 0);
            }
        }
    }
    Ok(())
}
