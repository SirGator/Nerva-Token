//! H70-K. Vary interference histories at fixed training exposure.
//! Only the assignment of histories to prefixes changes between D arms.
use super::*;
use std::io::{BufWriter, Write};

const PREFIXES: usize = TRAIN_END * COPY_WIDTH;
const DIVERSITIES: [usize; 4] = [1, 4, 24, PREFIXES];

pub(super) fn schedule(rep: u64, n: usize) -> Vec<u64> {
    let mut order: Vec<_> = (0..PREFIXES).collect();
    shuffle(&mut order, &mut SplitMix64::new(2500 + rep));
    let base = 2001 + 1000 * rep;
    order.iter().map(|&i| base + (i % n) as u64).collect()
}

fn schedules() -> Vec<(String, Vec<u64>)> {
    let mut plans = vec![("Legacy".to_owned(), joint::TRAIN_NOISE.to_vec())];
    for rep in 1..=3 {
        for n in DIVERSITIES {
            plans.push((format!("D{n}-{rep}"), schedule(rep, n)));
        }
    }
    plans
}

fn test_histories() -> impl Iterator<Item = (u64, Vec<usize>)> {
    let random = (2301..=2316).map(|id| (id, revision::key_noise(id)));
    let periodic = (0..COPY_WIDTH).map(|shift| {
        let mut block: Vec<_> = (VALUES..VALUES + COPY_WIDTH).collect();
        block.rotate_left(shift);
        (2401 + shift as u64, block.repeat(64 / COPY_WIDTH))
    });
    random.chain(periodic)
}

fn strict_group(head: &Head, responses: &[Vec<f32>], targets: revision::Answers) -> bool {
    assert_eq!(responses.len(), COPY_WIDTH);
    responses.iter().zip(targets).all(|(row, target)| {
        let scores = head.scores(row);
        scores
            .iter()
            .enumerate()
            .all(|(i, &s)| i == target || scores[target] > s)
    })
}

/// Four groups per hex digit, earliest group in the most significant bit.
/// This preserves the identities needed to intersect successes across histories.
fn encode(hits: &[bool]) -> String {
    let (blocks, []) = hits.as_chunks::<4>() else {
        unreachable!("H70-K uses four rotations per order")
    };
    blocks
        .iter()
        .map(|block| {
            let bits = block.iter().fold(0, |bits, &hit| 2 * bits + u32::from(hit));
            char::from_digit(bits, 16).unwrap()
        })
        .collect()
}

pub(crate) fn run(
    seed: u64,
    boundary: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    mask_path: &str,
) -> TokenResult<()> {
    if !matches!(boundary, "Open" | "LiveOpen") {
        return Err("expected Open or LiveOpen for H70-K".into());
    }
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-K test group".into());
    };
    if training.len() != PREFIXES * COPY_WIDTH || groups.len() != 240 {
        return Err("unexpected H70-K split".into());
    }
    let graph = continuous::graph_for(seed, boundary)?;
    let gate = SynapticWriteGate::new(read::WRITE)?;
    let mut masks = BufWriter::new(std::fs::File::create(mask_path)?);
    writeln!(masks, "seed\tfiller_seed\tarm\tstrict_mask")?;
    let mut models = Vec::new();
    for (name, schedule) in schedules() {
        let head = joint::train_schedule(&graph, training, gate, joint::LONG, &schedule)?;
        models.push((format!("{boundary}-{name}"), head));
    }
    evaluate(
        seed,
        &graph,
        gate,
        groups,
        models,
        test_histories(),
        Some(&mut masks),
    )?;
    masks.flush()?;
    Ok(())
}

pub(super) fn evaluate(
    seed: u64,
    graph: &Graph,
    gate: SynapticWriteGate,
    groups: &[[Vec<usize>; COPY_WIDTH]],
    models: Vec<(String, Head)>,
    histories: impl Iterator<Item = (u64, Vec<usize>)>,
    mut masks: Option<&mut dyn Write>,
) -> TokenResult<()> {
    let (names, heads): (Vec<_>, Vec<_>) = models.into_iter().unzip();
    // One network simulation per branch, independent of the number of readers.
    let mut probe = |id: u64, noise: &[usize]| -> TokenResult<Vec<revision::Counts>> {
        let record = masks.is_some() && matches!(noise.len(), 0 | 64);
        let mut hits = vec![Vec::new(); heads.len()];
        let counts = revision::probe_many(
            graph,
            Some(gate),
            &heads,
            groups,
            noise,
            |responses, targets| {
                if record {
                    for (head, row) in heads.iter().zip(&mut hits) {
                        row.push(strict_group(head, responses, targets));
                    }
                }
            },
        )?;
        if let Some(writer) = masks.as_mut().filter(|_| record) {
            for (name, row) in names.iter().zip(hits) {
                writeln!(writer, "{seed}\t{id}\t{name}\t{}", encode(&row))?;
            }
        }
        Ok(counts)
    };
    println!("{}", revision::HEADER);
    let initial = probe(0, &[])?;
    for (id, noise) in histories {
        for (result, name) in initial.iter().zip(&names) {
            result.print(seed, id, 0, name);
        }
        for delay in [16, 64] {
            for (result, name) in probe(id, &noise[..delay])?.iter().zip(&names) {
                result.print(seed, id, delay, name);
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
    fn histories_are_balanced_nested_and_held_out_even_at_sixteen() {
        let plans = schedules();
        let mut pool = BTreeSet::from(joint::TRAIN_NOISE);
        assert_eq!(plans.len(), 13);
        assert_eq!(plans[0].1, joint::TRAIN_NOISE);
        for rep in plans[1..].chunks(4) {
            for ((_, plan), n) in rep.iter().zip(DIVERSITIES) {
                assert_eq!(plan.len(), PREFIXES);
                let mut uses = BTreeMap::new();
                for &id in plan {
                    *uses.entry(id).or_insert(0) += 1;
                }
                assert_eq!(uses.len(), n);
                assert!(uses.values().all(|&count| count == PREFIXES / n));
                let base = *rep[3].1.iter().min().unwrap();
                for (&id, &index) in plan.iter().zip(&rep[3].1) {
                    assert_eq!(id, base + (index - base) % n as u64);
                }
            }
            pool.extend(&rep[3].1);
        }
        assert_eq!(pool.len(), 652);
        let mut prefixes = BTreeSet::new();
        for (_, noise) in pool
            .into_iter()
            .map(|id| (id, revision::key_noise(id)))
            .chain(test_histories())
        {
            assert_eq!(noise.len(), 64);
            for block in noise.as_chunks::<COPY_WIDTH>().0 {
                let mut sorted = *block;
                sorted.sort();
                assert_eq!(sorted, [3, 4, 5, 6]);
            }
            assert!(prefixes.insert(noise[..16].to_vec()));
        }
        assert_eq!(prefixes.len(), 672);
    }

    #[test]
    fn strict_diagnostic_rejects_ties_and_preserves_group_order() -> TokenResult<()> {
        assert_eq!(
            encode(&[true, false, false, false, true, true, false, true]),
            "8d"
        );
        let tied = Head::fit(&[vec![1.0], vec![1.0]], &[0, 1])?;
        let rows = vec![vec![1.0]; COPY_WIDTH];
        assert!(!strict_group(&tied, &rows, [1; COPY_WIDTH]));
        let clear = Head::fit(&[vec![1.0], vec![1.0]], &[1, 1])?;
        assert!(strict_group(&clear, &rows, [1; COPY_WIDTH]));
        assert!(!strict_group(&clear, &rows, [1, 1, 1, 0]));
        Ok(())
    }
}
