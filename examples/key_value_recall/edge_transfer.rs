//! H70-F transfer to H70-D. The primary scores always use the original
//! value. Conflict counts classify the same predictions after inference.
use super::*;
use local::Task;

#[derive(Default, Debug, PartialEq, Eq)]
struct Conflicts {
    original: usize,
    latest: usize,
    other: usize,
}

impl Conflicts {
    fn observe(&mut self, tokens: &[usize], key: usize, target: usize, prediction: usize) {
        // Only adjacent key/value tokens form a pair. A subsequent lone key
        // or a marker cannot invalidate an earlier write.
        let latest = tokens
            .windows(2)
            .rfind(|pair| pair[0] == key && pair[1] < VALUES)
            .expect("each key occurs in the payload")[1];
        if latest == target {
            return;
        }
        if prediction == target {
            self.original += 1;
        } else if prediction == latest {
            self.latest += 1;
        } else {
            self.other += 1;
        }
    }
}

pub(crate) fn run(
    seed: u64,
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 transfer group".into());
    };
    let graph = Graph::new(seed)?;
    let pairs = addresses::h70::write_pairs(test);
    let arms = joint::heads(&graph, training, gate)?;
    println!(
        "seed\tfiller_seed\ttask\tarm\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\tnll\tconflicts\tconflict_original\tconflict_latest\tconflict_other"
    );
    for filler_seed in [901, 907] {
        let noise = filler(64, filler_seed);
        for task in [Task::Delay64, Task::Late64] {
            for &(arm, rule, ref head) in &arms {
                let mut hits = Vec::with_capacity(test.len());
                let mut loss = 0.0;
                let mut conflicts = Conflicts::default();
                for group in groups {
                    let (tokens, reset) = task.prefix(&group[0][..2 * COPY_WIDTH], &noise);
                    let mut lane = stream::local_prefix(&graph, &tokens, reset, Some(rule))?;
                    if arm == "Erased" {
                        lane.clear_synaptic_trace();
                    }
                    let responses = graph.read(&lane, lane.synaptic_trace(), &[], true, 4)?;
                    for (row, response) in group.iter().zip(responses) {
                        let target = row[FIRST_TARGET + 1];
                        let prediction = head.predict(&response);
                        hits.push(prediction == target);
                        loss += local::nll(head.scores(&response), target);
                        conflicts.observe(&tokens, row[FIRST_TARGET], target, prediction);
                    }
                }
                let correct = hits.iter().filter(|&&hit| hit).count();
                let (qc, qp) = contrastive_pairs(test, &hits);
                let wc = pairs.iter().filter(|&&(a, b)| hits[a] && hits[b]).count();
                let Conflicts {
                    original,
                    latest,
                    other,
                } = conflicts;
                println!(
                    "{seed}\t{filler_seed}\t{task:?}\t{arm}\t{correct}\t{}\t{qc}\t{qp}\t{wc}\t{}\t{:.12}\t{}\t{original}\t{latest}\t{other}",
                    hits.len(),
                    pairs.len(),
                    loss / hits.len() as f64,
                    original + latest + other
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicts_count_only_the_last_valid_pair_of_the_queried_key() {
        let mut counts = Conflicts::default();
        let tokens = [3, 0, 3, 1, 3, 2, 4, 1, 3, 7];
        for prediction in [0, 2, 2, 1, 1, 1] {
            counts.observe(&tokens, 3, 0, prediction);
        }
        counts.observe(&tokens, 4, 1, 0);
        counts.observe(&[3, 0, 3, 1, 3, 0, 7], 3, 0, 1);
        assert_eq!(
            counts,
            Conflicts {
                original: 1,
                latest: 2,
                other: 3
            }
        );
    }

    #[test]
    fn placing_the_payload_last_resolves_all_conflicts() {
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let noise = [3, 2].repeat(32);
        let mut counts = Conflicts::default();
        let (early, _) = Task::Delay64.prefix(&writes, &noise);
        let (late, _) = Task::Late64.prefix(&writes, &noise);
        counts.observe(&late, 3, 0, 2);
        assert_eq!(counts, Conflicts::default());
        counts.observe(&early, 3, 0, 2);
        assert_eq!(counts.latest, 1);
    }
}
