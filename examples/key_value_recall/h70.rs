//! Matched counterfactuals for the existing key/value experiment.

use super::*;
use nerva_token::{RecallCondition, RecallProbe};
use std::collections::BTreeMap;

pub(super) const HEADER: &str = "seed\tprojection\tfiller_seed\tdelay\tcondition\tremoved_edges\tupdates\ttrain_targets\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\twrong_stored\tnll";

/// Every unordered pair differs in exactly the value of the queried key.
/// A pair counts once even if both directed substitutions are possible.
pub(super) fn write_pairs(rows: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let mut groups = BTreeMap::<_, Vec<usize>>::new();
    let mut pairs = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let mut signature = row[..=FIRST_TARGET].to_vec();
        let key = signature[FIRST_TARGET];
        let position = signature[..2 * COPY_WIDTH]
            .chunks_exact(2)
            .position(|pair| pair[0] == key)
            .expect("known query");
        signature[2 * position + 1] = usize::MAX;
        let group = groups.entry(signature).or_default();
        for &earlier in group.iter() {
            assert_ne!(rows[earlier].last(), row.last());
            pairs.push((earlier, index));
        }
        group.push(index);
    }
    pairs
}

#[derive(Default)]
struct Results {
    hits: Vec<bool>,
    wrong_stored: usize,
    loss: f64,
}

pub(super) fn run(
    model: &mut TokenModel,
    memory: &AddressedAssociativeReadout,
    orders: &[Vec<usize>],
    seed: u64,
    arm: &str,
    updates: usize,
    train_targets: usize,
) -> TokenResult<()> {
    let probe = RecallProbe::new(model, memory)?;
    let substitutions = write_pairs(orders);
    let filler_seeds: &[u64] = match seed {
        11 | 37 | 91 => &[HELD_OUT_FILLER_SEED],
        _ => &[301, 307, 313],
    };
    for &filler_seed in filler_seeds {
        for delay in [0, 16, 64, 256, 1024] {
            let rows = long_delay_rows(orders, delay, LongRecall::Shuffled(filler_seed));
            let query_at = FIRST_TARGET + delay;
            let previous = previous_write_positions(query_at);
            let mut results = BTreeMap::<RecallCondition, Results>::new();
            for queries in rows.chunks_exact(COPY_WIDTH) {
                let prefix = &queries[0][..query_at];
                let tokens: Vec<_> = queries.iter().map(|row| row[query_at]).collect();
                for (i, row) in queries.iter().enumerate() {
                    assert_eq!(&row[..query_at], prefix);
                    assert_eq!(tokens[i], VOCABULARY + i);
                }
                let filler = 2 * COPY_WIDTH..2 * COPY_WIDTH + delay;
                for scores in probe.evaluate(prefix, &previous, filler, &tokens)? {
                    let result = results.entry(scores.condition).or_default();
                    for (i, row) in queries.iter().enumerate() {
                        let target = row[query_at + 1];
                        let (prediction, loss) = scores.score(i, target)?;
                        result.loss += f64::from(loss);
                        result.hits.push(prediction == target);
                        if prediction != target
                            && prefix[..2 * COPY_WIDTH]
                                .chunks_exact(2)
                                .any(|pair| pair[1] == prediction)
                        {
                            result.wrong_stored += 1;
                        }
                    }
                }
            }
            for (condition, result) in results {
                let hits = &result.hits;
                let targets = hits.len();
                assert_eq!(targets, orders.len());
                let correct = hits.iter().filter(|&&hit| hit).count();
                let (query_correct, query_pairs) = contrastive_pairs(orders, hits);
                let write_correct = substitutions
                    .iter()
                    .filter(|&&(a, b)| hits[a] && hits[b])
                    .count();
                if condition == RecallCondition::ClearBoth && write_correct != 0 {
                    return Err("target leakage after complete reset".into());
                }
                let removed = match condition {
                    RecallCondition::ResetNoInhibition
                    | RecallCondition::ResetExcitatoryControl => probe.removed_edges(),
                    _ => 0,
                };
                println!(
                    "{seed}\t{arm}\t{filler_seed}\t{delay}\t{condition:?}\t{removed}\t{updates}\t{train_targets}\t{correct}\t{targets}\t{query_correct}\t{query_pairs}\t{write_correct}\t{}\t{}\t{:.9}",
                    substitutions.len(),
                    result.wrong_stored,
                    result.loss / targets as f64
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
    fn counterfactuals_require_the_same_query_and_other_writes() {
        let payloads = [
            vec![0, 1, 2, 0],
            vec![1, 1, 2, 0],
            vec![2, 1, 2, 0],
            vec![0, 2, 1, 0],
        ];
        let rows = queries(&payloads, false);
        let pairs = write_pairs(&rows);
        assert_eq!(pairs.len(), 3 * COPY_WIDTH);
        for (i, j) in pairs {
            assert!(i < j);
            assert_eq!(rows[i][FIRST_TARGET], VALUES);
            assert_eq!(rows[j][FIRST_TARGET], VALUES);
            assert_ne!(rows[i].last(), rows[j].last());
        }
    }
}
