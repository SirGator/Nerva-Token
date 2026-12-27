//! Corpus-only controls. Prefix tables are never part of a neural model.
use super::super::VOCAB;
use super::data::{Arm, Books, Library};
use nerva_token::TokenResult;
use std::collections::HashMap;

const ORDERS: usize = 4;
const PRIOR: f64 = 10.;

#[derive(Default)]
struct Counts {
    total: usize,
    outcomes: HashMap<usize, usize>,
}

/// Count contexts ending in this block, stopping at its beginning. Tokens
/// in position zero are context only, as in the direct training objective.
#[derive(Default)]
pub(super) struct Control<'a> {
    histories: HashMap<&'a [usize], Counts>,
}

impl<'a> Control<'a> {
    pub(super) fn train(rows: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let mut model = Self::default();
        for row in rows {
            for at in 1..row.len() {
                for len in 0..=at.min(ORDERS - 1) {
                    let entry = model.histories.entry(&row[at - len..at]).or_default();
                    entry.total += 1;
                    *entry.outcomes.entry(row[at]).or_default() += 1;
                }
            }
        }
        model
    }

    pub(super) fn scores(&self, prefix: &[usize]) -> [[f64; VOCAB]; ORDERS] {
        let mut output = [[0.; VOCAB]; ORDERS];
        let mut p = [1.; VOCAB];
        for (len, level) in output.iter_mut().enumerate() {
            if len <= prefix.len()
                && let Some(n) = self.histories.get(&prefix[prefix.len() - len..])
            {
                if len > 0 {
                    for v in &mut p {
                        *v *= PRIOR;
                    }
                }
                for (&y, &count) in &n.outcomes {
                    p[y] += count as f64;
                }
                let denom = n.total as f64 + if len == 0 { VOCAB as f64 } else { PRIOR };
                for v in &mut p {
                    *v /= denom;
                }
            }
            *level = p;
        }
        output
    }
}

pub fn evaluate(
    data: &Library,
    strategy: Arm,
    name: &str,
    stage: &str,
    books: &Books,
) -> TokenResult<()> {
    let model = Control::train(strategy.unique().iter().map(|&i| data.train[i].as_slice()));
    let targets = model.histories[&[][..]].total;
    println!("strategy\tstage\tbook\torder\ttrain_targets\tscored\tnll\thits");
    for (book, rows) in books {
        let mut nll = [0.; ORDERS];
        let mut hits = [0; ORDERS];
        let mut n = 0;
        for row in rows {
            for at in 1..row.len() {
                let target = row[at];
                let scores = model.scores(&row[..at]);
                for (i, p) in scores.iter().enumerate() {
                    let first = (0..VOCAB).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                    hits[i] += usize::from(first == target);
                    nll[i] -= p[target].ln();
                }
                n += 1;
            }
        }
        for i in 0..ORDERS {
            println!(
                "{name}\t{stage}\t{book}\t{}\t{targets}\t{n}\t{:.9}\t{}",
                i + 1,
                nll[i] / n as f64,
                hits[i]
            );
        }
    }
    Ok(())
}

#[test]
fn smoothing_respects_block_limits_and_unseen_suffixes() {
    let rows = [vec![0, 1, 2, 4], vec![3, 1, 2, 5], vec![2, 4]];
    let m = Control::train(rows.iter().map(Vec::as_slice));
    assert_eq!(m.histories[&[][..]].total, 7);
    assert!(!m.histories.contains_key(&[4][..]));
    let p = m.scores(&[0, 1, 2]);
    for dist in p {
        assert!((dist.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    assert_eq!(p[0][4], 3. / (7 + VOCAB) as f64);
    assert_eq!(p[1][4], (2. + PRIOR * p[0][4]) / 13.);
    assert_eq!(p[2][4], (1. + PRIOR * p[1][4]) / 12.);
    assert_eq!(p[3][4], (1. + PRIOR * p[2][4]) / 11.);
    let short = m.scores(&[2]);
    assert_eq!(short[3], p[1]);
    assert_eq!(m.scores(&[88, 1, 2])[3], p[2]);
    assert_eq!(m.scores(&[3, 1, 2])[3][4], PRIOR * p[2][4] / 11.);
}
