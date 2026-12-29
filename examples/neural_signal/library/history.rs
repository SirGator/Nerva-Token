//! Replace the older prefix with another passage of equal length from the
//! same book. All suffix lengths are scored on the same target positions.
#[path = "exchange.rs"]
pub(super) mod exchange;
use super::super::VOCAB;
use super::{LEN, Library, Path, TokenResult, ngram::Control, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
use std::io::BufReader;

const FIRST: usize = 12;
const LAGS: usize = 12;
const DONOR: usize = 127;
type Dist = [f64; VOCAB];

fn replace(rows: &[Vec<usize>], cut: usize) -> Vec<Vec<usize>> {
    assert_eq!(rows.len(), 256);
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let mut changed = r.clone();
            changed[..cut].copy_from_slice(&rows[(i + DONOR) % rows.len()][..cut]);
            changed
        })
        .collect()
}

fn probabilities(logits: &[f32]) -> Dist {
    assert_eq!(logits.len(), VOCAB);
    let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let p: Dist = std::array::from_fn(|i| (f64::from(logits[i]) - peak).exp());
    let mass = p.iter().sum::<f64>();
    p.map(|x| x / mass)
}

fn best(p: &Dist) -> usize {
    (0..VOCAB).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap()
}

#[derive(Default)]
struct Score {
    n: usize,
    nll: f64,
    hits: usize,
    changed: usize,
    kl: f64,
}

impl Score {
    fn add(&mut self, p: &Dist, q: &Dist, target: usize) {
        let top = best(q);
        self.n += 1;
        self.nll -= q[target].ln();
        self.hits += usize::from(top == target);
        self.changed += usize::from(top != best(p));
        self.kl += p
            .iter()
            .zip(q)
            .map(|(&x, &y)| x * (x / y).ln())
            .sum::<f64>();
    }

    fn print(&self, book: u32, order: usize, history: &str) {
        let n = self.n as f64;
        assert!(self.n > 0 && self.nll.is_finite() && self.kl.is_finite());
        println!(
            "{book}\t{order}\t{history}\t{}\t{:.10}\t{}\t{}\t{:.10}",
            self.n,
            self.nll / n,
            self.hits,
            self.changed,
            self.kl / n
        );
    }
}

fn probe<const N: usize>(
    book: u32,
    rows: &[Vec<usize>],
    orders: [usize; N],
    mut predict: impl FnMut(&[Vec<usize>]) -> TokenResult<Vec<[Dist; N]>>,
) -> TokenResult<()> {
    let n = rows.len() * (LEN - 1);
    let original = predict(rows)?;
    assert_eq!(original.len(), n);
    let mut scores: [[Score; LAGS]; N] =
        std::array::from_fn(|_| std::array::from_fn(|_| Score::default()));
    for (i, &order) in orders.iter().enumerate() {
        let mut all = Score::default();
        let mut matched = Score::default();
        for (r, row) in rows.iter().enumerate() {
            for (at, &target) in row.iter().enumerate().skip(1) {
                let p = &original[r * (LEN - 1) + at - 1][i];
                all.add(p, p, target);
                if at >= FIRST {
                    matched.add(p, p, target);
                }
            }
        }
        all.print(book, order, "all");
        matched.print(book, order, "full");
    }
    // With cut fixed, one uninterrupted trajectory supplies one target
    // for every eligible lag. The first changed input is at index zero.
    for cut in 1..LEN {
        let input = replace(rows, cut);
        let altered = predict(&input)?;
        assert_eq!(altered.len(), n);
        for (r, row) in rows.iter().enumerate() {
            for at in FIRST.max(cut)..LEN.min(cut + LAGS) {
                assert_eq!(input[r][at], row[at]);
                let lag = at - cut;
                let index = r * (LEN - 1) + at - 1;
                for (i, &order) in orders.iter().enumerate() {
                    let p = &original[index][i];
                    let q = &altered[index][i];
                    if order > 0 && lag >= order - 1 {
                        assert_eq!(p, q);
                    }
                    scores[i][lag].add(p, q, row[at]);
                }
            }
        }
    }
    for (order, group) in orders.into_iter().zip(scores) {
        for (lag, score) in group.iter().enumerate() {
            assert_eq!(score.n, rows.len() * (LEN - FIRST));
            score.print(book, order, &lag.to_string());
        }
    }
    Ok(())
}

pub(super) fn run(dir: &Path, file: &str) -> TokenResult<()> {
    let data = Library::load(dir, false)?;
    println!("book\torder\thistory\tscored\tnll\thits\tchanged\tkl");
    if file == "counts" {
        let model = Control::train(data.train.iter().map(Vec::as_slice));
        for (book, rows) in &data.valid {
            probe(*book, rows, [1, 2, 3, 4], |inputs| {
                Ok(inputs
                    .iter()
                    .flat_map(|row| (1..LEN).map(|at| model.scores(&row[..at])))
                    .collect())
            })?;
        }
        return Ok(());
    }
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(std::fs::File::open(file)?))?;
    if tokenizer != data.tokenizer {
        return Err("unexpected validation tokenizer".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    for (book, rows) in &data.valid {
        probe(*book, rows, [0], |inputs| {
            let mut out = Vec::new();
            model.evaluate_activity_language_observed(trace()?, inputs, |at, target, step| {
                let r = out.len() / (LEN - 1);
                assert_eq!(at, 1 + out.len() % (LEN - 1));
                assert_eq!(target, inputs[r][at]);
                out.push([probabilities(&step.logits)]);
            })?;
            Ok(out)
        })?;
    }
    Ok(())
}

#[test]
fn same_targets_and_marginals_at_every_history_length() {
    let rows: Vec<_> = (0..256)
        .map(|r| (0..LEN).map(|at| r * LEN + at).collect::<Vec<_>>())
        .collect();
    let mut counts = [[0; LEN]; LAGS];
    for cut in 1..LEN {
        let changed = replace(&rows, cut);
        for (i, r) in changed.iter().enumerate() {
            assert_eq!(r[..cut], rows[(i + DONOR) % 256][..cut]);
            assert_eq!(r[cut..], rows[i][cut..]);
            assert_ne!(r[cut - 1], rows[i][cut - 1]);
        }
        for at in FIRST.max(cut)..LEN.min(cut + LAGS) {
            counts[at - cut][at] += 1;
        }
    }
    for row in counts {
        assert!(row[..FIRST].iter().all(|&x| x == 0));
        assert!(row[FIRST..].iter().all(|&x| x == 1));
    }
}
