//! Orthogonal separation of the last stimulus and the preceding trajectory.
//! The diagnostic table is never used by the network or optimizer.
use super::super::VOCAB;
use super::{ActivityTrace, Library, Path, TokenResult, ngram::Control, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
use std::io::BufReader;

const SIDE: usize = 8;
const GROUPS: usize = 32;
type Logits = [f64; VOCAB];

fn center(mut z: Logits) -> Logits {
    let c = z.iter().sum::<f64>() / VOCAB as f64;
    for x in &mut z {
        *x -= c;
    }
    z
}

fn log_softmax(z: &Logits) -> Logits {
    let peak = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let offset = peak + z.iter().map(|x| (x - peak).exp()).sum::<f64>().ln();
    z.map(|x| x - offset)
}

fn best(z: &Logits) -> usize {
    (0..VOCAB).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap()
}

#[derive(Default)]
struct Score {
    n: usize,
    nll: f64,
    hits: usize,
    additive_nll: f64,
    additive_hits: usize,
    changes: usize,
    kl: f64,
    variation: f64,
    residual: f64,
    max_error: f64,
}

impl Score {
    fn include(&mut self, table: &[Logits], targets: [usize; SIDE]) {
        assert_eq!(table.len(), SIDE * SIDE);
        let mut additive = vec![[0.; VOCAB]; SIDE * SIDE];
        for v in 0..VOCAB {
            let mut rows = [0.; SIDE];
            let mut cols = [0.; SIDE];
            for (p, z) in table.iter().enumerate() {
                rows[p / SIDE] += z[v] / SIDE as f64;
                cols[p % SIDE] += z[v] / SIDE as f64;
            }
            let mean = rows.iter().sum::<f64>() / SIDE as f64;
            let (mut original, mut explained, mut residual) = (0., 0., 0.);
            let mut dr = [0.; SIDE];
            let mut dc = [0.; SIDE];
            for (p, z) in table.iter().enumerate() {
                let (i, j) = (p / SIDE, p % SIDE);
                let a = rows[i] + cols[j] - mean;
                additive[p][v] = a;
                let r = z[v] - a;
                dr[i] += r / SIDE as f64;
                dc[j] += r / SIDE as f64;
                original += (z[v] - mean).powi(2);
                explained += (a - mean).powi(2);
                residual += r * r;
            }
            self.max_error = self
                .max_error
                .max((original - explained - residual).abs() / (1. + original));
            for x in dr.into_iter().chain(dc) {
                self.max_error = self.max_error.max(x.abs());
            }
            assert!(self.max_error < 1e-10);
            self.variation += original;
            self.residual += residual;
        }
        for (i, y) in targets.into_iter().enumerate() {
            let k = i * (SIDE + 1);
            let z = &table[k];
            let a = &additive[k];
            let p = log_softmax(z);
            let q = log_softmax(a);
            let winner = best(z);
            let projected = best(a);
            self.hits += usize::from(winner == y);
            self.additive_hits += usize::from(projected == y);
            self.changes += usize::from(winner != projected);
            self.n += 1;
            self.nll -= p[y];
            self.additive_nll -= q[y];
            self.kl += p
                .iter()
                .zip(q)
                .map(|(&x, y)| x.exp() * (x - y))
                .sum::<f64>();
        }
    }

    fn emit(&self, book: u32, at: usize, order: usize, mode: &str) {
        let n = self.n as f64;
        assert_eq!(self.n, SIDE * GROUPS);
        if matches!(order, 1 | 2) {
            assert!(self.residual < 1e-18 && (self.nll - self.additive_nll).abs() < 1e-9);
        }
        println!(
            "{book}\t{at}\t{order}\t{mode}\t{}\t{:.10}\t{}\t{:.10}\t{}\t{}\t{:.10}\t{:.12e}\t{:.12e}\t{:.4e}",
            self.n,
            self.nll / n,
            self.hits,
            self.additive_nll / n,
            self.additive_hits,
            self.changes,
            self.kl / n,
            self.variation,
            self.residual,
            self.max_error
        );
    }
}

fn probe<const N: usize>(
    book: u32,
    rows: &[Vec<usize>],
    at: usize,
    orders: [usize; N],
    mode: &str,
    mut predict: impl FnMut(usize, &[usize]) -> TokenResult<[Logits; N]>,
) -> TokenResult<()> {
    let mut scores: [Score; N] = std::array::from_fn(|_| Score::default());
    assert_eq!(rows.len(), SIDE * GROUPS);
    for group in 0..GROUPS {
        let row = |i: usize| &rows[group + i * GROUPS];
        let mut tables: [Vec<Logits>; N] = std::array::from_fn(|_| Vec::with_capacity(SIDE * SIDE));
        for i in 0..SIDE {
            let mut context = row(i)[..at].to_vec();
            for j in 0..SIDE {
                context[at - 1] = row(j)[at - 1];
                for (matrix, z) in tables.iter_mut().zip(predict(j, &context)?) {
                    matrix.push(center(z));
                }
            }
        }
        let targets = std::array::from_fn(|i| row(i)[at]);
        for (score, matrix) in scores.iter_mut().zip(tables) {
            score.include(&matrix, targets);
        }
    }
    for (score, order) in scores.into_iter().zip(orders) {
        score.emit(book, at, order, mode);
    }
    Ok(())
}

pub(super) fn run(dir: &Path, file: &str, mode: &str, flag: &str) -> TokenResult<()> {
    let data = Library::load(dir, false)?;
    println!(
        "book\tat\torder\tmode\tscored\tnll\thits\tadditive_nll\tadditive_hits\tchanged\tkl\tvariation\tresidual\tmax_error"
    );
    if mode == "counts" && file == "counts" {
        let model = Control::train(data.train.iter().map(Vec::as_slice));
        for (book, rows) in &data.valid {
            for at in [12, 17, 22] {
                probe(*book, rows, at, [1, 2, 3, 4], mode, |_, context| {
                    Ok(model.scores(context).map(|p| p.map(f64::ln)))
                })?;
            }
        }
        return Ok(());
    }
    let rule = match mode {
        "live" => trace()?,
        "off" => ActivityTrace {
            scale: 0.,
            ..trace()?
        },
        _ => return Err("expected live, off or counts".into()),
    };
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(std::fs::File::open(file)?))?;
    if tokenizer != data.tokenizer {
        return Err("unexpected validation tokenizer".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let period = u64::from(model.ticks_per_token());
    let mut session = model.session(rule)?;
    let mut independent = (flag == "--interaction-check")
        .then(|| NeuralTokenInference::from_checkpoint(&checkpoint))
        .transpose()?;
    let mut reference = independent.as_mut().map(|m| m.session(rule)).transpose()?;
    for (book, rows) in &data.valid {
        for at in [12, 17, 22] {
            // Each table row differs only in the last stimulus. Drop the
            // previous point before taking a new one. There is never a
            // collection of time-indexed states or a change to generation.
            let mut start = None;
            probe(*book, rows, at, [0], mode, |column, context| {
                let (&last, prefix) = context.split_last().unwrap();
                if column == 0 || flag == "--interaction-full" {
                    drop(start.take());
                    session.reset_sequence()?;
                    for &id in prefix {
                        session.advance_token(id)?;
                    }
                    if flag != "--interaction-full" {
                        start = Some(session.point()?);
                    }
                } else {
                    session.restore_point(start.as_ref().unwrap())?;
                }
                session.advance_token(last)?;
                assert_eq!(session.ticks(), period * at as u64);
                let logits = session.observe()?.logits;
                if let Some(full) = &mut reference {
                    full.reset_sequence()?;
                    for &id in context {
                        full.advance_token(id)?;
                    }
                    let expected = full.observe()?.logits;
                    assert!(
                        logits
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(expected.iter().map(|x| x.to_bits()))
                    );
                }
                assert_eq!(logits.len(), VOCAB);
                Ok([std::array::from_fn(|i| f64::from(logits[i]))])
            })?;
        }
    }
    Ok(())
}

#[test]
fn additive_shift_and_pure_interaction_have_distinct_residuals() {
    let mut add = Score::default();
    let mut joint = Score::default();
    let parity = |i: usize| if i % 2 == 0 { 1. } else { -1. };
    let table = |pair: bool| {
        (0..SIDE * SIDE)
            .map(|k| {
                let (x, y) = (parity(k / SIDE), parity(k % SIDE));
                let mut z = [k as f64; VOCAB];
                z[0] += if pair { x * y } else { x + y };
                center(z)
            })
            .collect::<Vec<_>>()
    };
    add.include(&table(false), [0; SIDE]);
    joint.include(&table(true), [0; SIDE]);
    assert!(add.residual < 1e-18);
    assert!((joint.residual - joint.variation).abs() < 1e-9);
    assert_eq!(joint.hits, SIDE);
    assert!(joint.nll < joint.additive_nll);
}
