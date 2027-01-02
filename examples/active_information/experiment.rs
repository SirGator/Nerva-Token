//! E-32. The selector receives prefixes and a committee, never the next token.
use nerva_token::{SplitMix64, TokenResult, Tokenizer};
use std::{collections::BTreeSet, fs, path::Path, time::Instant};

const SEEDS: [u64; 3] = [17, 37, 91];
pub(super) const CONTEXT: usize = 8;
pub(super) const ROUNDS: usize = 4;
pub(super) const POOL: usize = 32;
pub(super) const TAKE: usize = 8;
pub(super) const BATCH: usize = 4;
pub(super) const PER_TEST: usize = 64;

pub trait Predictor {
    fn shape(&self) -> (usize, usize);
    fn predict(&mut self, prefix: &[usize]) -> TokenResult<Vec<f32>>;
    fn fit(&mut self, rows: &[Vec<usize>]) -> TokenResult<()>;
}

pub(super) fn windows(
    root: &Path,
    tokenizer: &Tokenizer,
    file: &str,
    count: usize,
    seed: u64,
) -> TokenResult<Vec<Vec<usize>>> {
    let tokens = tokenizer.encode(&fs::read_to_string(root.join(file))?)?;
    sample(&tokens, count, seed, &BTreeSet::new())
        .ok_or_else(|| format!("too few examples in {file}").into())
}

pub(super) fn sample(
    tokens: &[usize],
    count: usize,
    seed: u64,
    excluded: &BTreeSet<&[usize]>,
) -> Option<Vec<Vec<usize>>> {
    let mut chunks: Vec<_> = tokens.chunks_exact(CONTEXT + 1).collect();
    let mut rows = Vec::new();
    let mut rng = SplitMix64::new(seed);
    for i in 0..chunks.len() {
        if rows.len() == count {
            break;
        }
        let j = i + rng.next_u64() as usize % (chunks.len() - i);
        chunks.swap(i, j);
        if !excluded.contains(&chunks[i][..CONTEXT]) {
            rows.push(chunks[i].to_vec());
        }
    }
    (rows.len() == count).then_some(rows)
}

fn test_windows(
    root: &Path,
    vocab: &Tokenizer,
    draw: u64,
    pool: &[Vec<usize>],
    strict: bool,
) -> TokenResult<Vec<Vec<usize>>> {
    // Both model families use the same test split, including the warm-up exclusion.
    let warmup = if strict {
        windows(root, vocab, "pg11.txt", 32, 11)?
    } else {
        vec![]
    };
    let mut excluded = BTreeSet::new();
    if strict {
        excluded.extend(pool.iter().chain(&warmup).map(|row| &row[..CONTEXT]));
    }
    let mut test = Vec::new();
    for (book, seed) in [("pg55.txt", draw + 55), ("pg16.txt", draw + 16)] {
        let tokens = vocab.encode(&fs::read_to_string(root.join(book))?)?;
        let rows = sample(&tokens, PER_TEST, seed, &excluded).ok_or("too few held-out prefixes")?;
        test.extend(rows);
    }
    Ok(test)
}

pub(super) fn top(logits: &[f32]) -> TokenResult<usize> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("invalid next-token prediction".into());
    }
    Ok((1..logits.len()).fold(0, |winner, i| {
        if logits[i] > logits[winner] {
            i
        } else {
            winner
        }
    }))
}

fn disagreements([a, b, c]: [usize; 3]) -> usize {
    usize::from(a != b) + usize::from(a != c) + usize::from(b != c)
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Random,
    Votes,
    Distribution,
}

pub(super) fn probabilities(logits: &[f32], winner: usize) -> Vec<f64> {
    let max = f64::from(logits[winner]);
    let mut p: Vec<_> = logits.iter().map(|&x| (f64::from(x) - max).exp()).collect();
    let sum: f64 = p.iter().sum();
    for x in &mut p {
        *x /= sum;
    }
    p
}

pub(super) fn distribution_gain([a, b, c]: &[Vec<f64>; 3]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    0.5 * (0..a.len())
        .map(|k| (a[k] - b[k]).powi(2) + (a[k] - c[k]).powi(2) + (b[k] - c[k]).powi(2))
        .sum::<f64>()
}

fn select<M: Predictor>(
    models: &mut [M],
    prefixes: &[&[usize]],
    policy: Policy,
) -> TokenResult<Vec<(usize, usize)>> {
    assert_eq!(models.len(), SEEDS.len());
    let mut ranked = Vec::new();
    for (i, prefix) in prefixes.iter().enumerate() {
        let mut votes = [0; 3];
        let mut distributions = [const { Vec::new() }; 3];
        for (j, member) in models.iter_mut().enumerate() {
            let logits = member.predict(prefix)?;
            votes[j] = top(&logits)?;
            if policy == Policy::Distribution {
                distributions[j] = probabilities(&logits, votes[j]);
            }
        }
        // Keep the vote histogram comparable even when ranking by distance.
        let pairs = disagreements(votes);
        let score = if policy == Policy::Distribution {
            distribution_gain(&distributions)
        } else {
            pairs as f64
        };
        ranked.push((i, pairs, score));
    }
    // The initial order is uniformly shuffled before either arm sees a pool.
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(ranked.into_iter().map(|(i, pairs, _)| (i, pairs)).collect())
}

pub(super) fn log_loss(logits: &[f32], winner: usize, target: usize) -> f64 {
    let max = f64::from(logits[winner]);
    let normalizer: f64 = logits.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    normalizer.ln() + (max - f64::from(logits[target]))
}

pub(super) fn evaluate(
    model: &mut impl Predictor,
    test: &[Vec<usize>],
) -> TokenResult<(f64, usize)> {
    let mut nll = 0.;
    let mut correct = 0;
    for row in test {
        let logits = model.predict(&row[..CONTEXT])?;
        let winner = top(&logits)?;
        let target = row[CONTEXT];
        nll += log_loss(&logits, winner, target);
        correct += usize::from(winner == target);
    }
    if !nll.is_finite() {
        return Err("non-finite loss".into());
    }
    Ok((nll / test.len() as f64, correct))
}

pub fn arguments() -> (Vec<String>, bool) {
    let mut args = std::env::args().skip(1).peekable();
    let strict = args.next_if(|arg| arg == "--disjoint").is_some();
    (args.collect(), strict)
}

pub fn compare<M: Predictor>(
    kind: &str,
    root: &Path,
    draw: u64,
    warm_up: bool,
    strict: bool,
    load: impl Fn(u64) -> TokenResult<(Tokenizer, M)>,
) -> TokenResult<()> {
    let mut baseline = Vec::new();
    let mut tokenizer = None;
    let mut shape = None;
    let mut policies = vec![Policy::Random, Policy::Votes];
    if strict {
        policies.push(Policy::Distribution);
    }
    for policy in policies {
        let active = policy != Policy::Random;
        let start = Instant::now();
        let mut models = Vec::new();
        for seed in SEEDS {
            let (vocab, mut model) = load(seed)?;
            assert_eq!(tokenizer.get_or_insert_with(|| vocab.clone()), &vocab);
            assert_eq!(*shape.get_or_insert(model.shape()), model.shape());
            if warm_up {
                for rows in windows(root, &vocab, "pg11.txt", 32, 11)?.chunks_exact(BATCH) {
                    model.fit(rows)?;
                }
            }
            models.push(model);
        }
        let vocab = tokenizer.as_ref().unwrap();
        let pool = windows(root, vocab, "pg514.txt", POOL * ROUNDS, draw)?;
        let test = test_windows(root, vocab, draw, &pool, strict)?;
        for (i, model) in models.iter_mut().enumerate() {
            let initial = evaluate(model, &test)?;
            if active {
                assert_eq!(initial, baseline[i], "different starting predictions");
            } else {
                baseline.push(initial);
            }
        }
        let mut screened = [0; 4];
        let mut chosen = [0; 4];
        let mut overlap = 0;
        let learning = Instant::now();
        let mut acquired = Vec::new();
        for block in pool.chunks_exact(POOL) {
            let mut ids: Vec<_> = (0..TAKE).collect();
            if active {
                let prefixes: Vec<_> = block.iter().map(|row| &row[..CONTEXT]).collect();
                let ranked = select(&mut models, &prefixes, policy)?;
                for &(_, gain) in &ranked {
                    screened[gain] += 1;
                }
                for (id, &(i, gain)) in ids.iter_mut().zip(&ranked) {
                    *id = i;
                    chosen[gain] += 1;
                    overlap += usize::from(i < TAKE);
                }
                ids.sort_unstable(); // preserve within-pool order after acquisition
            }
            let selected: Vec<_> = ids.iter().map(|&i| block[i].clone()).collect();
            for batch in selected.chunks_exact(BATCH) {
                for model in &mut models {
                    model.fit(batch)?;
                }
            }
            acquired.extend(selected);
        }
        let learning_ms = learning.elapsed().as_secs_f64() * 1000.;
        let labels = acquired.len();
        assert_eq!(labels, TAKE * ROUNDS);
        let arm = match policy {
            Policy::Random => "random",
            Policy::Votes => "active",
            Policy::Distribution => "distribution",
        };
        let (cells, edges) = shape.unwrap();
        let mut lines = Vec::new();
        for (i, model) in models.iter_mut().enumerate() {
            assert_eq!(model.shape(), (cells, edges));
            let (after, hits) = evaluate(model, &test)?;
            let (before, prior_hits) = baseline[i];
            lines.push(format!(
                "{kind}\t{cells}\t{edges}\t{}\t{draw}\t{}\t{arm}\t{labels}\t{}\t{before:.12}\t{prior_hits}\t{after:.12}\t{hits}",
                vocab.vocab_size(), SEEDS[i], test.len()));
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        for line in lines {
            println!(
                "{line}\t{}\t{}\t{}\t{}\t{}\t{}\t{overlap}\t{learning_ms:.3}\t{elapsed_ms:.3}",
                screened[0], screened[2], screened[3], chosen[0], chosen[2], chosen[3]
            );
        }
        // Diagnostic only. Restore the original archive after acquisition and
        // contrast one pooled update with eight small updates on the same rows.
        if kind == "archive" {
            for (i, seed) in SEEDS.into_iter().enumerate() {
                let (original_vocab, mut replay) = load(seed)?;
                assert_eq!(&original_vocab, vocab);
                assert_eq!(evaluate(&mut replay, &test)?, baseline[i]);
                replay.fit(&acquired)?;
                let (after, hits) = evaluate(&mut replay, &test)?;
                let (before, prior_hits) = baseline[i];
                println!(
                    "{kind}\t{cells}\t{edges}\t{}\t{draw}\t{seed}\t{arm}_pooled\t{labels}\t{}\t{before:.12}\t{prior_hits}\t{after:.12}\t{hits}\t0\t0\t0\t0\t0\t0\t0\tNA\tNA",
                    vocab.vocab_size(),
                    test.len()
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
    fn removes_shared_prefixes_even_when_targets_differ() {
        let mut tokens = vec![1; 2 * (CONTEXT + 1)];
        tokens[CONTEXT] = 2;
        tokens.extend([3; CONTEXT + 1]);
        let excluded = BTreeSet::from([&[1; CONTEXT][..]]);
        assert_eq!(
            sample(&tokens, 1, 311, &excluded).unwrap(),
            [vec![3; CONTEXT + 1]]
        );
        assert!(sample(&tokens, 2, 311, &excluded).is_none());
    }

    #[test]
    fn counts_equal_and_disagreeing_pairs() {
        assert_eq!(disagreements([7, 7, 7]), 0);
        assert_eq!(disagreements([7, 4, 7]), 2);
        assert_eq!(disagreements([7, 4, 2]), 3);
        assert_eq!(top(&[0., 2., 2.]).unwrap(), 1);
        assert!(top(&[f32::NAN]).is_err());
    }

    #[test]
    fn distance_matches_one_hot_pairs_and_resolves_tied_votes() {
        let a = vec![1., 0.];
        let b = vec![0., 1.];
        assert_eq!(distribution_gain(&[a.clone(), b.clone(), b]), 2.);
        let p = probabilities(&[5., 4.], 0);
        assert_eq!(distribution_gain(&[p.clone(), p.clone(), p.clone()]), 0.);
        assert!(distribution_gain(&[p.clone(), p, a]) > 0.);
    }

    struct Vote(usize);
    impl Predictor for Vote {
        fn shape(&self) -> (usize, usize) {
            (0, 0)
        }
        fn predict(&mut self, prefix: &[usize]) -> TokenResult<Vec<f32>> {
            assert_eq!(prefix.len(), CONTEXT);
            let mut out = vec![0.; 3];
            out[self.0.min(prefix[0])] = 1.;
            Ok(out)
        }
        fn fit(&mut self, _: &[Vec<usize>]) -> TokenResult<()> {
            unreachable!()
        }
    }

    #[test]
    fn ranks_without_targets_and_preserves_tie_order() {
        let prefixes: [&[usize]; 4] = [&[0; CONTEXT], &[2; CONTEXT], &[1; CONTEXT], &[2; CONTEXT]];
        let ranked = select(&mut [Vote(0), Vote(1), Vote(2)], &prefixes, Policy::Votes).unwrap();
        assert_eq!(ranked, [(1, 3), (3, 3), (2, 2), (0, 0)]);
    }
}
