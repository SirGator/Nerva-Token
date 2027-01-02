//! E-33. Each single-model decision uses only that model's next-token probabilities.
use super::experiment::{
    BATCH, CONTEXT, PER_TEST, POOL, Predictor, ROUNDS, TAKE, distribution_gain, log_loss,
    probabilities, sample, top, windows,
};
use nerva_token::{TokenResult, Tokenizer};
use std::{collections::BTreeSet, fs, path::Path, time::Instant};

const SEEDS: [u64; 3] = [113, 157, 211];
const SECTIONS: usize = 16;

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Random,
    High,
    Low,
    Committee,
    Replay,
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::High => "high",
            Self::Low => "low",
            Self::Committee => "committee",
            Self::Replay => "replay",
        }
    }
}

fn section(tokens: &[usize], draw: u64) -> TokenResult<&[usize]> {
    if !(501..501 + SECTIONS as u64).contains(&draw) {
        return Err("E-33 draws run from 501 to 516".into());
    }
    let stride = tokens.len() / (SECTIONS * (CONTEXT + 1)) * (CONTEXT + 1);
    let start = (draw - 501) as usize * stride;
    Ok(&tokens[start..start + stride])
}

struct Data {
    warmup: Vec<Vec<usize>>,
    pool: Vec<Vec<usize>>,
    test: Vec<Vec<usize>>,
}

fn split(root: &Path, vocab: &Tokenizer, draw: u64) -> TokenResult<Data> {
    let warmup = windows(root, vocab, "pg11.txt", 32, 11)?;
    let tokens = vocab.encode(&fs::read_to_string(root.join("pg84.txt"))?)?;
    let pool = sample(
        section(&tokens, draw)?,
        POOL * ROUNDS,
        draw,
        &BTreeSet::new(),
    )
    .ok_or("short acquisition section")?;
    let excluded: BTreeSet<_> = warmup
        .iter()
        .chain(&pool)
        .map(|row| &row[..CONTEXT])
        .collect();
    let mut test = Vec::new();
    for book in [1342, 1661] {
        let tokens = vocab.encode(&fs::read_to_string(root.join(format!("pg{book}.txt")))?)?;
        let rows = sample(section(&tokens, draw)?, PER_TEST, draw + book, &excluded)
            .ok_or("short test section")?;
        test.extend(rows);
    }
    assert!(test.iter().all(|row| !excluded.contains(&row[..CONTEXT])));
    Ok(Data { warmup, pool, test })
}

fn uncertainty(p: &[f64]) -> f64 {
    p.iter().map(|x| x * (1.0 - x)).sum()
}

fn predict(model: &mut impl Predictor, prefix: &[usize]) -> TokenResult<Vec<f64>> {
    let logits = model.predict(prefix)?;
    Ok(probabilities(&logits, top(&logits)?))
}

// The query has no access to the ninth character. Ties keep the shuffled order.
fn choose(
    policy: Policy,
    models: &mut [impl Predictor],
    prefixes: &[&[usize]],
) -> TokenResult<Vec<usize>> {
    if matches!(policy, Policy::Random | Policy::Replay) {
        return Ok((0..TAKE).collect());
    }
    let mut scores = Vec::with_capacity(prefixes.len());
    for (i, &prefix) in prefixes.iter().enumerate() {
        let score = match (policy, &mut *models) {
            (Policy::High | Policy::Low, [model]) => uncertainty(&predict(model, prefix)?),
            (Policy::Committee, [a, b, c]) => distribution_gain(&[
                predict(a, prefix)?,
                predict(b, prefix)?,
                predict(c, prefix)?,
            ]),
            _ => return Err("wrong number of models for query".into()),
        };
        scores.push((i, score));
    }
    scores.sort_by(|a, b| {
        if policy == Policy::Low {
            a.1.total_cmp(&b.1)
        } else {
            b.1.total_cmp(&a.1)
        }
    });
    let mut ids: Vec<_> = scores.iter().take(TAKE).map(|x| x.0).collect();
    ids.sort_unstable();
    Ok(ids)
}

struct Training {
    overlap: usize,
    screened: usize,
    labels: usize,
    updates: usize,
    ms: f64,
}

fn train(
    policy: Policy,
    models: &mut [impl Predictor],
    pool: &[Vec<usize>],
) -> TokenResult<Training> {
    let mut run = Training {
        overlap: 0,
        screened: 0,
        labels: 0,
        updates: 0,
        ms: 0.,
    };
    let start = Instant::now();
    for block in pool.chunks_exact(POOL) {
        let prefixes: Vec<_> = block.iter().map(|row| &row[..CONTEXT]).collect();
        let indices = choose(policy, models, &prefixes)?;
        if !matches!(policy, Policy::Random | Policy::Replay) {
            run.screened += models.len() * prefixes.len();
        }
        run.overlap += indices.iter().filter(|&&id| id < TAKE).count();
        let selected: Vec<_> = indices.iter().map(|&id| block[id].clone()).collect();
        run.labels += selected.len();
        let passes = if policy == Policy::Replay { 3 } else { 1 };
        for _ in 0..passes {
            for rows in selected.chunks_exact(BATCH) {
                for model in &mut *models {
                    model.fit(rows)?;
                }
                run.updates += 1;
            }
        }
    }
    run.ms = start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(run.labels, TAKE * ROUNDS);
    Ok(run)
}

#[derive(Debug, PartialEq)]
struct Diagnostics {
    nll: f64,
    hits: usize,
    upper_loss: f64,
    lower_loss: f64,
    mean_u: f64,
    min_u: f64,
    max_u: f64,
    context: f64,
}

// Exact expected NLL under a uniformly random permutation of this book's targets
// minus the true NLL. Both log normalizers cancel for each fixed prefix.
fn context_advantage(logits: &[f32], target: usize, book: &[Vec<usize>]) -> f64 {
    let correct = f64::from(logits[target]);
    book.iter()
        .map(|row| correct - f64::from(logits[row[CONTEXT]]))
        .sum::<f64>()
        / book.len() as f64
}

// Test-only diagnostics. Neither the scores nor the labels reach choose().
fn diagnose(model: &mut impl Predictor, test: &[Vec<usize>]) -> TokenResult<Diagnostics> {
    let mut rows = Vec::new();
    let mut hits = 0;
    let mut context = 0.;
    assert_eq!(test.len(), 2 * PER_TEST);
    for book in test.chunks_exact(PER_TEST) {
        for row in book {
            let logits = model.predict(&row[..CONTEXT])?;
            let winner = top(&logits)?;
            let u = uncertainty(&probabilities(&logits, winner));
            rows.push((u, log_loss(&logits, winner, row[CONTEXT])));
            context += context_advantage(&logits, row[CONTEXT], book);
            hits += usize::from(winner == row[CONTEXT]);
        }
    }
    let mean_loss =
        |items: &[(f64, f64)]| items.iter().map(|x| x.1).sum::<f64>() / items.len() as f64;
    let nll = mean_loss(&rows);
    if !nll.is_finite() {
        return Err("invalid test loss".into());
    }
    let n = rows.len();
    let mean_u = rows.iter().map(|x| x.0).sum::<f64>() / n as f64;
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Diagnostics {
        context: context / n as f64,
        nll,
        hits,
        mean_u,
        upper_loss: mean_loss(&rows[n - n / 4..]),
        lower_loss: mean_loss(&rows[..n / 4]),
        min_u: rows[0].0,
        max_u: rows[n - 1].0,
    })
}

pub fn compare<M: Predictor>(
    root: &Path,
    draw: u64,
    vocab: &Tokenizer,
    load: impl Fn(u64) -> TokenResult<M>,
) -> TokenResult<()> {
    let data = split(root, vocab, draw)?;
    let mut baseline = std::collections::BTreeMap::new();
    let mut policies = [
        Policy::Random,
        Policy::High,
        Policy::Low,
        Policy::Committee,
        Policy::Replay,
    ];
    // Balance timing order across draws. Always train each arm from a fresh state.
    policies.rotate_left(draw as usize % 5);
    for policy in policies {
        let group = if policy == Policy::Committee {
            SEEDS.len()
        } else {
            1
        };
        for seeds in SEEDS.chunks_exact(group) {
            let mut models = Vec::new();
            for &seed in seeds {
                let mut model = load(seed)?;
                for batch in data.warmup.chunks_exact(BATCH) {
                    model.fit(batch)?;
                }
                let before = diagnose(&mut model, &data.test)?;
                if let Some(previous) = baseline.insert(seed, before) {
                    assert_eq!(previous, baseline[&seed], "different initial predictions");
                }
                models.push(model);
            }
            let run = train(policy, &mut models, &data.pool)?;
            for (&seed, model) in seeds.iter().zip(&mut models) {
                let (cells, edges) = model.shape();
                let after = diagnose(model, &data.test)?;
                let (nll, hits) = (after.nll, after.hits);
                let b = &baseline[&seed];
                println!(
                    "{cells}\t{edges}\t{draw}\t{seed}\t{}\t{}\t{}\t{}\t{:.12}\t{}\t{nll:.12}\t{hits}\t{}\t{}\t{:.3}\t{:.12}\t{:.12}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}",
                    policy.name(),
                    run.labels,
                    run.updates,
                    data.test.len(),
                    b.nll,
                    b.hits,
                    run.overlap,
                    run.screened,
                    run.ms,
                    b.upper_loss,
                    b.lower_loss,
                    b.mean_u,
                    b.min_u,
                    b.max_u,
                    b.context,
                    after.context,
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
    fn permutation_average_cancels_prefix_independent_predictions() {
        let book = [vec![0; CONTEXT + 1], vec![1; CONTEXT + 1]];
        let a = context_advantage(&[4., 0.], 0, &book);
        assert_eq!(a, 2.);
        assert_eq!(a + context_advantage(&[4., 0.], 1, &book), 0.);
        assert_eq!(context_advantage(&[0., 4.], 1, &book), 2.);
    }

    #[test]
    fn uncertainty_and_disagreement_are_distinct() {
        let p = vec![0.5, 0.5];
        assert_eq!(uncertainty(&p), 0.5);
        assert_eq!(uncertainty(&[1., 0.]), 0.);
        assert_eq!(distribution_gain(&[p.clone(), p.clone(), p]), 0.);
        let u = uncertainty(&[1. / 47.; 47]);
        assert!((u - 46. / 47.).abs() < 1e-14);
    }

    #[test]
    fn draws_do_not_reuse_positions() {
        let tokens: Vec<_> = (0..16 * 9 * 5 + 8).collect();
        let all: Vec<_> = (501..=516)
            .flat_map(|d| section(&tokens, d).unwrap().iter().copied())
            .collect();
        assert_eq!(all, tokens[..16 * 9 * 5]);
        assert!(section(&tokens, 500).is_err());
        assert!(section(&tokens, 517).is_err());
    }

    struct Probe(usize);
    impl Predictor for Probe {
        fn shape(&self) -> (usize, usize) {
            (0, 0)
        }
        fn predict(&mut self, prefix: &[usize]) -> TokenResult<Vec<f32>> {
            assert_eq!(prefix.len(), CONTEXT);
            self.0 += 1;
            Ok(vec![0., prefix[0] as f32])
        }
        fn fit(&mut self, _: &[Vec<usize>]) -> TokenResult<()> {
            unreachable!()
        }
    }

    #[test]
    fn separate_rankings_use_one_forward_per_candidate() {
        let rows: Vec<_> = (0..POOL)
            .map(|i| [usize::from(i < POOL / 2); CONTEXT])
            .collect();
        let prefixes: Vec<_> = rows.iter().map(|r| r.as_slice()).collect();
        let mut models = [Probe(0)];
        assert_eq!(
            choose(Policy::High, &mut models, &prefixes).unwrap(),
            (16..24).collect::<Vec<_>>()
        );
        assert_eq!(models[0].0, POOL);
        assert_eq!(
            choose(Policy::Low, &mut models, &prefixes).unwrap(),
            (0..TAKE).collect::<Vec<_>>()
        );
        assert!(choose(Policy::Committee, &mut models, &prefixes).is_err());
    }
}
