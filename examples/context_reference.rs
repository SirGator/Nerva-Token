//! H96. The existing causal Transformer on the H94 corpus in H95 order.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[allow(dead_code)]
#[path = "compare/transformer.rs"]
mod transformer;

use nerva_token::{SplitMix64, TokenResult};
use std::time::{Duration, Instant};
use transformer::{FeedForward, Transformer};

const VERB: usize = 19;
// Shared reference also defines a default tail score for its copy task.
const COPY_WIDTH: usize = VERB - 1;

fn verb_counts(data: &[Vec<usize>], predictions: &[usize]) -> (usize, usize, usize) {
    assert_eq!(data.len(), predictions.len());
    assert!(data.len().is_multiple_of(2));
    let (mut hits, mut paired, mut changed) = (0, 0, 0);
    for (rows, guesses) in data.chunks_exact(2).zip(predictions.chunks_exact(2)) {
        assert_ne!(rows[0][VERB], rows[1][VERB]);
        let correct =
            usize::from(guesses[0] == rows[0][VERB]) + usize::from(guesses[1] == rows[1][VERB]);
        hits += correct;
        paired += usize::from(correct == 2);
        changed += usize::from(guesses[0] != guesses[1]);
    }
    (hits, paired, changed)
}

fn score(
    model: &Transformer,
    rows: &[Vec<usize>],
    seed: u64,
    phase: &str,
    update: usize,
    trained: Duration,
) -> TokenResult<f64> {
    let params = Transformer::parameters_for(64, 256, 135, FeedForward::SwiGlu);
    let nll = model.evaluate(rows)?.0;
    let guesses = rows
        .iter()
        .map(|row| {
            model
                .greedy(&row[..VERB], 1, VERB)
                .map(|tokens| tokens[VERB])
        })
        .collect::<TokenResult<Vec<_>>>()?;
    let (hits, pairs, changed) = verb_counts(rows, &guesses);
    println!(
        "{seed}\t{phase}\t{update}\t{}\t{params}\t{}\t{nll:.9}\t{hits}\t{pairs}\t{changed}\t{:.9}",
        update * 4 * (corpus::LEN - 1),
        rows.len() * (corpus::LEN - 1),
        trained.as_secs_f64()
    );
    Ok(nll)
}

fn main() -> TokenResult<()> {
    let corpus = corpus::build(256, 64, 64);
    let kind = FeedForward::SwiGlu;
    assert_eq!(corpus.vocab.len(), 135);
    println!(
        "seed\tphase\tupdate\ttrain_targets\tparameters\tscored_targets\tnll\tverb_hits\tpaired\tswitched\ttrain_seconds"
    );
    for seed in 13501..=13503 {
        let mut model =
            Transformer::with_feed_forward(64, 256, corpus.vocab.len(), seed, 0.003, kind)?;
        let mut order: Vec<_> = (0..256).collect();
        let mut rng = SplitMix64::new(94100);
        let mut best: Option<(f64, usize, Duration, Transformer)> = None;
        let mut trained = Duration::ZERO;
        for update in 0..=1024 {
            if update > 0 {
                let start = (update - 1) % 64 * 4;
                if start == 0 {
                    for i in (1..order.len()).rev() {
                        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                        order.swap(i, j);
                    }
                }
                let batch: Vec<_> = order[start..start + 4]
                    .iter()
                    .map(|&i| corpus.train[i].clone())
                    .collect();
                let t = Instant::now();
                assert!(model.train(&batch)?.is_finite());
                trained += t.elapsed();
            }
            if update % 256 != 0 {
                continue;
            }
            let nll = score(
                &model,
                &corpus.validation,
                seed,
                "validation",
                update,
                trained,
            )?;
            if best.as_ref().is_none_or(|(loss, ..)| nll < *loss) {
                best = Some((nll, update, trained, model.clone()));
            }
            if update == 0 || update == 1024 {
                score(&model, &corpus.test, seed, "test", update, trained)?;
            }
        }
        // Exploratory check. Use only validation loss to select the state.
        let (_, update, trained, selected) = best.unwrap();
        score(&selected, &corpus.test, seed, "selected", update, trained)?;
    }
    Ok(())
}

#[test]
fn matching_one_variant_does_not_count_as_recall() {
    let rows = corpus::build(0, 0, 64).test;
    let mut guesses: Vec<_> = rows.iter().map(|r| r[VERB]).collect();
    assert_eq!(verb_counts(&rows, &guesses), (64, 32, 32));
    for pair in guesses.chunks_exact_mut(2) {
        pair[1] = pair[0];
    }
    assert_eq!(verb_counts(&rows, &guesses), (32, 0, 0));
}
