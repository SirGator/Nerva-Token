//! E-34, context order with equal input and target frequencies.
use super::experiment::{CONTEXT, Predictor, log_loss, top};
use nerva_token::{SplitMix64, TokenResult, Tokenizer};
use std::collections::BTreeSet;

pub(super) const CELLS: usize = 128;
const SEEDS: [u64; 3] = [113, 157, 211];
const CHECKPOINTS: [usize; 4] = [0, 32, 96, 384];
const BATCH: usize = 4;
const TRAIN_FILLERS: usize = CHECKPOINTS[3] / BATCH;
const SEEN: usize = CHECKPOINTS[1] / BATCH;
const FRESH: usize = 64;

#[derive(Clone, Copy)]
enum World {
    Forward,
    Reverse,
    Null,
}

impl World {
    fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Reverse => "reverse",
            Self::Null => "null",
        }
    }

    fn batch(self, [first, second]: &[Vec<usize>; 2], [x, y]: [usize; 2]) -> Vec<Vec<usize>> {
        let targets = match self {
            Self::Forward => [x, y, x, y],
            Self::Reverse => [y, x, y, x],
            Self::Null => [x, y, y, x],
        };
        [first, second, first, second]
            .into_iter()
            .zip(targets)
            .map(|(prefix, target)| {
                let mut row = prefix.clone();
                row.push(target);
                row
            })
            .collect()
    }
}

fn fillers() -> Vec<String> {
    let mut rng = SplitMix64::new(3400);
    let mut seen = BTreeSet::new();
    let mut data = Vec::new();
    while data.len() < TRAIN_FILLERS + FRESH {
        let filler: String = (0..5)
            .map(|_| char::from(b'c' + (rng.next_u64() % 21) as u8))
            .collect();
        if seen.insert(filler.clone()) {
            data.push(filler);
        }
    }
    data
}

fn prefixes(
    tokenizer: &Tokenizer,
    filler: &str,
    [a, b]: [&str; 2],
) -> TokenResult<[Vec<usize>; 2]> {
    let pair = [
        tokenizer.encode(&format!("{filler}{a}"))?,
        tokenizer.encode(&format!("{filler}{b}"))?,
    ];
    assert!(pair.iter().all(|prefix| prefix.len() == CONTEXT));
    Ok(pair)
}

struct PairMetrics {
    contrast: f64,
    forward_hits: usize,
    reverse_hits: usize,
    ties: usize,
    forward_nll: f64,
    reverse_nll: f64,
}

fn score(first: &[f32], second: &[f32], [x, y]: [usize; 2]) -> TokenResult<PairMetrics> {
    let first_winner = top(first)?;
    let second_winner = top(second)?;
    let a = f64::from(first[x]) - f64::from(first[y]);
    let b = f64::from(second[x]) - f64::from(second[y]);
    Ok(PairMetrics {
        contrast: (a - b) / 2.0,
        forward_hits: usize::from(a > 0.0) + usize::from(b < 0.0),
        reverse_hits: usize::from(a < 0.0) + usize::from(b > 0.0),
        ties: usize::from(a == 0.0) + usize::from(b == 0.0),
        forward_nll: (log_loss(first, first_winner, x) + log_loss(second, second_winner, y)) / 2.0,
        reverse_nll: (log_loss(first, first_winner, y) + log_loss(second, second_winner, x)) / 2.0,
    })
}

pub(super) fn run<M: Predictor>(
    tokenizer: &Tokenizer,
    load: impl Fn(u64) -> TokenResult<M>,
) -> TokenResult<()> {
    let data = fillers();
    let targets: [usize; 2] = tokenizer.encode("xy")?.try_into().unwrap();
    println!(
        "pattern\tseed\tworld\tlabels\tsplit\tfiller\tcontrast\tforward_hits\treverse_hits\tties\tforward_nll\treverse_nll"
    );
    for (pattern, suffixes) in [("same_end", ["ab?", "ba?"]), ("last_cue", ["?ab", "?ba"])] {
        let pairs = data
            .iter()
            .map(|filler| prefixes(tokenizer, filler, suffixes))
            .collect::<TokenResult<Vec<_>>>()?;
        for seed in SEEDS {
            for world in [World::Forward, World::Reverse, World::Null] {
                let mut model = load(seed)?;
                let mut trained = 0;
                for labels in CHECKPOINTS {
                    for pair in &pairs[trained..labels / BATCH] {
                        model.fit(&world.batch(pair, targets))?;
                    }
                    trained = labels / BATCH;
                    for (split, indices) in
                        [("seen", 0..SEEN), ("fresh", TRAIN_FILLERS..data.len())]
                    {
                        for i in indices {
                            let [first, second] = &pairs[i];
                            let first = model.predict(first)?;
                            let second = model.predict(second)?;
                            let result = score(&first, &second, targets)?;
                            println!(
                                "{pattern}\t{seed}\t{}\t{labels}\t{split}\t{}\t{:.14e}\t{}\t{}\t{}\t{:.14e}\t{:.14e}",
                                world.name(),
                                data[i],
                                result.contrast,
                                result.forward_hits,
                                result.reverse_hits,
                                result.ties,
                                result.forward_nll,
                                result.reverse_nll,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_frequencies_agree_and_null_crosses_every_pair() {
        let pair = [vec![0, 1, 2], vec![1, 0, 2]];
        let x = 3;
        let y = 4;
        for (world, expected) in [
            (World::Forward, [x, y, x, y]),
            (World::Reverse, [y, x, y, x]),
            (World::Null, [x, y, y, x]),
        ] {
            let rows = world.batch(&pair, [x, y]);
            assert_eq!(rows.len(), 4);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(&row[..3], &pair[i % 2]);
                assert_eq!(row[3], expected[i]);
            }
        }
    }

    #[test]
    fn contrast_cancels_frequency_bias_and_does_not_imply_two_hits() -> TokenResult<()> {
        let conflict = score(&[3.0, 0.0], &[2.0, 1.0], [0, 1])?;
        assert_eq!(conflict.contrast, 1.0);
        assert_eq!(conflict.forward_hits, 1);
        assert!((conflict.reverse_nll - conflict.forward_nll - 1.0).abs() < 1e-12);
        let tie = score(&[2.0, 2.0], &[0.0, 0.0], [0, 1])?;
        assert_eq!((tie.forward_hits, tie.reverse_hits, tie.ties), (0, 0, 2));
        assert_eq!(score(&[3.0, 1.0], &[5.0, 3.0], [0, 1])?.contrast, 0.0);
        Ok(())
    }
}
