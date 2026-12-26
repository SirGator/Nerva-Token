//! H88. Reorder identical short and long minibatches during H86 D training.
use super::*;

const CALIBRATION: usize = 8;
const BLOCKS: usize = 4;
const BATCH: usize = 25; // five stories, each with five observed pairs
const LENGTHS: [usize; 4] = [16, 16, 64, 64];

#[derive(Debug, Clone, Copy)]
enum Order {
    Random,
    Curriculum,
    Interleaved,
    Reverse,
}

impl Order {
    const ALL: [Self; 4] = [
        Self::Random,
        Self::Curriculum,
        Self::Interleaved,
        Self::Reverse,
    ];

    fn schedule(self, seed: u64) -> [[usize; 4]; BLOCKS] {
        let mut rng = SplitMix64::new(seed + 88000);
        std::array::from_fn(|_| {
            let ids = match self {
                Self::Random => {
                    let mut ids = [0, 1, 2, 3];
                    for i in (1..4).rev() {
                        ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                    }
                    ids
                }
                Self::Curriculum => [0, 1, 2, 3],
                Self::Interleaved => [0, 2, 1, 3],
                Self::Reverse => [2, 3, 0, 1],
            };
            let mut sorted = ids;
            sorted.sort_unstable();
            assert_eq!(sorted, [0, 1, 2, 3]);
            ids
        })
    }
}

// H86 trials order is immediate, short and long. Only the readout corpus
// contains the immediate rows. A block always uses the same ten stories.
fn batch(data: &[Trial], block: usize, id: usize) -> &[Trial] {
    assert_eq!(data.len(), 5 + BLOCKS * 4 * BATCH);
    let offset = 5 + ((id / 2 * BLOCKS + block) * 2 + id % 2) * BATCH;
    let group = &data[offset..offset + BATCH];
    assert!(group.iter().all(|t| t.input.len() == 15 + LENGTHS[id]));
    group
}

fn tokens(data: &[Trial]) -> usize {
    data.iter().map(|t| t.input.len()).sum()
}

pub(crate) fn run(seed: u64, pair: usize) -> TokenResult<()> {
    if pair >= SEASONS.len() * ANIMALS.len() {
        return Err("expected omitted pair index in 0..6".into());
    }
    let (s, a) = (pair / ANIMALS.len(), pair % ANIMALS.len());
    let prefix = format!("{seed}\t{}\t{}", SEASONS[s], ANIMALS[a]);
    let corpus = distinct_stories(216);
    let calibration = trials(&corpus[..CALIBRATION], (s, a));
    let data = trials(&corpus[CALIBRATION..48], (s, a));
    let test = &corpus[192..];
    let drawn = draw(8810);
    let fit_tokens = tokens(&calibration);
    let rule = fast(write_gate()?);
    println!(
        "seed\tseason\tanimal\tarm\tblock\torder\tgradient_tokens\tfit_tokens\tloss\tfiller\tstory\tgenerated"
    );
    for arm in Order::ALL {
        let mut model =
            TokenModel::from_size_with_learning_rates(size(128), seed, 1e-4, 1e-3)?.into_model();
        let mut gradient_tokens = 0;
        let schedule = arm.schedule(seed);
        for block in 0..=BLOCKS {
            let mut order = String::new();
            if block == 0 {
                order.push('-');
            } else {
                for id in schedule[block - 1] {
                    order.push(char::from(b'0' + id as u8));
                    let batch = batch(&data, block - 1, id);
                    let inputs: Vec<_> = batch.iter().map(|t| t.input.clone()).collect();
                    let solution = solve(&mut model, batch)?;
                    model.train_activity_batch(rule, &inputs, &solution.gradients)?;
                    gradient_tokens += tokens(batch);
                }
            }
            // The common calibration head sees no test cases or future batches.
            // Neither its predictions nor its gradients enter further updates.
            let solution = solve(&mut model, &calibration)?;
            for (filler, texts) in [("Balanced", test), ("Drawn", drawn.as_slice())] {
                for (i, story) in texts.iter().enumerate() {
                    let mut stream = prompt(&mut model, Arm::Fast, &beginning(s, a), story)?;
                    let words = generate(&mut stream, &solution.head)?
                        .map(|w| WORDS[w])
                        .join(" ");
                    println!(
                        "{prefix}\t{arm:?}\t{block}\t{order}\t{gradient_tokens}\t{fit_tokens}\t{}\t{filler}\t{i}\t{words}",
                        solution.loss
                    );
                }
            }
        }
        assert_eq!(gradient_tokens, tokens(&data[5..]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_only_permute_the_same_batches_at_equal_token_counts() {
        let corpus = distinct_stories(216);
        let mut orders = BTreeSet::new();
        for seed in 12801..=12810 {
            orders.extend(Order::Random.schedule(seed));
        }
        assert!(orders.len() > 4);
        for omitted in (0..2).flat_map(|s| (0..3).map(move |a| (s, a))) {
            let calibration = trials(&corpus[..CALIBRATION], omitted);
            let data = trials(&corpus[CALIBRATION..48], omitted);
            assert_eq!(tokens(&calibration), 4475);
            assert!(
                calibration
                    .iter()
                    .chain(&data)
                    .all(|t| t.input[..8] != beginning(omitted.0, omitted.1))
            );
            let expected: BTreeSet<_> = data[5..].iter().map(|t| &t.input).collect();
            assert_eq!(expected.len(), 400);
            for order in Order::ALL {
                let mut seen = BTreeSet::new();
                for (i, ids) in order.schedule(12801).into_iter().enumerate() {
                    let mut n = 0;
                    for id in ids {
                        let group = batch(&data, i, id);
                        n += tokens(group);
                        assert_eq!(group.iter().map(|t| t.weight).sum::<usize>(), 60);
                        for trial in group {
                            assert!(seen.insert(&trial.input));
                        }
                    }
                    assert_eq!(n, 5500);
                }
                assert_eq!(seen, expected);
            }
        }
    }

    #[test]
    fn test_texts_are_disjoint_from_training_and_earlier_tests() {
        let corpus = distinct_stories(216);
        let mut seen: BTreeSet<_> = corpus[..192]
            .iter()
            .cloned()
            .chain(with_replacement())
            .chain(draw(8610))
            .collect();
        for text in corpus[192..].iter().chain(&draw(8810)) {
            assert!(seen.insert(text.clone()));
        }
    }
}
