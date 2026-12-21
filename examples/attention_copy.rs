#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::experiment::architecture_search::{Objectives, pareto_frontier};
use nerva_token::{AttentionReadout, ModelSize, TokenModel, TokenResult};
use std::num::NonZeroUsize;

const SEEDS: [u64; 5] = [7, 29, 71, 113, 227];
const EPOCHS: usize = 20;
const TRAIN_ROWS: usize = 54;
const VALIDATION_ROWS: usize = 12;

struct Candidate {
    keys: NonZeroUsize,
    models: Vec<(TokenModel, Score)>,
}

#[derive(Clone, Copy)]
struct Score {
    loss: f64,
    correct: usize,
    count: usize,
}

fn score(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    options: AttentionReadout,
    keys: NonZeroUsize,
    first: usize,
) -> TokenResult<Score> {
    let mut result = Score {
        loss: 0.0,
        correct: 0,
        count: 0,
    };
    for sequence in sequences {
        let mut session = model.top_k_attention_session(options, keys)?;
        for (position, pair) in sequence.windows(2).enumerate() {
            let step = session.forward(pair[0])?;
            if position >= first {
                let (predicted, maximum) = step
                    .logits
                    .iter()
                    .copied()
                    .enumerate()
                    .reduce(|best, item| if item.1 > best.1 { item } else { best })
                    .ok_or("missing vocabulary scores")?;
                let sum: f64 = step
                    .logits
                    .iter()
                    .map(|&logit| f64::from(logit - maximum).exp())
                    .sum();
                result.loss += sum.ln() + f64::from(maximum - step.logits[pair[1]]);
                result.correct += usize::from(predicted == pair[1]);
                result.count += 1;
            }
        }
    }
    Ok(result)
}

fn initial_bias(window: usize, distance: usize, prior: bool) -> Vec<f32> {
    let mut bias = vec![0.0; window];
    if prior {
        bias[distance] = 2.0;
    }
    bias
}

fn main() -> TokenResult<()> {
    let prior = match std::env::args().nth(1).as_deref() {
        None => true,
        Some("--no-prior") => false,
        Some(_) => return Err("select --no-prior or omit the option".into()),
    };
    println!("delay,seed,keys,parameters,pareto,split,targets,loss,accuracy");
    for delay in [16, 64] {
        let data = shuffled_copy_sequences(delay);
        let (train, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let first = COPY_WIDTH + delay;
        let window = NonZeroUsize::new(train[0].len() - 1).unwrap();
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: train[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        let options = AttentionReadout {
            window,
            mix: 0.5,
            rotary_base: None,
        };
        let mut initial = Vec::new();
        let mut parameters = 0;
        for seed in SEEDS {
            let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let config = model.config();
            parameters = model.execution().edges().len()
                + VOCABULARY * (config.embedding_dim + config.readout_width + 1)
                + 2
                + 3 * config.readout_width
                + window.get();
            model.initialize_attention_relative_bias(initial_bias(window.get(), first, prior))?;
            model.enable_trainable_attention_scales()?;
            initial.push(model.training_checkpoint()?);
        }
        let mut candidates = Vec::new();
        let mut objectives = Vec::new();
        for keys in [NonZeroUsize::MIN, NonZeroUsize::new(4).unwrap(), window] {
            let mut models = Vec::new();
            for checkpoint in &initial {
                let mut model = TokenModel::from_checkpoint(checkpoint)?;
                for _ in 0..EPOCHS {
                    model
                        .train_batch_with_top_k_attention_on_suffix(train, options, keys, first)?;
                }
                let validated = score(&mut model, validation, options, keys, first)?;
                models.push((model, validated));
            }
            objectives.push(Objectives {
                validation_loss: models.iter().map(|(_, score)| score.loss).sum::<f64>()
                    / models.iter().map(|(_, score)| score.count).sum::<usize>() as f64,
                resources: [parameters as u128, keys.get() as u128],
            });
            candidates.push(Candidate { keys, models });
        }
        let frontier = pareto_frontier(&objectives)?;
        for (index, candidate) in candidates.iter_mut().enumerate() {
            for (seed, (model, validation)) in SEEDS.into_iter().zip(&mut candidate.models) {
                let tested = score(model, test, options, candidate.keys, first)?;
                for (split, result) in [("validation", *validation), ("test", tested)] {
                    println!(
                        "{delay},{seed},{},{parameters},{},{split},{},{:.6},{:.6}",
                        candidate.keys,
                        frontier.contains(&index),
                        result.count,
                        result.loss / result.count as f64,
                        result.correct as f64 / result.count as f64
                    );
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
    fn ablation_preserves_bias_shape_and_removes_only_the_hint() {
        assert_eq!(initial_bias(4, 2, true), [0.0, 0.0, 2.0, 0.0]);
        assert_eq!(initial_bias(4, 2, false), [0.0; 4]);
    }

    #[test]
    fn copy_prior_distance_points_to_payload_on_each_scored_step() {
        for delay in [16, 64] {
            for sequence in shuffled_copy_sequences(delay) {
                let first = COPY_WIDTH + delay;
                for (query, pair) in sequence.windows(2).enumerate().skip(first) {
                    assert_eq!(sequence[query - first], pair[1]);
                }
            }
        }
    }
}
