#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::experiment::architecture_search::{Objectives, pareto_frontier};
use nerva_token::{AttentionReadout, DiscardedMassBudget, ModelSize, TokenModel, TokenResult};
use std::num::NonZeroUsize;

const SEEDS: [u64; 5] = [7, 29, 71, 113, 227];
const EPOCHS: usize = 20;
const TRAIN_ROWS: usize = 54;
const VALIDATION_ROWS: usize = 12;

#[derive(Clone, Copy)]
enum Selection {
    Count(NonZeroUsize),
    Mass(f64),
}

impl Selection {
    fn max_keys(self, window: NonZeroUsize) -> usize {
        match self {
            Self::Count(keys) => keys.get(),
            Self::Mass(_) => window.get(),
        }
    }

    fn label(self, window: NonZeroUsize, extended: bool) -> String {
        match self {
            Self::Count(keys) if !extended => keys.to_string(),
            Self::Count(keys) if keys == window => "dense".into(),
            Self::Count(keys) => format!("top-{keys}"),
            Self::Mass(limit) => format!("mass-{limit}"),
        }
    }
}

struct Candidate {
    selection: Selection,
    models: Vec<(TokenModel, Score)>,
}

#[derive(Clone, Copy)]
struct Score {
    loss: f64,
    correct: usize,
    count: usize,
    selected_keys: usize,
}

fn score(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    options: AttentionReadout,
    selection: Selection,
    first: usize,
) -> TokenResult<Score> {
    let mut result = Score {
        loss: 0.0,
        correct: 0,
        count: 0,
        selected_keys: 0,
    };
    for sequence in sequences {
        let mut session = match selection {
            Selection::Count(keys) => model.top_k_attention_session(options, keys)?,
            Selection::Mass(limit) => model.mass_attention_session(
                options,
                DiscardedMassBudget::new(limit).expect("configured mass budget"),
            )?,
        };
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
                result.selected_keys += session
                    .last_host_attention_keys()
                    .ok_or("expected an active host attention query")?;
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
    let mut prior = true;
    let mut extended = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--no-prior" => prior = false,
            "--mass-budgets" => extended = true,
            _ => return Err("select --no-prior, --mass-budgets, or both".into()),
        }
    }
    if extended {
        println!(
            "delay,seed,selection,max_keys,parameters,pareto,split,targets,loss,accuracy,mean_selected_keys"
        );
    } else {
        println!("delay,seed,keys,parameters,pareto,split,targets,loss,accuracy");
    }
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
        let mut selections = [NonZeroUsize::MIN, NonZeroUsize::new(4).unwrap(), window]
            .map(Selection::Count)
            .to_vec();
        if extended {
            selections.extend([0.1, 0.35, 0.7].map(Selection::Mass));
        }
        for selection in selections {
            let mut models = Vec::new();
            for checkpoint in &initial {
                let mut model = TokenModel::from_checkpoint(checkpoint)?;
                for _ in 0..EPOCHS {
                    match selection {
                        Selection::Count(keys) => {
                            model.train_batch_with_top_k_attention_on_suffix(
                                train, options, keys, first,
                            )?;
                        }
                        Selection::Mass(limit) => {
                            model.train_batch_with_mass_attention_on_suffix(
                                train,
                                options,
                                DiscardedMassBudget::new(limit).expect("configured mass budget"),
                                first,
                            )?;
                        }
                    }
                }
                let validated = score(&mut model, validation, options, selection, first)?;
                models.push((model, validated));
            }
            objectives.push(Objectives {
                validation_loss: models.iter().map(|(_, score)| score.loss).sum::<f64>()
                    / models.iter().map(|(_, score)| score.count).sum::<usize>() as f64,
                resources: [
                    parameters as u128,
                    if extended {
                        // Every candidate is evaluated on the same number
                        // of targets across validation seeds.
                        models
                            .iter()
                            .map(|(_, score)| score.selected_keys as u128)
                            .sum()
                    } else {
                        selection.max_keys(window) as u128
                    },
                ],
            });
            candidates.push(Candidate { selection, models });
        }
        let frontier = pareto_frontier(&objectives)?;
        for (index, candidate) in candidates.iter_mut().enumerate() {
            for (seed, (model, validation)) in SEEDS.into_iter().zip(&mut candidate.models) {
                let tested = score(model, test, options, candidate.selection, first)?;
                for (split, result) in [("validation", *validation), ("test", tested)] {
                    let label = candidate.selection.label(window, extended);
                    let selection = if extended {
                        format!("{label},{}", candidate.selection.max_keys(window))
                    } else {
                        label
                    };
                    let measured = if extended {
                        format!(",{:.6}", result.selected_keys as f64 / result.count as f64)
                    } else {
                        String::new()
                    };
                    println!(
                        "{delay},{seed},{selection},{parameters},{},{split},{},{:.6},{:.6}{measured}",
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
