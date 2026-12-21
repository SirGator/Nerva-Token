#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::training::Sgd;
use nerva_token::{ModelSize, MultiScaleReadout, TokenModel, TokenResult};
use std::num::NonZeroUsize;

const SEEDS: [u64; 5] = [7, 29, 71, 113, 227];
const DELAYS: [usize; 3] = [0, 16, 64];
const TRAIN_ROWS: usize = 54;
const VALIDATION_ROWS: usize = 12;
const EPOCHS: usize = 20;

fn main() -> TokenResult<()> {
    let epochs = std::env::args()
        .nth(1)
        .map_or(Ok(EPOCHS), |value| value.parse::<usize>())?;
    println!(
        "delay,seed,variant,updates,parameters,context_state_floats,split,targets,loss,accuracy,fast_retention,slow_retention"
    );
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let first = COPY_WIDTH + delay;
        let tape_budget = NonZeroUsize::new(train[0].len() - 1).unwrap();
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: train[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let backbone = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let config = backbone.config();
            let parameters = backbone.execution().edges().len()
                + VOCABULARY * (config.embedding_dim + config.readout_width + 1)
                + 2; // The continuous cell's shared memory and bias.
            let checkpoint = backbone.training_checkpoint()?;
            for (variant, mix) in [("baseline", 0.0), ("multiscale", 0.35)] {
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let mut options = MultiScaleReadout {
                    mix,
                    retentions: vec![0.9, 0.99],
                };
                let rate = Sgd::new(0.1)?;
                for _ in 0..epochs {
                    model.train_batch_with_memory_on_suffix(
                        train,
                        &mut options,
                        rate,
                        tape_budget,
                        first,
                    )?;
                }
                let scales = if mix == 0.0 {
                    0
                } else {
                    options.retentions.len()
                };
                let count = parameters + scales;
                let state = scales * model.config().readout_width;
                for (split, sequences) in [("validation", validation), ("test", test)] {
                    let mut loss = 0.0;
                    let mut correct = 0;
                    let mut targets = 0;
                    for sequence in sequences {
                        let (report, hits) =
                            model.evaluate_memory_suffix(sequence, options.clone(), first)?;
                        loss += f64::from(report.loss) * report.tokens as f64;
                        targets += report.tokens;
                        correct += hits;
                    }
                    println!(
                        "{delay},{seed},{variant},{epochs},{count},{state},{split},{targets},{:.6},{:.6},{:.6},{:.6}",
                        loss / targets as f64,
                        correct as f64 / targets as f64,
                        options.retentions[0],
                        options.retentions[1],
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
    use std::collections::BTreeSet;

    #[test]
    fn splits_are_disjoint_and_delayed_targets_match_payloads() {
        let payloads = |delay| {
            let data = shuffled_copy_sequences(delay);
            let first_target = COPY_WIDTH + delay + 1;
            data.into_iter()
                .map(|sequence| {
                    assert_eq!(&sequence[..COPY_WIDTH], &sequence[first_target..]);
                    sequence[..COPY_WIDTH].to_vec()
                })
                .collect::<Vec<_>>()
        };
        let original = payloads(DELAYS[0]);
        assert_eq!(
            original.iter().collect::<BTreeSet<_>>().len(),
            original.len()
        );
        assert_eq!(original.len() - TRAIN_ROWS - VALIDATION_ROWS, 15);
        for delay in DELAYS {
            assert_eq!(payloads(delay), original);
        }
    }
}
