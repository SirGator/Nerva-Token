//! Controlled read-only filler positions with matching train and intervention arms.

use super::{
    COPY_WIDTH, TRAIN_ROWS, VALIDATION_ROWS, VOCABULARY, grouped_retention::score_with,
    shuffled_copy_sequences,
};
use nerva::{
    framework::mechanism::{AssociationProjectionShape, LinearAssociationProjection},
    training::Sgd,
};
use nerva_token::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeReadout,
    AssociativeTrainingRates, AssociativeWriteRule, ModelSize, TokenModel, TokenResult,
};
use std::{num::NonZeroUsize, time::Instant};

const UPDATES: usize = 64;
const DELAYS: [usize; 2] = [64, 256];
const ALL: [bool; VOCABULARY] = [true; VOCABULARY];
const NO_FILLER: [bool; VOCABULARY] = [true, true, true, false];

pub(super) fn run() -> TokenResult<()> {
    println!(
        "delay,seed,addressing,train_policy,eval_policy,updates,matrix_floats,address_coefficients,train_targets,train_seconds,split,examples,exact,first_correct,generated_correct,teacher_forced_correct,swapped_exact,first_loss,swap_margin"
    );
    let rates = AssociativeTrainingRates {
        addresses: Some(Sgd::new(0.3)?),
        ..AssociativeTrainingRates::default()
    };
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, unseen) = data.split_at(TRAIN_ROWS);
        let (validation, test) = unseen.split_at(VALIDATION_ROWS);
        let prompt_len = COPY_WIDTH + delay + 1;
        let limit = NonZeroUsize::new(data[0].len() - 1).expect("a target sequence");
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 2,
            context_length: data[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in [7, 29, 71] {
            let checkpoint = TokenModel::from_size_with_seed(size, seed)?
                .into_model()
                .training_checkpoint()?;
            let policies = [("full", &ALL), ("no-filler", &NO_FILLER)];
            for (addressing, separate) in [("shared", false), ("separate", true)] {
                for (train_policy, train_mask) in policies {
                    let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                    let width =
                        NonZeroUsize::new(model.config().readout_width).expect("readout features");
                    let shape = AssociationProjectionShape {
                        input: width,
                        output: width,
                    };
                    let matrix = shape.coefficient_count()?;
                    let identity = LinearAssociationProjection::new(
                        shape,
                        (0..matrix)
                            .map(|i| f32::from(i / width == i % width))
                            .collect(),
                    )?;
                    let address_coefficients = matrix * (1 + usize::from(separate));
                    let mut readout = AddressedAssociativeReadout {
                        options: AssociativeReadout {
                            retention: 0.995,
                            mix: 0.5,
                            write_rule: AssociativeWriteRule::Delta,
                        },
                        addresses: AssociativeAddresses::Linear {
                            query: separate.then(|| identity.clone()),
                            key: identity,
                        },
                        gate: None,
                    };
                    let start = Instant::now();
                    let mut targets = 0;
                    for _ in 0..UPDATES {
                        targets += model
                            .train_batch_with_masked_associative_memory_on_suffix(
                                train,
                                &mut readout,
                                rates,
                                limit,
                                prompt_len - 1,
                                train_mask,
                            )?
                            .tokens;
                    }
                    let seconds = start.elapsed().as_secs_f64();
                    if targets != UPDATES * TRAIN_ROWS * COPY_WIDTH {
                        return Err("unequal masked-write training budget".into());
                    }
                    for (eval_policy, eval_mask) in policies {
                        for (split, cases) in [("validation", validation), ("test", test)] {
                            let result = score_with(
                                &mut model,
                                cases,
                                prompt_len,
                                |model, prompt| {
                                    model
                                        .masked_associative_memory_session(
                                            readout.clone(),
                                            eval_mask,
                                        )?
                                        .greedy(prompt, COPY_WIDTH)
                                },
                                |model, sequence| {
                                    model
                                        .masked_associative_memory_session(
                                            readout.clone(),
                                            eval_mask,
                                        )?
                                        .score_suffix(sequence, prompt_len - 1)
                                },
                            )?;
                            let cases = cases.len();
                            println!(
                                "{delay},{seed},{addressing},{train_policy},{eval_policy},{UPDATES},{matrix},{address_coefficients},{targets},{seconds:.6},{split},{cases},{},{},{},{},{},{:.9},{:.9}",
                                result.exact,
                                result.first_correct,
                                result.generated_correct,
                                result.teacher_forced_correct,
                                result.swapped_exact,
                                result.first_loss / cases as f64,
                                result.swap_margin / cases as f64,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
