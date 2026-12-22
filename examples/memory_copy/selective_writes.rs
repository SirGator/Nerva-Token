//! Delayed recall with full, fixed soft and learned associative writes.

use super::{
    COPY_WIDTH, TRAIN_ROWS, VALIDATION_ROWS, VOCABULARY, grouped_retention::score,
    shuffled_copy_sequences,
};
use nerva::training::Sgd;
use nerva_token::{
    AssociativeReadout, AssociativeWriteGate, AssociativeWriteRule, DeclarativeReadout,
    GatedAssociativeReadout, ModelSize, TokenModel, TokenResult,
};
use std::{num::NonZeroUsize, time::Instant};

const SEEDS: [u64; 3] = [7, 29, 71];
const DELAYS: [usize; 2] = [64, 256];
const UPDATES: usize = 64;

fn mean_write_strengths(
    model: &mut TokenModel,
    examples: &[Vec<usize>],
    prompt_len: usize,
    gate: &AssociativeWriteGate,
) -> TokenResult<(f64, f64)> {
    let mut payload = 0.0;
    let mut filler = 0.0;
    for row in examples {
        model.reset_state()?;
        for (index, &token) in row[..prompt_len].iter().enumerate() {
            let step = model.forward(token)?;
            let strength = f64::from(gate.write_strength(&step.features)?);
            if index < COPY_WIDTH {
                payload += strength;
            } else {
                filler += strength;
            }
        }
    }
    Ok((
        payload / (examples.len() * COPY_WIDTH) as f64,
        filler / (examples.len() * (prompt_len - COPY_WIDTH)) as f64,
    ))
}

pub(super) fn run() -> TokenResult<()> {
    let key_projection = NonZeroUsize::MIN.into();
    println!(
        "delay,seed,arm,updates,matrix_floats,train_targets,train_seconds,split,examples,exact,first_correct,generated_correct,teacher_forced_correct,swapped_exact,first_loss,swap_margin,payload_strength,filler_strength"
    );
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, unseen) = data.split_at(TRAIN_ROWS);
        let (validation, test) = unseen.split_at(VALIDATION_ROWS);
        let prompt_len = COPY_WIDTH + delay + 1;
        let tape_budget = NonZeroUsize::new(data[0].len() - 1).expect("a target sequence");
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 2,
            context_length: data[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let checkpoint = TokenModel::from_size_with_seed(size, seed)?
                .into_model()
                .training_checkpoint()?;
            for (arm, initial_bias, gate_rate) in [
                ("full", 20.0, None),
                ("fixed-half", 0.0, None),
                ("learned", 0.0, Some(0.3)),
            ] {
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let width = model.config().readout_width;
                let mut readout = GatedAssociativeReadout {
                    options: AssociativeReadout {
                        retention: 0.995,
                        mix: 0.5,
                        write_rule: AssociativeWriteRule::Delta,
                    },
                    key_projection,
                    gate: AssociativeWriteGate {
                        weights: vec![0.0; width],
                        bias: initial_bias,
                    },
                };
                // This gate's sigmoid rounds to exactly one in the f32 memory path.
                debug_assert!(
                    arm != "full" || readout.gate.write_strength(&vec![0.0; width])? == 1.0
                );
                let gate_optimizer = gate_rate.map(Sgd::new).transpose()?;
                let start = Instant::now();
                let mut tokens = 0;
                for _ in 0..UPDATES {
                    let report = model.train_batch_with_gated_associative_memory_on_suffix(
                        train,
                        &mut readout,
                        None,
                        gate_optimizer,
                        tape_budget,
                        prompt_len - 1,
                    )?;
                    tokens += report.tokens;
                }
                let seconds = start.elapsed().as_secs_f64();
                if tokens != UPDATES * TRAIN_ROWS * COPY_WIDTH {
                    return Err("selective write arm trained on a different target budget".into());
                }
                let gate = readout.gate.clone();
                let context = DeclarativeReadout::GatedAssociative(readout);
                let matrix = width * key_projection.encoded_width(width);
                for (split, cases) in [("validation", validation), ("test", test)] {
                    let result = score(&mut model, cases, prompt_len, &context)?;
                    let (payload, filler) =
                        mean_write_strengths(&mut model, cases, prompt_len, &gate)?;
                    let cases = cases.len();
                    println!(
                        "{delay},{seed},{arm},{UPDATES},{matrix},{tokens},{seconds:.6},{split},{cases},{},{},{},{},{},{:.9},{:.9},{payload:.9},{filler:.9}",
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
    Ok(())
}
