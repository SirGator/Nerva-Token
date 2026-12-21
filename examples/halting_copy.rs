#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::{runtime::iterative::HaltingConfig, training::Sgd};
use nerva_token::{ModelSize, MultiScaleReadout, TokenModel, TokenResult};
use std::{num::NonZeroUsize, time::Instant};

const MAX_STEPS: u32 = 4;
const SEEDS: [u64; 3] = [11, 37, 91];
const TOLERANCES: [f32; 3] = [0.01, 0.05, 0.1];
const EPOCHS: usize = 20;
const TRAIN_END: usize = 54;
const VALIDATION_END: usize = 66;

#[derive(Clone, Copy)]
struct Score {
    loss: f64,
    correct: usize,
    tokens: usize,
    micros: u128,
}

fn score(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    start: usize,
    memory: &MultiScaleReadout,
    policy: HaltingConfig,
) -> TokenResult<Score> {
    model.use_halting(policy)?;
    let now = Instant::now();
    let reports =
        model.evaluate_declarative_batch_packed(sequences, start, Some(memory.clone()))?;
    let micros = now.elapsed().as_micros();
    let tokens = reports.iter().map(|(report, _)| report.tokens).sum();
    Ok(Score {
        loss: reports
            .iter()
            .map(|(report, _)| f64::from(report.loss) * report.tokens as f64)
            .sum::<f64>()
            / tokens as f64,
        correct: reports.iter().map(|(_, correct)| correct).sum(),
        tokens,
        micros,
    })
}

fn print_score(delay: usize, seed: u64, split: &str, policy: &str, result: Score) {
    println!(
        "{delay},{seed},{split},{policy},{},{},{},{}",
        result.loss, result.correct, result.tokens, result.micros,
    );
}

fn main() -> TokenResult<()> {
    let memory = MultiScaleReadout {
        retentions: vec![0.75, 0.99],
        mix: 0.35,
    };
    let mut policies = vec![("fixed".to_owned(), HaltingConfig::fixed(MAX_STEPS))];
    policies.extend(TOLERANCES.map(|tolerance| {
        (
            format!("tol-{tolerance}"),
            HaltingConfig::convergence(1, MAX_STEPS, tolerance),
        )
    }));
    println!("delay,seed,split,policy,loss,correct,tokens,micros");
    for delay in [4, 16] {
        let data = shuffled_copy_sequences(delay);
        let start = COPY_WIDTH + delay;
        let mut models = Vec::new();
        let mut validation = vec![(0.0, 0); policies.len()];
        for seed in SEEDS {
            let mut model = TokenModel::from_size_with_seed(
                ModelSize {
                    neurons: 32,
                    layers: 4,
                    degree: 4,
                    steps: u64::from(MAX_STEPS),
                    context_length: data[0].len() as u64,
                    vocabulary_size: VOCABULARY as u64,
                },
                seed,
            )?
            .into_model();
            let mut memory = memory.clone();
            let rate = Sgd::new(0.1)?;
            let tape_budget = NonZeroUsize::new(9 * (data[0].len() - 1) * MAX_STEPS as usize)
                .expect("positive tape budget");
            for _ in 0..EPOCHS {
                for batch in data[..TRAIN_END].chunks(9) {
                    model.train_batch_with_memory_on_suffix(
                        batch,
                        &mut memory,
                        rate,
                        tape_budget,
                        start,
                    )?;
                }
            }
            for ((name, policy), totals) in policies.iter().zip(&mut validation) {
                let report = score(
                    &mut model,
                    &data[TRAIN_END..VALIDATION_END],
                    start,
                    &memory,
                    *policy,
                )?;
                totals.0 += report.loss;
                totals.1 += report.correct;
                print_score(delay, seed, "validation", name, report);
            }
            models.push((seed, model, memory));
        }
        let fixed = validation[0];
        let selected = validation
            .iter()
            .rposition(|&(loss, correct)| {
                loss <= fixed.0 + 0.02 * SEEDS.len() as f64 && correct >= fixed.1
            })
            .expect("fixed is always eligible");
        for (seed, mut model, memory) in models {
            for index in 0..=selected {
                if index != 0 && index != selected {
                    continue;
                }
                let (name, policy) = &policies[index];
                let report = score(&mut model, &data[VALIDATION_END..], start, &memory, *policy)?;
                print_score(delay, seed, "test", name, report);
            }
        }
    }
    Ok(())
}
