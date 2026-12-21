#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva::{runtime::iterative::HaltingConfig, training::Sgd};
use nerva_token::{
    AttentionReadout, DeclarativeReadout, ModelSize, MultiScaleReadout, TokenModel, TokenResult,
    WindowAttentionSelection,
};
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
    readout: &DeclarativeReadout,
    policy: HaltingConfig,
) -> TokenResult<Score> {
    model.use_halting(policy)?;
    let now = Instant::now();
    let reports = model.evaluate_declarative_batch_packed(sequences, start, readout.clone())?;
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

#[derive(Clone, Copy)]
struct GeneratedScore {
    exact: usize,
    correct: usize,
}

fn generate(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    start: usize,
    readout: &DeclarativeReadout,
) -> TokenResult<GeneratedScore> {
    let mut result = GeneratedScore {
        exact: 0,
        correct: 0,
    };
    for sequence in sequences {
        let (prompt, expected) = sequence.split_at(start + 1);
        let tokens = model.greedy_declarative(prompt, expected.len(), readout.clone())?;
        let actual = &tokens[prompt.len()..];
        result.exact += usize::from(actual == expected);
        result.correct += actual.iter().zip(expected).filter(|(a, b)| a == b).count();
    }
    Ok(result)
}

fn bias_margins(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    start: usize,
    options: AttentionReadout,
) -> TokenResult<(f64, f64, usize)> {
    let mut min_bias_margin = f64::INFINITY;
    let mut min_score_gap = f64::INFINITY;
    let mut queries = 0;
    for sequence in sequences {
        let mut session = model.top_k_attention_session(options, NonZeroUsize::MIN)?;
        for (position, &token) in sequence[..sequence.len() - 1].iter().enumerate() {
            if position < start {
                session.forward(token)?;
                continue;
            }
            let (_, margin) = session.forward_with_host_attention_margin(token, start)?;
            let margin = margin.ok_or("copy source has no score margin")?;
            min_bias_margin = min_bias_margin.min(margin.bias_only_margin());
            min_score_gap = min_score_gap.min(margin.min_score_gap);
            queries += 1;
        }
    }
    Ok((min_bias_margin, min_score_gap, queries))
}

fn print_score(
    delay: usize,
    seed: u64,
    split: &str,
    policy: &str,
    result: Score,
    generated: Option<GeneratedScore>,
    margins: Option<(f64, f64, usize)>,
) {
    let (exact, correct) = generated.map_or_else(
        || (String::new(), String::new()),
        |score| (score.exact.to_string(), score.correct.to_string()),
    );
    let (bias_gap, score_gap, queries) = margins.map_or_else(
        || (String::new(), String::new(), String::new()),
        |(bias, score, count)| (bias.to_string(), score.to_string(), count.to_string()),
    );
    println!(
        "{delay},{seed},{split},{policy},{},{},{},{},{exact},{correct},{bias_gap},{score_gap},{queries}",
        result.loss, result.correct, result.tokens, result.micros,
    );
}

fn main() -> TokenResult<()> {
    let attention_prior = match std::env::args().nth(1).as_deref() {
        None => None,
        Some("--attention") => Some(0.0),
        Some("--attention-prior") => Some(8.0),
        Some(_) => return Err("expected --attention, --attention-prior or no argument".into()),
    };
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
    println!(
        "delay,seed,split,policy,loss,correct,tokens,micros,generated_exact,generated_correct,min_bias_margin,min_score_gap,margin_queries"
    );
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
            let readout = if let Some(prior) = attention_prior {
                let window = NonZeroUsize::new(data[0].len() - 1).expect("positive context");
                let options = AttentionReadout {
                    window,
                    mix: 1.0,
                    rotary_base: None,
                };
                let mut bias = vec![0.0; window.get()];
                bias[start] = prior;
                model.initialize_attention_relative_bias(bias)?;
                model.enable_trainable_attention_scales()?;
                for _ in 0..EPOCHS {
                    for batch in data[..TRAIN_END].chunks(9) {
                        model.train_batch_with_top_k_attention_on_suffix(
                            batch,
                            options,
                            NonZeroUsize::MIN,
                            start,
                        )?;
                    }
                }
                DeclarativeReadout::Attention {
                    options,
                    selection: WindowAttentionSelection::TopK(NonZeroUsize::MIN),
                }
            } else {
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
                DeclarativeReadout::MultiScale(memory)
            };
            for ((name, policy), totals) in policies.iter().zip(&mut validation) {
                let report = score(
                    &mut model,
                    &data[TRAIN_END..VALIDATION_END],
                    start,
                    &readout,
                    *policy,
                )?;
                totals.0 += report.loss;
                totals.1 += report.correct;
                print_score(delay, seed, "validation", name, report, None, None);
            }
            models.push((seed, model, readout));
        }
        let fixed = validation[0];
        let selected = validation
            .iter()
            .rposition(|&(loss, correct)| {
                loss <= fixed.0 + 0.02 * SEEDS.len() as f64 && correct >= fixed.1
            })
            .expect("fixed is always eligible");
        for (seed, mut model, readout) in models {
            for (name, policy) in [&policies[0]]
                .into_iter()
                .chain((selected != 0).then_some(&policies[selected]))
            {
                let report = score(
                    &mut model,
                    &data[VALIDATION_END..],
                    start,
                    &readout,
                    *policy,
                )?;
                let generated = generate(&mut model, &data[VALIDATION_END..], start, &readout)?;
                let margins = if let DeclarativeReadout::Attention { options, .. } = readout {
                    Some(bias_margins(
                        &mut model,
                        &data[VALIDATION_END..],
                        start,
                        options,
                    )?)
                } else {
                    None
                };
                print_score(delay, seed, "test", name, report, Some(generated), margins);
            }
        }
    }
    Ok(())
}
