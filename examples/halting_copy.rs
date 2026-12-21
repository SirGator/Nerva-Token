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

#[derive(Clone, Copy)]
struct AttentionDiagnostics {
    min_bias_margin: f64,
    min_score_gap: f64,
    queries: usize,
    iterations: u64,
    tokens: usize,
}

fn diagnose_attention(
    model: &mut TokenModel,
    sequences: &[Vec<usize>],
    start: usize,
    options: AttentionReadout,
) -> TokenResult<AttentionDiagnostics> {
    let mut result = AttentionDiagnostics {
        min_bias_margin: f64::INFINITY,
        min_score_gap: f64::INFINITY,
        queries: 0,
        iterations: 0,
        tokens: 0,
    };
    for sequence in sequences {
        let mut session = model.top_k_attention_session(options, NonZeroUsize::MIN)?;
        for (position, &token) in sequence[..sequence.len() - 1].iter().enumerate() {
            let step = if position < start {
                session.forward(token)?
            } else {
                let (step, margin) = session.forward_with_host_attention_margin(token, start)?;
                let margin = margin.ok_or("copy source has no score margin")?;
                result.min_bias_margin = result.min_bias_margin.min(margin.bias_only_margin());
                result.min_score_gap = result.min_score_gap.min(margin.min_score_gap);
                result.queries += 1;
                step
            };
            result.iterations += u64::from(step.steps);
            result.tokens += 1;
        }
    }
    Ok(result)
}

fn print_score(
    delay: usize,
    seed: u64,
    split: &str,
    policy: &str,
    result: Score,
    generated: Option<GeneratedScore>,
    margins: Option<AttentionDiagnostics>,
) {
    let (exact, correct) = generated.map_or_else(
        || (String::new(), String::new()),
        |score| (score.exact.to_string(), score.correct.to_string()),
    );
    let diagnostics = margins.map_or_else(
        || ",,,,".to_owned(),
        |report| {
            format!(
                "{},{},{},{},{}",
                report.min_bias_margin,
                report.min_score_gap,
                report.queries,
                report.iterations,
                report.tokens
            )
        },
    );
    println!(
        "{delay},{seed},{split},{policy},{},{},{},{},{exact},{correct},{diagnostics}",
        result.loss, result.correct, result.tokens, result.micros,
    );
}

fn transfer(
    model: &mut TokenModel,
    seed: u64,
    training_delay: usize,
    name: &str,
    policy: HaltingConfig,
    options: AttentionReadout,
    readout: &DeclarativeReadout,
) -> TokenResult<()> {
    let learned_bias = model.attention_relative_bias().to_vec();
    for delay in [0, 8, 12, 18] {
        let start = COPY_WIDTH + delay;
        let data = shuffled_copy_sequences(delay);
        let test = &data[VALIDATION_END..];
        let mut shifted_bias = learned_bias.clone();
        shifted_bias.swap(COPY_WIDTH + training_delay, start);
        for (split, bias) in [
            ("transfer-frozen", &learned_bias),
            ("transfer-shifted", &shifted_bias),
        ] {
            model.initialize_attention_relative_bias(bias.clone())?;
            let report = score(model, test, start, readout, policy)?;
            let generated = generate(model, test, start, readout)?;
            let margins = diagnose_attention(model, test, start, options)?;
            print_score(
                delay,
                seed,
                split,
                name,
                report,
                Some(generated),
                Some(margins),
            );
        }
    }
    model.initialize_attention_relative_bias(learned_bias)?;
    Ok(())
}

fn main() -> TokenResult<()> {
    let mut attention_prior = None;
    let mut depth_ablation = false;
    let mut delay_transfer = false;
    let mut mixed_delays = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--attention" => attention_prior = Some(0.0),
            "--attention-prior" => attention_prior = Some(8.0),
            "--depth-ablation" => depth_ablation = true,
            "--delay-transfer" => delay_transfer = true,
            "--mixed-delays" => mixed_delays = true,
            _ => return Err(format!("unknown benchmark option {argument}").into()),
        }
    }
    if delay_transfer && attention_prior != Some(8.0) {
        return Err("--delay-transfer requires --attention-prior".into());
    }
    if mixed_delays && (attention_prior.is_none() || delay_transfer) {
        return Err(
            "--mixed-delays requires an attention mode and excludes --delay-transfer".into(),
        );
    }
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
    let adaptive_end = policies.len();
    if depth_ablation {
        policies.extend((1..MAX_STEPS).map(|steps| {
            (
                format!("constant-{steps}"),
                HaltingConfig::budget(steps, MAX_STEPS, 0),
            )
        }));
    }
    println!(
        "delay,seed,split,policy,loss,correct,tokens,micros,generated_exact,generated_correct,min_bias_margin,min_score_gap,margin_queries,diagnostic_iterations,diagnostic_tokens"
    );
    let groups: &[&[usize]] = if mixed_delays {
        &[&[4, 16]]
    } else {
        &[&[4], &[16]]
    };
    for &delays in groups {
        let datasets: Vec<_> = delays
            .iter()
            .map(|&delay| (delay, shuffled_copy_sequences(delay)))
            .collect();
        let data = &datasets.last().expect("nonempty delay group").1;
        let mut test_data = datasets.clone();
        if mixed_delays {
            test_data.extend([0, 8, 12, 18].map(|delay| (delay, shuffled_copy_sequences(delay))));
        }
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
                for &delay in delays {
                    bias[COPY_WIDTH + delay] = prior;
                }
                model.initialize_attention_relative_bias(bias)?;
                model.enable_trainable_attention_scales()?;
                for _ in 0..EPOCHS {
                    for (delay, data) in &datasets {
                        for batch in data[..TRAIN_END].chunks(9) {
                            model.train_batch_with_top_k_attention_on_suffix(
                                batch,
                                options,
                                NonZeroUsize::MIN,
                                COPY_WIDTH + delay,
                            )?;
                        }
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
                            COPY_WIDTH + delays[0],
                        )?;
                    }
                }
                DeclarativeReadout::MultiScale(memory)
            };
            for ((name, policy), totals) in policies.iter().zip(&mut validation) {
                for (delay, data) in &datasets {
                    let report = score(
                        &mut model,
                        &data[TRAIN_END..VALIDATION_END],
                        COPY_WIDTH + delay,
                        &readout,
                        *policy,
                    )?;
                    totals.0 += report.loss;
                    totals.1 += report.correct;
                    print_score(*delay, seed, "validation", name, report, None, None);
                }
            }
            models.push((seed, model, readout));
        }
        let fixed = validation[0];
        let eligible = |&(loss, correct): &(f64, usize)| {
            loss <= fixed.0 + 0.02 * (SEEDS.len() * datasets.len()) as f64 && correct >= fixed.1
        };
        let adaptive = validation[..adaptive_end]
            .iter()
            .rposition(eligible)
            .expect("fixed is always eligible");
        let constant = validation[adaptive_end..]
            .iter()
            .position(eligible)
            .map(|index| &policies[adaptive_end + index]);
        for (seed, mut model, readout) in models {
            for (name, policy) in [&policies[0]]
                .into_iter()
                .chain((adaptive != 0).then_some(&policies[adaptive]))
                .chain(constant)
            {
                for (delay, data) in &test_data {
                    let start = COPY_WIDTH + delay;
                    let report = score(
                        &mut model,
                        &data[VALIDATION_END..],
                        start,
                        &readout,
                        *policy,
                    )?;
                    let generated = generate(&mut model, &data[VALIDATION_END..], start, &readout)?;
                    let margins = if let DeclarativeReadout::Attention { options, .. } = readout {
                        Some(diagnose_attention(
                            &mut model,
                            &data[VALIDATION_END..],
                            start,
                            options,
                        )?)
                    } else {
                        None
                    };
                    print_score(*delay, seed, "test", name, report, Some(generated), margins);
                    if delay_transfer
                        && *delay == 16
                        && let DeclarativeReadout::Attention { options, .. } = readout
                    {
                        transfer(&mut model, seed, *delay, name, *policy, options, &readout)?;
                    }
                }
            }
        }
    }
    Ok(())
}
