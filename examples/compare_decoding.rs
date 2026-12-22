use nerva_token::{
    DeclarativeReadout, MultiScaleReadout, SamplingOptions, SplitMix64, TokenResult, greedy,
    load_declarative_model, load_exported_model, sample_space_boundary, sample_with_options,
};
use std::collections::BTreeSet;

enum Context {
    Mix(f32),
    BaseBackbone,
    Archived { backbone_only: bool },
    SpaceBoundary { archived: bool },
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, prompts @ ..] = args.as_slice() else {
        return Err(
            "usage: compare_decoding MODEL [(--memory-mix=WEIGHT | --archived-readout | --archived-backbone | --base-backbone | --space-boundary | --archived-space-boundary) [--sample-seed=N] [--characters=N] [--repetition-penalty=FACTOR]] PROMPT [PROMPT ...]".into(),
        );
    };
    let mut context = None;
    let mut remaining = prompts;
    if let Some((option, rest)) = prompts.split_first() {
        if let Some(value) = option.strip_prefix("--memory-mix=") {
            let mix: f32 = value.parse()?;
            if !(0.0..=1.0).contains(&mix) {
                return Err("memory mix must be in [0, 1]".into());
            }
            context = Some(Context::Mix(mix));
            remaining = rest;
        } else if option == "--base-backbone" {
            context = Some(Context::BaseBackbone);
            remaining = rest;
        } else if matches!(option.as_str(), "--archived-readout" | "--archived-backbone") {
            context = Some(Context::Archived { backbone_only: option == "--archived-backbone" });
            remaining = rest;
        } else if matches!(option.as_str(), "--space-boundary" | "--archived-space-boundary") {
            context = Some(Context::SpaceBoundary { archived: option == "--archived-space-boundary" });
            remaining = rest;
        }
    }
    let (seed, prompts) = if context.is_some()
        && let Some((option, rest)) = remaining.split_first()
        && let Some(value) = option.strip_prefix("--sample-seed=")
    {
        (value.parse()?, rest)
    } else {
        (73, remaining)
    };
    let (characters, prompts) = if context.is_some()
        && let Some((option, rest)) = prompts.split_first()
        && let Some(value) = option.strip_prefix("--characters=")
    {
        let count = value.parse::<usize>()?;
        if count == 0 || count == usize::MAX {
            return Err("character count must be between 1 and usize::MAX - 1".into());
        }
        (count, rest)
    } else {
        (64, prompts)
    };
    let (repetition_penalty, prompts) = if context.is_some()
        && let Some((option, rest)) = prompts.split_first()
        && let Some(value) = option.strip_prefix("--repetition-penalty=")
    {
        let factor = value.parse::<f32>()?;
        if !factor.is_finite() || factor < 1.0 {
            return Err("repetition penalty must be finite and at least one".into());
        }
        (factor, rest)
    } else {
        (1.0, prompts)
    };
    if prompts.is_empty()
        || prompts
            .iter()
            .any(|prompt| prompt.contains(['\n', '\r', '\t']))
    {
        return Err("provide single-line prompts without tabs".into());
    }
    let base = SamplingOptions {
        temperature: 0.8,
        repetition_penalty,
        repetition_window: if repetition_penalty > 1.0 { 24 } else { 0 },
        ..SamplingOptions::default()
    };
    let nucleus = SamplingOptions { top_p: 0.9, ..base };
    let penalized = SamplingOptions {
        repetition_penalty: 1.4,
        repetition_window: 24,
        ..nucleus
    };
    println!("prompt\tpolicy\trepeated_4grams\ttotal_4grams\tcontinuation");
    if let Some(context) = context {
        let (mut model, tokenizer, readouts) = match context {
            Context::BaseBackbone => {
                let (model, tokenizer) = load_exported_model(path)?;
                (model, tokenizer, vec![("base-backbone", DeclarativeReadout::Backbone)])
            }
            Context::Mix(mix) => {
                let (model, tokenizer) = load_exported_model(path)?;
                let memory = DeclarativeReadout::MultiScale(MultiScaleReadout {
                    mix,
                    retentions: vec![0.25, 0.75],
                });
                (
                    model,
                    tokenizer,
                    vec![
                        ("backbone", DeclarativeReadout::Backbone),
                        ("multiscale", memory),
                    ],
                )
            }
            Context::SpaceBoundary { archived } => {
                let (mut model, tokenizer, readout) = if archived {
                    load_declarative_model(path)?
                } else {
                    let (model, tokenizer) = load_exported_model(path)?;
                    (model, tokenizer, DeclarativeReadout::Backbone)
                };
                for prompt in prompts {
                    let mut rng = SplitMix64::new(seed);
                    let text = sample_space_boundary(
                        &mut model, &tokenizer, prompt, characters + 1, readout.clone(), base, &mut rng,
                    )?;
                    let prefix: Vec<_> = text.chars().take(characters).collect();
                    report(
                        prompt,
                        "space-boundary",
                        &prefix,
                        &prefix.iter().collect::<String>(),
                    );
                }
                return Ok(());
            }
            Context::Archived { backbone_only } => {
                let (model, tokenizer, stored) = load_declarative_model(path)?;
                let (policy, readout) = if backbone_only {
                    ("archived-backbone", DeclarativeReadout::Backbone)
                } else {
                    ("archived", stored)
                };
                (model, tokenizer, vec![(policy, readout)])
            }
        };
        for prompt in prompts {
            let encoded = tokenizer.encode(prompt)?;
            for (policy, readout) in &readouts {
                let mut rng = SplitMix64::new(seed);
                let generated =
                    model.sample_declarative(&encoded, characters, readout.clone(), base, &mut rng)?;
                let text = tokenizer.decode(&generated[encoded.len()..])?;
                let prefix: Vec<_> = text.chars().take(characters).collect();
                report(
                    prompt,
                    policy,
                    &prefix,
                    &prefix.iter().collect::<String>(),
                );
            }
        }
        return Ok(());
    }
    for prompt in prompts {
        for (policy, options) in [
            ("greedy", None),
            ("temperature", Some(base)),
            ("nucleus", Some(nucleus)),
            ("nucleus-penalty", Some(penalized)),
        ] {
            let (mut model, tokenizer) = load_exported_model(path)?;
            let encoded = tokenizer.encode(prompt)?;
            let generated = if let Some(options) = options {
                sample_with_options(&mut model, &encoded, 64, options)?
            } else {
                greedy(&mut model, &encoded, 64)?
            };
            let continuation = &generated[encoded.len()..];
            report(
                prompt,
                policy,
                continuation,
                &tokenizer.decode(continuation)?,
            );
        }
    }
    Ok(())
}

fn report<T: Ord>(prompt: &str, policy: &str, sequence: &[T], text: &str) {
    let windows = sequence.windows(4);
    let total = windows.len();
    let unique = windows.collect::<BTreeSet<_>>().len();
    println!(
        "{prompt:?}\t{policy}\t{}\t{total}\t{text:?}",
        total - unique
    );
}
