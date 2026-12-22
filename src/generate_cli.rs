use nerva_token::{
    DeclarativeReadout, GreedySessionCommand, SamplingOptions, SplitMix64, TokenResult, greedy, load_declarative_model,
    load_exported_model, sample_space_boundary,
};
use std::io::Write;

pub(super) fn session(mut args: impl Iterator<Item = String>) -> TokenResult<()> {
    let path = args.next().ok_or("generate-session requires an inference export path")?;
    let count = args.next().ok_or("generate-session requires a token count")?.parse()?;
    let (archived, seed, options) = generation_options(args)?;
    let (mut model, tokenizer, readout) = if archived {
        load_declarative_model(path)?
    } else {
        let (model, tokenizer) = load_exported_model(path)?;
        (model, tokenizer, DeclarativeReadout::Backbone)
    };
    let commands = std::io::stdin().lines().flat_map(|line| {
        match line.map_err(Into::into).and_then(|text| {
            if text == ":reset" {
                Ok(None)
            } else {
                tokenizer.encode(&text).map(Some)
            }
        }) {
            Ok(None) => vec![Ok(GreedySessionCommand::Reset)],
            Ok(Some(tokens)) => vec![
                Ok(GreedySessionCommand::Append(tokens)),
                Ok(GreedySessionCommand::Generate(count)),
            ],
            Err(error) => vec![Err(error)],
        }
    });
    let mut stdout = std::io::stdout().lock();
    let emit = |tokens: &[usize]| -> TokenResult<()> {
        writeln!(stdout, "{:?}", tokenizer.decode(tokens)?)?;
        stdout.flush()?;
        Ok(())
    };
    if let Some(seed) = seed {
        model.run_sampled_session(readout, commands, options, seed, emit)
    } else {
        model.run_greedy_session(readout, commands, emit)
    }
}

pub(super) fn run(mut args: impl Iterator<Item = String>, stream: bool) -> TokenResult<()> {
    let path = args
        .next()
        .ok_or("generate requires an inference export path")?;
    let prompt = if stream {
        None
    } else {
        Some(args.next().ok_or("generate requires a prompt")?)
    };
    let count = args
        .next()
        .ok_or("generate requires a token count")?
        .parse()?;
    let (archived, seed, options) = generation_options(args)?;
    let (mut model, tokenizer, readout) = if archived {
        load_declarative_model(path)?
    } else {
        let (model, tokenizer) = load_exported_model(path)?;
        (model, tokenizer, DeclarativeReadout::Backbone)
    };

    let mut generate = |prompt: &str| -> TokenResult<String> {
        if let Some(seed) = seed {
            let continuation = sample_space_boundary(
                &mut model,
                &tokenizer,
                prompt,
                count,
                readout.clone(),
                options,
                &mut SplitMix64::new(seed),
            )?;
            Ok(format!("{prompt}{continuation}"))
        } else {
            let tokens = tokenizer.encode(prompt)?;
            let generated = if archived {
                model.greedy_declarative(&tokens, count, readout.clone())?
            } else {
                greedy(&mut model, &tokens, count)?
            };
            tokenizer.decode(&generated)
        }
    };
    if let Some(prompt) = prompt {
        println!("{}", generate(&prompt)?);
    } else {
        for (index, line) in std::io::stdin().lines().enumerate() {
            let line = line?;
            let result =
                generate(&line).map_err(|error| format!("prompt line {}: {error}", index + 1))?;
            println!("{result:?}");
        }
    }
    Ok(())
}

fn generation_options(
    args: impl Iterator<Item = String>,
) -> TokenResult<(bool, Option<u64>, SamplingOptions)> {
    let mut archived = false;
    let mut seed = None;
    let mut options = SamplingOptions::default();
    for arg in args {
        if arg == "--archived-readout" {
            archived = true;
        } else if let Some(value) = arg.strip_prefix("--sample-seed=") {
            seed = Some(value.parse()?);
        } else if let Some(value) = arg.strip_prefix("--temperature=") {
            options.temperature = value.parse()?;
        } else if let Some(value) = arg.strip_prefix("--repetition-penalty=") {
            options.repetition_penalty = value.parse()?;
            options.repetition_window = 24;
        } else {
            return Err(format!("unknown generate option {arg}").into());
        }
    }

    if seed.is_none() && options != SamplingOptions::default() {
        return Err("sampling options require --sample-seed".into());
    }
    Ok((archived, seed, options))
}
