use nerva_token::{
    DeclarativeReadout, GreedySessionCommand, SamplingOptions, SplitMix64, TokenModel, TokenResult, Tokenizer, greedy, load_declarative_model,
    load_exported_model, sample_space_boundary,
};
use std::io::Write;

pub(super) fn session(mut args: impl Iterator<Item = String>) -> TokenResult<()> {
    let path = args.next().ok_or("generate-session requires an inference export path")?;
    let count = args.next().ok_or("generate-session requires a token count")?.parse()?;
    let options = generation_options(args)?;
    let (mut model, tokenizer, readout) = options.load_model(path)?;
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
    if let Some(seed) = options.seed {
        model.run_sampled_session(readout, commands, options.sampling, seed, emit)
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
    let options = generation_options(args)?;
    let (mut model, tokenizer, readout) = options.load_model(path)?;

    let mut generate = |prompt: &str| -> TokenResult<String> {
        if let Some(seed) = options.seed {
            let continuation = sample_space_boundary(
                &mut model,
                &tokenizer,
                prompt,
                count,
                readout.clone(),
                options.sampling,
                &mut SplitMix64::new(seed),
            )?;
            Ok(format!("{prompt}{continuation}"))
        } else {
            let tokens = tokenizer.encode(prompt)?;
            let generated = if options.archived {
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

#[derive(Default)]
struct GenerationOptions {
    archived: bool,
    seed: Option<u64>,
    sampling: SamplingOptions,
    cuda_device: Option<usize>,
}

impl GenerationOptions {
    fn load_model(&self, path: String) -> TokenResult<(TokenModel, Tokenizer, DeclarativeReadout)> {
        #[cfg(not(feature = "cuda"))]
        if self.cuda_device.is_some() {
            return Err("--cuda-device requires the cuda feature".into());
        }

        let loaded = if self.archived {
            load_declarative_model(path)?
        } else {
            let (model, tokenizer) = load_exported_model(path)?;
            (model, tokenizer, DeclarativeReadout::Backbone)
        };
        #[cfg(feature = "cuda")]
        if let Some(device) = self.cuda_device {
            let (mut model, tokenizer, readout) = loaded;
            model.use_cuda(device)?;
            return Ok((model, tokenizer, readout));
        }
        Ok(loaded)
    }
}

fn generation_options(args: impl Iterator<Item = String>) -> TokenResult<GenerationOptions> {
    let mut options = GenerationOptions::default();
    for arg in args {
        if arg == "--archived-readout" {
            options.archived = true;
        } else if let Some(value) = arg.strip_prefix("--sample-seed=") {
            options.seed = Some(value.parse()?);
        } else if let Some(value) = arg.strip_prefix("--temperature=") {
            options.sampling.temperature = value.parse()?;
        } else if let Some(value) = arg.strip_prefix("--repetition-penalty=") {
            options.sampling.repetition_penalty = value.parse()?;
            options.sampling.repetition_window = 24;
        } else if let Some(value) = arg.strip_prefix("--cuda-device=") {
            options.cuda_device = Some(value.parse()?);
        } else {
            return Err(format!("unknown generate option {arg}").into());
        }
    }

    if options.seed.is_none() && options.sampling != SamplingOptions::default() {
        return Err("sampling options require --sample-seed".into());
    }
    Ok(options)
}
