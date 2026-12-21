use super::{BATCH, CONTEXT, full_evaluation_windows, normalize, score_windows, training_window};
use nerva::training::Sgd;
use nerva_token::{
    AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, AttentionReadout,
    DeclarativeReadout, MultiScaleReadout, SplitMix64, TokenResult, WindowAttentionSelection,
    export_declarative_model, load_declarative_model, load_training_file,
};
use std::{collections::BTreeSet, fs, num::NonZeroUsize, path::Path};

enum FitReadout {
    Memory(MultiScaleReadout),
    Attention(AttentionReadout),
    Associative(AssociativeReadout, AssociativeKeyProjection),
}

pub(super) fn run(args: &[String], command: &str) -> TokenResult<()> {
    let [checkpoint, output, updates, mix, validation, split @ ..] = args else {
        let options = if command == "--fit-memory" {
            " [--retention-lr=RATE] [--slow-retention=VALUE] [--max-slow-retention=VALUE]"
        } else {
            ""
        };
        return Err(format!("usage: train_text {command} CHECKPOINT EXPORT UPDATES MIX VALIDATION{options} TRAIN... -- TEST...").into());
    };
    let mut retention_rate = if command == "--fit-associative" {
        0.01
    } else {
        0.1
    };
    let mut slow_retention = 0.75;
    let mut max_slow_retention: f32 = 1.0;
    let mut split = split;
    while let Some((option, remaining)) = split.split_first().filter(|_| command == "--fit-memory")
    {
        if let Some(rate) = option.strip_prefix("--retention-lr=") {
            retention_rate = rate.parse()?;
        } else if let Some(retention) = option.strip_prefix("--slow-retention=") {
            slow_retention = retention.parse()?;
        } else if let Some(retention) = option.strip_prefix("--max-slow-retention=") {
            max_slow_retention = retention.parse()?;
        } else {
            break;
        }
        split = remaining;
    }
    if !(0.0..=1.0).contains(&slow_retention) {
        return Err("slow retention must be in [0, 1]".into());
    }
    if !(slow_retention..=1.0).contains(&max_slow_retention) {
        return Err("maximum slow retention must be between its initial value and one".into());
    }
    let optimizer = Sgd::new(retention_rate)?;
    let separator = split
        .iter()
        .position(|arg| arg == "--")
        .ok_or("separate training and test documents with --")?;
    let (training, tests) = split.split_at(separator);
    let tests = &tests[1..];
    if training.is_empty() || tests.is_empty() {
        return Err("provide training and test documents".into());
    }
    let updates: NonZeroUsize = updates.parse()?;
    let mix = mix.parse()?;
    if !(0.0..=1.0).contains(&mix) {
        return Err("readout mix must be in [0, 1]".into());
    }
    if Path::new(output).exists() {
        return Err("choose a new path for the inference export".into());
    }
    let (mut model, tokenizer) = load_training_file(checkpoint)?;
    let mut seen = BTreeSet::new();
    let mut read = |path: &str| -> TokenResult<Vec<usize>> {
        let text = normalize(&fs::read_to_string(path)?);
        let tokens = tokenizer.encode(&text)?;
        if tokens.len() <= CONTEXT || !seen.insert(text) {
            return Err("provide distinct documents with a full token window".into());
        }
        Ok(tokens)
    };
    let training = training
        .iter()
        .map(|path| read(path))
        .collect::<TokenResult<Vec<_>>>()?;
    let evaluation = std::iter::once(validation)
        .chain(tests)
        .map(|path| {
            let tokens = read(path)?;
            let windows = full_evaluation_windows(&tokens)
                .map(<[_]>::to_vec)
                .collect::<Vec<_>>();
            Ok((path, windows))
        })
        .collect::<TokenResult<Vec<_>>>()?;
    let training_windows: usize = training.iter().map(|tokens| tokens.len() - CONTEXT).sum();
    let mut rng = SplitMix64::new(73);
    let tape_budget = NonZeroUsize::new(CONTEXT).expect("positive context");
    let mut fit = match command {
        "--fit-attention" => {
            eprintln!("attention_window={tape_budget} mix={mix}");
            FitReadout::Attention(AttentionReadout {
                window: tape_budget,
                mix,
                rotary_base: None,
            })
        }
        "--fit-associative" => {
            let block = NonZeroUsize::new(16).expect("positive key block");
            let projection = AssociativeKeyProjection::BlockMean(block);
            let width = model.config().readout_width;
            let keys = projection.encoded_width(width);
            eprintln!(
                "associative_rule=delta key_block={block} key_width={keys} value_width={width}"
            );
            eprintln!("retention_lr={retention_rate} initial_retention=0.95");
            FitReadout::Associative(
                AssociativeReadout {
                    retention: 0.95,
                    mix,
                    write_rule: AssociativeWriteRule::Delta,
                },
                projection,
            )
        }
        "--fit-memory" => {
            eprintln!("retention_lr={retention_rate}");
            eprintln!("initial_retentions=0.25,{slow_retention}");
            eprintln!("max_slow_retention={max_slow_retention}");
            FitReadout::Memory(MultiScaleReadout {
                mix,
                retentions: vec![0.25, slow_retention],
            })
        }
        _ => return Err("unsupported context readout fit".into()),
    };
    for update in 1..=updates.get() {
        let batch: Vec<_> = (0..BATCH)
            .map(|_| {
                let position = (rng.next_u64() % training_windows as u64) as usize;
                training_window(&training, CONTEXT, position)
                    .expect("sampled training index in range")
                    .to_vec()
            })
            .collect();
        let report = match &mut fit {
            FitReadout::Memory(memory) => {
                let report =
                    model.train_batch_with_memory(&batch, memory, optimizer, tape_budget)?;
                memory.retentions[1] = memory.retentions[1].min(max_slow_retention);
                report
            }
            FitReadout::Attention(attention) => {
                model.train_batch_with_attention(&batch, *attention)?
            }
            FitReadout::Associative(memory, projection) => model
                .train_batch_with_projected_associative_memory_on_suffix(
                    &batch,
                    memory,
                    *projection,
                    optimizer,
                    tape_budget,
                    0,
                )?,
        };
        if update == 1 || update % 64 == 0 || update == updates.get() {
            eprintln!("update={update} train_loss={:.6}", report.loss);
        }
    }

    let (readout, fast, slow) = match fit {
        FitReadout::Attention(options) => (
            DeclarativeReadout::Attention {
                options,
                selection: WindowAttentionSelection::Dense,
            },
            "-".to_owned(),
            "-".to_owned(),
        ),
        FitReadout::Memory(memory) => {
            let fast = memory.retentions[0].to_string();
            let slow = memory.retentions[1].to_string();
            (DeclarativeReadout::MultiScale(memory), fast, slow)
        }
        FitReadout::Associative(options, key_projection) => (
            DeclarativeReadout::Associative {
                options,
                key_projection,
            },
            "-".to_owned(),
            options.retention.to_string(),
        ),
    };
    export_declarative_model(&mut model, &tokenizer, &readout, output)?;
    let (mut restored, vocabulary, restored_readout) = load_declarative_model(output)?;
    if vocabulary != tokenizer || restored_readout != readout {
        return Err("export changed the tokenizer or trained readout".into());
    }
    println!("document\tsplit\tmix\tfast\tslow\tpredictions\tcorrect\tloss");
    for (index, (path, windows)) in evaluation.iter().enumerate() {
        let scores = score_windows(&mut model, windows, &readout)?;
        if score_windows(&mut restored, windows, &restored_readout)? != scores {
            return Err("export changed the evaluation scores".into());
        }
        let split = if index == 0 { "validation" } else { "test" };
        let (predictions, correct, loss) = scores;
        println!("{path:?}\t{split}\t{mix}\t{fast}\t{slow}\t{predictions}\t{correct}\t{loss:.9}");
    }
    Ok(())
}
