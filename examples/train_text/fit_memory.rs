use super::{
    BATCH, CONTEXT, PrefixAblation, full_evaluation_windows, normalize, score_windows,
    training_window,
};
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
        return Err(format!("usage: train_text {command} CHECKPOINT EXPORT UPDATES MIX VALIDATION [--prefix-ablation=warm|cold]{options} TRAIN... -- TEST...").into());
    };
    let mut retention_rate = if command == "--fit-associative" {
        0.01
    } else {
        0.1
    };
    let mut slow_retention = 0.75;
    let mut max_slow_retention: f32 = 1.0;
    let mut prefix_ablation = None;
    let mut split = split;
    while let Some((option, remaining)) = split.split_first() {
        if let Some(arm) = option.strip_prefix("--prefix-ablation=") {
            prefix_ablation = Some(PrefixAblation::parse(arm)?);
        } else if command != "--fit-memory" {
            break;
        } else if let Some(rate) = option.strip_prefix("--retention-lr=") {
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
    let prefix = prefix_ablation.map_or(0, |_| CONTEXT);
    let supervision_start = prefix_ablation.map_or(0, |arm| arm.retained_prefix(prefix));
    let sampled_context = CONTEXT + prefix;
    let discarded_prefix = prefix - supervision_start;
    let tape_budget = NonZeroUsize::new(CONTEXT + supervision_start).expect("positive tape budget");
    if let Some(arm) = prefix_ablation {
        eprintln!(
            "prefix_ablation={arm:?} sampled_context={sampled_context} prefix_tokens={prefix} predictions_per_update={}",
            BATCH * CONTEXT
        );
    }
    let (mut model, tokenizer) = load_training_file(checkpoint)?;
    let mut seen = BTreeSet::new();
    let mut read = |path: &str, context: usize| -> TokenResult<Vec<usize>> {
        let text = normalize(&fs::read_to_string(path)?);
        let tokens = tokenizer.encode(&text)?;
        if tokens.len() <= context || !seen.insert(text) {
            return Err("provide distinct documents with a full token window".into());
        }
        Ok(tokens)
    };
    let training = training
        .iter()
        .map(|path| read(path, sampled_context))
        .collect::<TokenResult<Vec<_>>>()?;
    let evaluation = std::iter::once(validation)
        .chain(tests)
        .map(|path| {
            let tokens = read(path, CONTEXT)?;
            let windows = full_evaluation_windows(&tokens)
                .map(<[_]>::to_vec)
                .collect::<Vec<_>>();
            Ok((path, windows))
        })
        .collect::<TokenResult<Vec<_>>>()?;
    let training_windows: usize = training
        .iter()
        .map(|tokens| tokens.len() - sampled_context)
        .sum();
    let mut rng = SplitMix64::new(73);
    let attention_window = NonZeroUsize::new(CONTEXT).expect("positive context");
    let mut fit = match command {
        "--fit-attention" => {
            eprintln!("attention_window={attention_window} mix={mix}");
            FitReadout::Attention(AttentionReadout {
                window: attention_window,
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
    let started = std::time::Instant::now();
    for update in 1..=updates.get() {
        let batch: Vec<_> = (0..BATCH)
            .map(|_| {
                let position = (rng.next_u64() % training_windows as u64) as usize;
                let window = training_window(&training, sampled_context, position)
                    .expect("sampled training index in range");
                window[discarded_prefix..].to_vec()
            })
            .collect();
        let report = match &mut fit {
            FitReadout::Memory(memory) => {
                let report = model.train_batch_with_memory_on_suffix(
                    &batch,
                    memory,
                    optimizer,
                    tape_budget,
                    supervision_start,
                )?;
                memory.retentions[1] = memory.retentions[1].min(max_slow_retention);
                report
            }
            FitReadout::Attention(attention) if supervision_start > 0 => {
                model.train_batch_with_attention_on_suffix(&batch, *attention, supervision_start)?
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
                    supervision_start,
                )?,
        };
        if report.tokens != BATCH * CONTEXT {
            return Err("readout fit scored a different number of targets than planned".into());
        }
        if update == 1 || update % 64 == 0 || update == updates.get() {
            eprintln!("update={update} train_loss={:.6}", report.loss);
        }
    }

    eprintln!("train_seconds={:.6}", started.elapsed().as_secs_f64());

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

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::{TokenConfig, TokenModel, Tokenizer, save_training_file};

    #[test]
    fn readout_fits_accept_a_matched_warm_or_cold_prefix() -> TokenResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "nerva-train-text-prefix-test-{}",
            std::process::id()
        ));
        fs::create_dir(&directory)?;
        let result: TokenResult<()> = (|| {
            let tokenizer = Tokenizer::from_text("abc ");
            let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
            model.use_continuous_backbone(ContinuousParams {
                memory: 0.2,
                ..ContinuousParams::default()
            })?;
            let checkpoint = directory.join("training.nt");
            save_training_file(&model, &tokenizer, &checkpoint)?;
            let training = directory.join("train.txt");
            let validation = directory.join("validation.txt");
            let test = directory.join("test.txt");
            fs::write(&training, "cab abc acb ".repeat(5))?;
            fs::write(&validation, "abc ".repeat(7))?;
            fs::write(&test, "cab ".repeat(7))?;

            for command in ["--fit-attention", "--fit-associative", "--fit-memory"] {
                for arm in ["warm", "cold"] {
                    let output = directory.join(format!("{command}-{arm}.nt"));
                    run(
                        &[
                            checkpoint.display().to_string(),
                            output.display().to_string(),
                            "1".into(),
                            "0.15".into(),
                            validation.display().to_string(),
                            format!("--prefix-ablation={arm}"),
                            training.display().to_string(),
                            "--".into(),
                            test.display().to_string(),
                        ],
                        command,
                    )?;
                    let (_, restored, readout) = load_declarative_model(output)?;
                    assert_eq!(restored, tokenizer);
                    match readout {
                        DeclarativeReadout::Attention { options, .. } => {
                            assert_eq!(command, "--fit-attention");
                            assert_eq!(options.window.get(), CONTEXT);
                        }
                        DeclarativeReadout::Associative { .. } => {
                            assert_eq!(command, "--fit-associative");
                        }
                        DeclarativeReadout::MultiScale(_) => assert_eq!(command, "--fit-memory"),
                        _ => panic!("unexpected readout in prefix fit export"),
                    }
                }
            }
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(directory);
        result?;
        cleanup?;
        Ok(())
    }
}
