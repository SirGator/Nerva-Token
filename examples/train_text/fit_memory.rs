use super::{
    BATCH, CONTEXT, PrefixAblation, normalize, score_windows, training_window, windows_with_context,
};
use nerva::{
    framework::mechanism::{AssociationProjectionShape, AssociativeReadOrder, LinearAssociationProjection},
    training::Sgd,
};
use nerva_token::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection, AssociativeReadout,
    AssociativeTrainingRates, AssociativeWriteGate, AssociativeWriteRule, AttentionReadout,
    DeclarativeReadout, MultiScaleReadout, SplitMix64, TokenResult, WindowAttentionSelection,
    export_declarative_model, load_declarative_model, load_training_file,
};
use std::{collections::BTreeSet, fs, num::NonZeroUsize, path::Path};

enum FitReadout {
    Memory(MultiScaleReadout),
    Attention(AttentionReadout),
    Associative(AssociativeReadout, AssociativeKeyProjection),
    Addressed(AddressedAssociativeReadout, AssociativeTrainingRates),
}

pub(super) fn run(args: &[String], command: &str) -> TokenResult<()> {
    let [checkpoint, output, updates, mix, validation, split @ ..] = args else {
        let options = if command == "--fit-memory" {
            " [--retention-lr=RATE] [--slow-retention=VALUE] [--min-slow-retention=VALUE] [--max-slow-retention=VALUE]"
        } else if command == "--fit-associative" {
            " [--key-block=N] [--write-rule=delta|normalized-delta] [--read-before-write] [--fixed-retention=VALUE] [--address-rate=RATE] [--gate-rate=RATE]"
        } else {
            ""
        };
        return Err(format!("usage: train_text {command} CHECKPOINT EXPORT UPDATES MIX VALIDATION [--prefix-ablation=warm|cold] [--prefix-tokens=N] [--sample-prefix-tokens=N] [--train-context=N] [--predictions-per-update=N] [--eval-context=N] [--freeze-backbone]{options} TRAIN... -- TEST...").into());
    };
    let mut retention_rate = if command == "--fit-associative" {
        0.01
    } else {
        0.1
    };
    let mut read_order = AssociativeReadOrder::AfterWrite;
    let mut address_rate: Option<f32> = None;
    let mut gate_rate: Option<f32> = None;
    let mut fixed_retention: Option<f32> = None;
    let mut key_block = NonZeroUsize::new(16).expect("positive key block");
    let mut write_rule = AssociativeWriteRule::Delta;
    let mut slow_retention = 0.75;
    let mut min_slow_retention: f32 = 0.0;
    let mut max_slow_retention: f32 = 1.0;
    let mut prefix_ablation = None;
    let mut prefix_tokens = None;
    let mut sample_prefix_tokens = None;
    let mut freeze_backbone = false;
    let default_context = NonZeroUsize::new(CONTEXT).expect("positive context");
    let mut train_context = default_context;
    let mut eval_context = default_context;
    let mut predictions_per_update = BATCH * CONTEXT;
    let mut split = split;
    while let Some((option, remaining)) = split.split_first() {
        if let Some(arm) = option.strip_prefix("--prefix-ablation=") {
            prefix_ablation = Some(PrefixAblation::parse(arm)?);
        } else if let Some(value) = option.strip_prefix("--prefix-tokens=") {
            prefix_tokens = Some(value.parse::<NonZeroUsize>()?.get());
        } else if let Some(value) = option.strip_prefix("--sample-prefix-tokens=") {
            sample_prefix_tokens = Some(value.parse::<NonZeroUsize>()?.get());
        } else if let Some(value) = option.strip_prefix("--train-context=") {
            train_context = value.parse::<NonZeroUsize>()?;
        } else if let Some(value) = option.strip_prefix("--eval-context=") {
            eval_context = value.parse::<NonZeroUsize>()?;
        } else if let Some(value) = option.strip_prefix("--predictions-per-update=") {
            predictions_per_update = value.parse::<NonZeroUsize>()?.get();
        } else if option == "--freeze-backbone" {
            freeze_backbone = true;
        } else if let Some(value) = option.strip_prefix("--gate-rate=") {
            if command != "--fit-associative" {
                return Err("--gate-rate requires --fit-associative".into());
            }
            let rate = value.parse::<f32>()?;
            if !rate.is_finite() || rate < 0.0 {
                return Err("gate rate must be finite and nonnegative".into());
            }
            gate_rate = Some(rate);
        } else if let Some(value) = option.strip_prefix("--address-rate=") {
            if command != "--fit-associative" {
                return Err("--address-rate requires --fit-associative".into());
            }
            let rate = value.parse::<f32>()?;
            if !rate.is_finite() || rate < 0.0 {
                return Err("address rate must be finite and nonnegative".into());
            }
            address_rate = Some(rate);
        } else if let Some(value) = option.strip_prefix("--fixed-retention=") {
            if command != "--fit-associative" {
                return Err("--fixed-retention requires --fit-associative".into());
            }
            let retention = value.parse::<f32>()?;
            if !(0.0..=1.0).contains(&retention) {
                return Err("fixed retention must be finite and in [0, 1]".into());
            }
            fixed_retention = Some(retention);
        } else if option == "--read-before-write" {
            if command != "--fit-associative" {
                return Err("--read-before-write requires --fit-associative".into());
            }
            read_order = AssociativeReadOrder::BeforeWrite;
        } else if let Some(value) = option.strip_prefix("--key-block=") {
            if command != "--fit-associative" {
                return Err("--key-block requires --fit-associative".into());
            }
            key_block = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--write-rule=") {
            if command != "--fit-associative" {
                return Err("--write-rule requires --fit-associative".into());
            }
            write_rule = match value {
                "delta" => AssociativeWriteRule::Delta,
                "normalized-delta" => AssociativeWriteRule::NormalizedDelta,
                _ => return Err("write rule must be delta or normalized-delta".into()),
            };
        } else if command != "--fit-memory" {
            break;
        } else if let Some(rate) = option.strip_prefix("--retention-lr=") {
            retention_rate = rate.parse()?;
        } else if let Some(retention) = option.strip_prefix("--slow-retention=") {
            slow_retention = retention.parse()?;
        } else if let Some(retention) = option.strip_prefix("--min-slow-retention=") {
            min_slow_retention = retention.parse()?;
        } else if let Some(retention) = option.strip_prefix("--max-slow-retention=") {
            max_slow_retention = retention.parse()?;
        } else {
            break;
        }
        split = remaining;
    }
    if freeze_backbone && (address_rate.is_some() || gate_rate.is_some()) {
        return Err("address and gate fits require joint backbone training".into());
    }
    if freeze_backbone && command == "--fit-attention" {
        return Err("--freeze-backbone is supported by multiscale and associative readout fitting".into());
    }
    if !(0.0..=1.0).contains(&slow_retention) {
        return Err("slow retention must be in [0, 1]".into());
    }
    if !(0.0..=slow_retention).contains(&min_slow_retention) {
        return Err("minimum slow retention must be between zero and its initial value".into());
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
    if !predictions_per_update.is_multiple_of(train_context.get()) {
        return Err("training context must divide predictions per update".into());
    }
    let batch_size = predictions_per_update / train_context.get();
    if prefix_ablation.is_none() && (prefix_tokens.is_some() || sample_prefix_tokens.is_some()) {
        return Err("prefix lengths require --prefix-ablation".into());
    }
    let prefix = prefix_ablation.map_or(0, |_| prefix_tokens.unwrap_or(train_context.get()));
    let sampled_prefix = sample_prefix_tokens.unwrap_or(prefix);
    if sampled_prefix < prefix {
        return Err("sampled prefix cannot be shorter than the requested prefix".into());
    }
    let supervision_start = prefix_ablation.map_or(0, |arm| arm.retained_prefix(prefix));
    let sampled_context = train_context.get().checked_add(sampled_prefix).ok_or("training context overflow")?;
    let discarded_prefix = sampled_prefix - supervision_start;
    let tape_budget = NonZeroUsize::new(sampled_context - discarded_prefix).expect("positive tape budget");
    eprintln!(
        "training_context={train_context} evaluation_context={eval_context} batch_size={batch_size} predictions_per_update={predictions_per_update}"
    );
    if freeze_backbone {
        eprintln!("frozen_backbone=true");
    }
    if let Some(arm) = prefix_ablation {
        eprintln!("prefix_ablation={arm:?} sampled_context={sampled_context} prefix_tokens={prefix}");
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
            let tokens = read(path, eval_context.get())?;
            let windows = windows_with_context(&tokens, eval_context)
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
    let attention_window = train_context;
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
            let block = key_block;
            let projection = AssociativeKeyProjection::BlockMean(block);
            let width = model.config().readout_width;
            let keys = projection.encoded_width(width);
            let name = match write_rule {
                AssociativeWriteRule::Delta => "delta",
                AssociativeWriteRule::NormalizedDelta => "normalized-delta",
                AssociativeWriteRule::Additive => unreachable!("unsupported fit rule"),
            };
            let state_bytes = (keys as u128) * (width as u128) * (std::mem::size_of::<f32>() as u128);
            eprintln!("associative_rule={name} key_block={block} key_width={keys} value_width={width}");
            eprintln!("associative_matrix_bytes_per_session={state_bytes}");
            let retention = fixed_retention.unwrap_or(0.95);
            eprintln!("retention_lr={retention_rate} initial_retention={retention}");
            if let Some(retention) = fixed_retention {
                eprintln!("fixed_retention={retention}");
            }
            eprintln!("associative_read_order={read_order:?}");
            let options = AssociativeReadout { retention, mix, write_rule };
            let addresses = if let Some(rate) = address_rate {
                let shape = AssociationProjectionShape {
                    input: NonZeroUsize::new(width).ok_or("linear addresses require positive feature width")?,
                    output: NonZeroUsize::new(keys).ok_or("linear addresses require positive key width")?,
                };
                let block_width = block.get();
                // Initialize both maps to the existing block-mean projection.
                let weights = (0..shape.coefficient_count()?).map(|index| {
                    let row = index / width;
                    let column = index % width;
                    let start = row * block_width;
                    let end = (start + block_width).min(width);
                    if (start..end).contains(&column) { 1.0 / (end - start) as f32 } else { 0.0 }
                }).collect();
                let key = LinearAssociationProjection::new(shape, weights)?;
                let query = Some(key.clone());
                eprintln!("address_rate={rate} address_parameters={}", 2 * shape.coefficient_count()?);
                AssociativeAddresses::Linear { key, query }
            } else {
                AssociativeAddresses::Block(projection)
            };
            let gate = gate_rate.map(|rate| {
                eprintln!("gate_rate={rate} gate_parameters={} initial_strength=0.5", width + 1);
                AssociativeWriteGate { weights: vec![0.0; width], bias: 0.0 }
            });
            if address_rate.is_some() || gate.is_some() {
                let learn = |rate: Option<f32>| rate.filter(|&value| value > 0.0).map(Sgd::new).transpose();
                FitReadout::Addressed(
                    AddressedAssociativeReadout { options, addresses, gate },
                    AssociativeTrainingRates {
                        retention: Some(optimizer),
                        addresses: learn(address_rate)?,
                        gate: learn(gate_rate)?,
                    },
                )
            } else {
                FitReadout::Associative(options, projection)
            }
        }
        "--fit-memory" => {
            eprintln!("retention_lr={retention_rate}");
            eprintln!("initial_retentions=0.25,{slow_retention}");
            eprintln!("min_slow_retention={min_slow_retention}");
            eprintln!("max_slow_retention={max_slow_retention}");
            FitReadout::Memory(MultiScaleReadout {
                mix,
                retentions: vec![0.25, slow_retention],
            })
        }
        _ => return Err("unsupported context readout fit".into()),
    };
    let initial_addresses = match &fit {
        FitReadout::Addressed(readout, _) => Some(readout.addresses.clone()),
        _ => None,
    };
    let started = std::time::Instant::now();
    for update in 1..=updates.get() {
        let batch: Vec<_> = (0..batch_size)
            .map(|_| {
                let position = (rng.next_u64() % training_windows as u64) as usize;
                let window = training_window(&training, sampled_context, position)
                    .expect("sampled training index in range");
                window[discarded_prefix..].to_vec()
            })
            .collect();
        let report = match &mut fit {
            FitReadout::Memory(memory) => {
                let report = if freeze_backbone {
                    model.train_readout_with_memory_on_suffix(
                        &batch, memory, optimizer, tape_budget, supervision_start,
                    )?
                } else {
                    model.train_batch_with_memory_on_suffix(
                        &batch, memory, optimizer, tape_budget, supervision_start,
                    )?
                };
                memory.retentions[1] =
                    memory.retentions[1].clamp(min_slow_retention, max_slow_retention);
                report
            }
            FitReadout::Attention(attention) if supervision_start > 0 => {
                model.train_batch_with_attention_on_suffix(&batch, *attention, supervision_start)?
            }
            FitReadout::Attention(attention) => {
                model.train_batch_with_attention(&batch, *attention)?
            }
            FitReadout::Addressed(readout, rates) => model
                .train_batch_with_addressed_associative_memory_with_order_on_suffix(
                    &batch, readout, (*rates, read_order), tape_budget, supervision_start,
                )?,
            FitReadout::Associative(memory, projection) if freeze_backbone => model
                .train_readout_with_projected_associative_memory_with_order_on_suffix(
                    &batch, memory, (*projection, read_order),
                    fixed_retention.is_none().then_some(optimizer), tape_budget, supervision_start,
                )?,
            FitReadout::Associative(memory, projection) => model
                .train_batch_with_projected_associative_memory_with_order_on_suffix(
                    &batch,
                    memory,
                    (*projection, read_order),
                    optimizer,
                    tape_budget,
                    supervision_start,
                )?,
        };
        if let Some(retention) = fixed_retention {
            match &mut fit {
                FitReadout::Associative(memory, _) => memory.retention = retention,
                FitReadout::Addressed(readout, _) => readout.options.retention = retention,
                _ => {}
            }
        }
        if report.tokens != predictions_per_update {
            return Err("readout fit scored a different number of targets than planned".into());
        }
        if update == 1 || update % 64 == 0 || update == updates.get() {
            eprintln!("update={update} train_loss={:.6}", report.loss);
        }
    }

    eprintln!("train_seconds={:.6}", started.elapsed().as_secs_f64());

    if let (
        Some(AssociativeAddresses::Linear { key: initial, .. }),
        FitReadout::Addressed(AddressedAssociativeReadout {
            addresses: AssociativeAddresses::Linear { key, query: Some(query) }, ..
        }, _),
    ) = (&initial_addresses, &fit) {
        let changes = |map: &LinearAssociationProjection| {
            map.coefficients().iter().zip(initial.coefficients())
                .filter(|&(current, previous)| current.to_bits() != previous.to_bits()).count()
        };
        eprintln!("address_key_coefficients_changed={} address_query_coefficients_changed={}",
                  changes(key), changes(query));
    }
    if let FitReadout::Addressed(AddressedAssociativeReadout { gate: Some(gate), .. }, _) = &fit {
        let changed = gate.weights.iter().chain(std::iter::once(&gate.bias))
            .filter(|&&value| value != 0.0).count();
        let strength = gate.write_strength(&vec![0.0; gate.weights.len()])?;
        eprintln!("gate_coefficients_changed={changed} gate_strength_at_zero_features={strength}");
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
        FitReadout::Addressed(readout, _) => {
            let retention = readout.options.retention.to_string();
            let readout = match read_order {
                AssociativeReadOrder::BeforeWrite => DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout),
                AssociativeReadOrder::AfterWrite => DeclarativeReadout::AddressedAssociative(readout),
            };
            (readout, "-".to_owned(), retention)
        }
        FitReadout::Associative(options, key_projection) if read_order == AssociativeReadOrder::BeforeWrite => (
            DeclarativeReadout::AssociativeReadBeforeWrite { options, key_projection },
            "-".to_owned(),
            options.retention.to_string(),
        ),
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
                for (arm, context) in [("warm", CONTEXT), ("cold", CONTEXT), ("warm", 12)] {
                    let output = directory.join(format!("{command}-{arm}-{context}.nt"));
                    let mut args = vec![
                        checkpoint.display().to_string(),
                        output.display().to_string(),
                        "1".into(),
                        "0.15".into(),
                        validation.display().to_string(),
                        format!("--prefix-ablation={arm}"),
                    ];
                    if context != CONTEXT {
                        args.extend([
                            format!("--train-context={context}"),
                            "--predictions-per-update=24".into(),
                            "--eval-context=8".into(),
                        ]);
                    }
                    if context != CONTEXT && command != "--fit-attention" {
                        args.push("--freeze-backbone".into());
                    }
                    let fixed_slow = context == 12 && command == "--fit-memory";
                    if fixed_slow {
                        args.extend([
                            "--slow-retention=0.99".into(),
                            "--min-slow-retention=0.99".into(),
                            "--max-slow-retention=0.99".into(),
                        ]);
                    }
                    let normalized = command == "--fit-associative" && arm == "warm";
                    if normalized && context == 12 {
                        args.extend([
                            "--prefix-tokens=16".into(),
                            "--sample-prefix-tokens=20".into(),
                            "--key-block=2".into(),
                        ]);
                    }
                    if normalized {
                        args.extend([
                            "--write-rule=normalized-delta".into(), "--read-before-write".into(),
                            "--fixed-retention=0.99".into(),
                        ]);
                    }
                    let addressed = normalized && context == CONTEXT;
                    if addressed {
                        args.extend(["--address-rate=0.05".into(), "--gate-rate=0.05".into()]);
                    }
                    args.extend([training.display().to_string(), "--".into(), test.display().to_string()]);
                    run(&args, command)?;
                    let (_, restored, readout) = load_declarative_model(output)?;
                    assert_eq!(restored, tokenizer);
                    match readout {
                        DeclarativeReadout::Attention { options, .. } => {
                            assert_eq!(command, "--fit-attention");
                            assert_eq!(options.window.get(), context);
                        }
                        DeclarativeReadout::Associative { options, .. } => {
                            assert_eq!(command, "--fit-associative");
                            assert!(!normalized);
                            assert_eq!(options.write_rule, AssociativeWriteRule::Delta);
                        }
                        DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => {
                            assert!(addressed);
                            assert_eq!(readout.options.write_rule, AssociativeWriteRule::NormalizedDelta);
                            assert_eq!(readout.options.retention, 0.99);
                            assert!(matches!(readout.addresses, AssociativeAddresses::Linear { query: Some(_), .. }));
                            let gate = readout.gate.expect("addressed fit exports its gate");
                            assert!(gate.bias != 0.0 || gate.weights.iter().any(|&value| value != 0.0));
                        }
                        DeclarativeReadout::AssociativeReadBeforeWrite { options, key_projection } => {
                            assert!(normalized);
                            assert_eq!(
                                key_projection,
                                AssociativeKeyProjection::BlockMean(NonZeroUsize::new(2).unwrap())
                            );
                            assert_eq!(options.write_rule, AssociativeWriteRule::NormalizedDelta);
                            assert_eq!(options.retention, 0.99);
                        }
                        DeclarativeReadout::MultiScale(options) => {
                            assert_eq!(command, "--fit-memory");
                            if fixed_slow {
                                assert_eq!(options.retentions[1], 0.99);
                            }
                        }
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
