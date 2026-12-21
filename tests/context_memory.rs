use nerva::framework::mechanism::{Mechanism, MultiScaleMemory};
use nerva_token::{MultiScaleReadout, TokenConfig, TokenModel, TokenResult, greedy_with_memory};
use std::num::NonZeroUsize;

#[test]
fn memory_session_matches_framework_updates_on_causal_features() -> TokenResult<()> {
    let config = TokenConfig::default();
    let width = NonZeroUsize::new(config.readout_width).unwrap();
    let mut baseline = TokenModel::new(8, config.clone())?;
    let mut contextual = TokenModel::new(8, config)?;
    let retentions = vec![0.25, 0.75];
    let memory = MultiScaleMemory::new(width, retentions.clone())?;
    let mut state = memory.initial_state()?;
    let mut session = contextual.memory_session(MultiScaleReadout {
        retentions,
        mix: 1.0,
    })?;
    let mut outputs = Vec::new();
    for token in [1, 2, 3, 0, 2] {
        let baseline = baseline.forward(token)?;
        let (snapshot, next) = memory.transition(&baseline.features, &state)?;
        state = next;
        let actual = session.forward(token)?;
        let (fast, slow) = snapshot.as_ref().split_at(width.get());
        for ((&left, &right), &feature) in fast.iter().zip(slow).zip(&actual.features) {
            assert_eq!(feature, ((f64::from(left) + f64::from(right)) * 0.5) as f32);
        }
        assert_eq!(actual.steps, baseline.steps);
        assert!(actual.logits.iter().all(|value| value.is_finite()));
        assert_eq!(session.stored_values(), 2 * width.get());
        outputs.push(actual);
    }

    session.reset()?;
    for (token, prior) in [1, 2, 3, 0, 2].into_iter().zip(outputs) {
        assert_eq!(session.forward(token)?, prior);
    }
    Ok(())
}

#[test]
fn zero_mix_matches_base_evaluation_and_generation_is_replayable() -> TokenResult<()> {
    use nerva_token::greedy;
    let mut model = TokenModel::new(8, TokenConfig::default())?;
    let tokens = [1, 4, 7, 2, 3];
    let disabled = MultiScaleReadout {
        retentions: vec![0.9],
        mix: 0.0,
    };
    assert_eq!(
        model.evaluate(&tokens)?,
        model.evaluate_with_memory(&tokens, disabled.clone())?
    );
    assert_eq!(
        greedy(&mut model, &tokens, 5)?,
        greedy_with_memory(&mut model, &tokens, 5, disabled)?
    );

    let active = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    let first = greedy_with_memory(&mut model, &tokens, 5, active.clone())?;
    let second = greedy_with_memory(&mut model, &tokens, 5, active.clone())?;
    assert_eq!(first, second);
    assert_eq!(&first[..tokens.len()], &tokens);
    assert!(first.iter().all(|&token| token < 8));
    assert!(model.evaluate_with_memory(&[1, 8], active).is_err());
    assert!(
        model
            .memory_session(MultiScaleReadout {
                retentions: vec![f32::NAN],
                mix: 0.5
            })
            .is_err()
    );
    assert!(
        model
            .memory_session(MultiScaleReadout {
                retentions: vec![0.5],
                mix: -0.5
            })
            .is_err()
    );
    Ok(())
}

#[test]
fn associative_sessions_match_framework_and_are_resettable() -> TokenResult<()> {
    use nerva::framework::mechanism::{AssociativeInput, KeyValueRow, LinearAssociativeMemory};
    use nerva_token::{AssociativeReadout, AssociativeWriteRule, greedy_with_associative_memory};

    let config = TokenConfig::default();
    let width = NonZeroUsize::new(config.readout_width).unwrap();
    let tokens = [1, 2, 3, 0, 2, 1, 7];
    for rule in [AssociativeWriteRule::Additive, AssociativeWriteRule::Delta] {
        let options = AssociativeReadout {
            retention: 0.8,
            mix: 0.5,
            write_rule: rule,
        };
        let mut baseline = TokenModel::new(8, config.clone())?;
        let mut contextual = TokenModel::new(8, config.clone())?;
        let fixed_backbone = |model: &TokenModel| {
            let edges = model.execution().edges();
            (
                edges.neuron_ids().to_vec(),
                edges.synapse_ids().to_vec(),
                edges.sources().to_vec(),
                edges.targets().to_vec(),
                edges.amplitudes().to_vec(),
            )
        };
        let topology_and_weights = fixed_backbone(&contextual);
        let memory =
            LinearAssociativeMemory::new(width, width, options.retention)?.with_write_rule(rule);
        let mut state = memory.initial_state()?;
        let mut session = contextual.associative_memory_session(options)?;
        let mut outputs = Vec::new();
        for token in tokens {
            let plain = baseline.forward(token)?;
            let norm = plain
                .features
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            let key: Vec<_> = plain
                .features
                .iter()
                .map(|&x| {
                    if norm == 0.0 {
                        x
                    } else {
                        (f64::from(x) / norm) as f32
                    }
                })
                .collect();
            let (expected, next) = memory.transition(
                &AssociativeInput {
                    query: key.clone(),
                    write: Some(KeyValueRow {
                        key,
                        value: plain.features.clone(),
                    }),
                },
                &state,
            )?;
            state = next;
            let actual = session.forward(token)?;
            for ((direct, context), output) in plain
                .features
                .into_iter()
                .zip(expected)
                .zip(&actual.features)
            {
                assert_eq!(
                    *output,
                    ((f64::from(direct) + f64::from(context)) * 0.5) as f32
                );
            }
            assert_eq!(session.stored_values(), width.get() * width.get());
            outputs.push(actual);
        }
        session.reset()?;
        for (token, prior) in tokens.into_iter().zip(outputs) {
            assert_eq!(session.forward(token)?, prior);
        }
        drop(session);
        let generated = greedy_with_associative_memory(&mut contextual, &tokens[..2], 3, options)?;
        assert_eq!(generated.len(), 5);
        assert_eq!(
            greedy_with_associative_memory(&mut contextual, &tokens[..2], 3, options)?,
            generated
        );
        let (report, correct) =
            contextual.evaluate_associative_memory_suffix(&tokens, options, 3)?;
        assert_eq!(report.tokens, 3);
        assert!(report.loss.is_finite() && correct <= report.tokens);
        assert!(fixed_backbone(&contextual) == topology_and_weights);
    }
    Ok(())
}

#[test]
fn disabled_associative_readout_matches_the_backbone() -> TokenResult<()> {
    use nerva_token::{
        AssociativeReadout, AssociativeWriteRule, greedy, greedy_with_associative_memory,
    };

    let mut model = TokenModel::new(8, TokenConfig::default())?;
    let options = AssociativeReadout {
        retention: 1.0,
        mix: 0.0,
        write_rule: AssociativeWriteRule::Delta,
    };
    let tokens = [1, 3, 2, 4, 1];
    let (observed, _) = model.evaluate_associative_memory_suffix(&tokens, options, 0)?;
    assert_eq!(observed, model.evaluate(&tokens)?);
    assert_eq!(
        greedy_with_associative_memory(&mut model, &tokens, 3, options)?,
        greedy(&mut model, &tokens, 3)?
    );
    assert_eq!(
        model.associative_memory_session(options)?.stored_values(),
        0
    );
    assert!(
        model
            .associative_memory_session(AssociativeReadout {
                retention: f32::NAN,
                ..options
            })
            .is_err()
    );
    assert!(
        model
            .associative_memory_session(AssociativeReadout {
                mix: 1.1,
                ..options
            })
            .is_err()
    );
    assert!(
        model
            .evaluate_associative_memory_suffix(&[1, 8], options, 0)
            .is_err()
    );
    Ok(())
}

#[test]
fn associative_suffix_training_matches_streaming_and_preserves_topology() -> TokenResult<()> {
    use nerva::training::Sgd;
    use nerva_token::{
        AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, ModelSize,
    };

    let size = ModelSize {
        neurons: 24,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 6,
        vocabulary_size: 8,
    };
    let initial = TokenModel::from_size_with_seed(size, 29)?
        .into_model()
        .training_checkpoint()?;
    let tokens = vec![1, 2, 1, 3, 1, 2];
    let sequences = [tokens.clone()];
    let limit = NonZeroUsize::new(tokens.len() - 1).unwrap();
    let four = NonZeroUsize::new(4).unwrap();
    let identity = AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN);
    let mean = AssociativeKeyProjection::BlockMean(four);
    let affine = AssociativeKeyProjection::BlockAffine(four);
    for (rule, projection) in [
        (AssociativeWriteRule::Additive, identity),
        (AssociativeWriteRule::Delta, identity),
        (AssociativeWriteRule::Additive, mean),
        (AssociativeWriteRule::Delta, mean),
        (AssociativeWriteRule::Additive, affine),
        (AssociativeWriteRule::Delta, affine),
    ] {
        let options = AssociativeReadout {
            retention: 0.6,
            mix: 0.5,
            write_rule: rule,
        };
        let mut readout = TokenModel::from_checkpoint(&initial)?;
        let mut joint = TokenModel::from_checkpoint(&initial)?;
        let weights = readout.execution().edges().amplitudes().to_vec();
        let ids = readout.execution().edges().synapse_ids().to_vec();
        let width = readout.config().readout_width;
        assert_eq!(
            readout
                .projected_associative_memory_session(options, projection)?
                .stored_values(),
            width * projection.encoded_width(width),
        );
        let (before, _) = readout
            .evaluate_projected_associative_memory_suffix(&tokens, options, projection, 2)?;
        let optimizer = Sgd::new(0.1)?;
        let mut readout_options = options;
        let mut joint_options = options;
        let frozen = readout.train_readout_with_projected_associative_memory_on_suffix(
            &sequences,
            &mut readout_options,
            projection,
            optimizer,
            limit,
            2,
        )?;
        let trained = joint.train_batch_with_projected_associative_memory_on_suffix(
            &sequences,
            &mut joint_options,
            projection,
            optimizer,
            limit,
            2,
        )?;
        assert_eq!(frozen.tokens, 3);
        assert_eq!(trained.tokens, 3);
        assert!((frozen.loss - before.loss).abs() < 1e-6);
        assert!((trained.loss - before.loss).abs() < 1e-6);
        assert_eq!(readout_options.retention, joint_options.retention);
        assert_ne!(joint_options.retention, options.retention);
        assert_eq!(joint_options.write_rule, rule);
        assert_eq!(readout.execution().edges().amplitudes(), weights);
        assert_ne!(joint.execution().edges().amplitudes(), weights);
        assert_eq!(joint.execution().edges().synapse_ids(), ids);
        let (after, _) = readout.evaluate_projected_associative_memory_suffix(
            &tokens,
            readout_options,
            projection,
            2,
        )?;
        assert!(after.loss < before.loss);
    }
    Ok(())
}

#[test]
fn projected_association_keeps_full_values_and_handles_short_final_blocks() -> TokenResult<()> {
    use nerva::framework::mechanism::{
        AssociativeInput, BlockMean, KeyValueRow, LinearAssociativeMemory,
    };
    use nerva_token::{
        AssociativeReadout, AssociativeWriteRule, greedy_with_associative_memory,
        greedy_with_projected_associative_memory,
    };

    let config = TokenConfig {
        readout_width: 7,
        ..TokenConfig::default()
    };
    let mut baseline = TokenModel::new(8, config.clone())?;
    let mut model = TokenModel::new(8, config)?;
    let tokens = [1, 3, 5, 6, 2];
    let key_block = NonZeroUsize::new(3).unwrap();
    let options = AssociativeReadout {
        mix: 1.0,
        retention: 0.8,
        write_rule: AssociativeWriteRule::Delta,
    };
    let memory = LinearAssociativeMemory::new(
        NonZeroUsize::new(3).unwrap(),
        NonZeroUsize::new(7).unwrap(),
        options.retention,
    )?
    .with_write_rule(options.write_rule);
    let mut state = memory.initial_state()?;
    let mut session = model.projected_associative_memory_session(options, key_block)?;
    let mut observed = Vec::new();
    for token in tokens {
        let value = baseline.forward(token)?.features;
        let (encoded, ()) = BlockMean(key_block).transition(&value, &())?;
        let norm = encoded
            .means()
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let key = encoded
            .means()
            .iter()
            .map(|&x| {
                if norm == 0.0 {
                    x
                } else {
                    (f64::from(x) / norm) as f32
                }
            })
            .collect::<Vec<_>>();
        let (expected, next) = memory.transition(
            &AssociativeInput {
                query: key.clone(),
                write: Some(KeyValueRow { key, value }),
            },
            &state,
        )?;
        state = next;
        let step = session.forward(token)?;
        assert_eq!(step.features, expected);
        assert_eq!(step.features.len(), 7);
        assert_eq!(session.stored_values(), 21);
        observed.push(step);
    }
    session.reset()?;
    for (token, prior) in tokens.into_iter().zip(observed) {
        assert_eq!(session.forward(token)?, prior);
    }
    drop(session);
    let generated =
        greedy_with_projected_associative_memory(&mut model, &tokens[..2], 3, options, key_block)?;
    assert_eq!(generated.len(), 5);
    assert_eq!(&generated[..2], &tokens[..2]);
    assert_eq!(
        greedy_with_projected_associative_memory(
            &mut model,
            &tokens[..2],
            3,
            options,
            NonZeroUsize::MIN
        )?,
        greedy_with_associative_memory(&mut model, &tokens[..2], 3, options)?
    );
    let (observed, _) =
        model.evaluate_projected_associative_memory_suffix(&tokens, options, key_block, 2)?;
    assert_eq!(observed.tokens, 2);
    assert!(observed.loss.is_finite());
    Ok(())
}
