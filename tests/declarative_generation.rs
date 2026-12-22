use nerva::core::continuous::ContinuousParams;
use nerva_token::{
    GreedySessionCommand, MultiScaleReadout, SamplingOptions, SplitMix64, TokenConfig, TokenModel, TokenResult, Tokenizer, greedy,
    greedy_with_memory, sample_space_boundary,
};

#[test]
fn greedy_session_carries_context_across_chunks_and_resets_it() -> TokenResult<()> {
    use GreedySessionCommand::{Append, Generate, Reset};

    let mut model = TokenModel::new(4, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let readout = Some(MultiScaleReadout { mix: 0.3, retentions: vec![0.25, 0.99] });
    let prompt = vec![1, 0, 2];
    let expected = model.greedy_declarative(&prompt, 260, readout.clone())?;
    let extra = [3, 0];
    let mut second_prompt = expected.clone();
    second_prompt.extend(extra);
    let expected_after_append = model.greedy_declarative(&second_prompt, 7, readout.clone())?;
    let noise = model.execution().noise_stream_state();
    let time = model.execution().state().time();
    let mut actual = Vec::new();
    model.run_greedy_session(
        readout.clone(),
        [
            Append(prompt[..1].to_vec()), Append(prompt[1..].to_vec()),
            Generate(256), Generate(4), Append(extra.to_vec()), Generate(7),
            Reset, Append(prompt.clone()), Generate(256),
        ].into_iter().map(Ok),
        |chunk| { actual.push(chunk.to_vec()); Ok(()) },
    )?;
    assert_eq!(actual[0], expected[prompt.len()..prompt.len()+256]);
    assert_eq!(actual[1], expected[prompt.len()+256..]);
    assert_eq!(actual[2], expected_after_append[second_prompt.len()..]);
    assert_eq!(actual[0], actual[3]);
    assert_eq!(model.execution().noise_stream_state(), noise);
    assert_eq!(model.execution().state().time(), time);
    assert!(model.run_greedy_session(readout, [Ok(Reset), Ok(Generate(1))], |_| Ok(())).is_err());
    Ok(())
}

#[test]
fn sampled_session_preserves_rng_and_repetition_history_until_reset() -> TokenResult<()> {
    use nerva_token::GenerationSessionCommand::{Append, Generate, Reset};

    let mut model = TokenModel::new(4, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let readout = Some(MultiScaleReadout { mix: 0.3, retentions: vec![0.25, 0.99] });
    let options = SamplingOptions {
        temperature: 0.8,
        top_p: 0.85,
        repetition_penalty: 1.35,
        repetition_window: 7,
    };
    let prompt = vec![1, 0, 2, 1, 0, 2, 3, 1, 2];
    let expected = model.sample_declarative(
        &prompt, 260, readout.clone(), options, &mut SplitMix64::new(73),
    )?;
    let noise = model.execution().noise_stream_state();
    let mut actual = Vec::new();
    model.run_sampled_session(
        readout,
        [
            Append(prompt[..3].to_vec()), Append(prompt[3..].to_vec()),
            Generate(256), Generate(4), Reset, Append(prompt.clone()), Generate(260),
        ].into_iter().map(Ok),
        options, 73,
        |chunk| { actual.push(chunk.to_vec()); Ok(()) },
    )?;
    assert_eq!(actual[0], expected[prompt.len()..prompt.len()+256]);
    assert_eq!(actual[1], expected[prompt.len()+256..]);
    assert_eq!(actual[2], expected[prompt.len()..]);
    assert_eq!(model.execution().noise_stream_state(), noise);
    Ok(())
}

#[test]
fn space_boundary_keeps_the_prompt_and_sampling_state_isolated() -> TokenResult<()> {
    let tokenizer = Tokenizer::train_bpe(" ab", &[" ab ab ab ab"], 3)?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let options = SamplingOptions::default();
    let mut first = SplitMix64::new(73);
    let mut replay = first.clone();
    let continuation = sample_space_boundary(&mut model, &tokenizer, "b ", 8, None, options, &mut first)?;
    assert_eq!(
        continuation,
        sample_space_boundary(&mut model, &tokenizer, "b ", 8, None, options, &mut replay)?
    );
    assert_eq!(first, replay);
    assert_eq!(model.execution().state().time().0, 0);
    let mut merged_space = false;
    for seed in 0..16 {
        let mut rng = SplitMix64::new(seed);
        let suffix = sample_space_boundary(&mut model, &tokenizer, "b ", 1, None, options, &mut rng)?;
        assert_eq!(tokenizer.encode(&format!(" {suffix}"))?.len(), 1);
        merged_space |= !suffix.is_empty();
    }
    assert!(merged_space);


    let plain = Tokenizer::from_text(" ab");
    let mut model = TokenModel::new(plain.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let prompt = plain.encode("b ")?;
    let mut first = SplitMix64::new(73);
    let mut replay = first.clone();
    let regular = model.sample_declarative(&prompt, 8, None, options, &mut first)?;
    assert_eq!(
        plain.decode(&regular[prompt.len()..])?,
        sample_space_boundary(&mut model, &plain, "b ", 8, None, options, &mut replay)?
    );
    assert_eq!(first, replay);
    Ok(())
}

#[test]
fn declarative_sampling_replays_without_advancing_model_state() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.forward(3)?;
    let activity = model.execution().outputs().to_vec();
    let time = model.execution().state().time();
    let noise = model.execution().noise_stream_state();
    let mut reference = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    let prompt = [0, 3, 5, 2];
    let options = SamplingOptions {
        temperature: 0.8,
        top_p: 0.9,
        ..SamplingOptions::default()
    };
    let mut rng = SplitMix64::new(73);
    let backbone = model.sample_declarative(&prompt, 8, None, options, &mut rng)?;
    let memory = MultiScaleReadout { mix: 0.0, retentions: vec![0.25, 0.75] };
    let mut replay = SplitMix64::new(73);
    assert_eq!(
        model.sample_declarative(&prompt, 8, Some(memory), options, &mut replay)?,
        backbone
    );
    assert_eq!(rng, replay);
    assert_eq!(&backbone[..prompt.len()], &prompt);
    assert_eq!(backbone.len(), prompt.len() + 8);
    assert_eq!(model.execution().outputs(), activity);
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().noise_stream_state(), noise);
    assert_eq!(model.next_random(), reference.next_random());
    assert!(model.sample_declarative(&[6], 1, None, options, &mut replay).is_err());
    Ok(())
}

#[test]
fn declarative_generation_matches_native_continuous_generation() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let prompt = [0, 3, 5, 2];
    assert!(model.greedy_declarative(&prompt, 4, None).is_err());
    model.use_continuous_backbone(ContinuousParams::default())?;

    let native = greedy(&mut model, &prompt, 8)?;
    let activity = model.execution().outputs().to_vec();
    let time = model.execution().state().time();
    let rng = model.execution().noise_stream_state();
    assert_eq!(native, model.greedy_declarative(&prompt, 8, None)?);
    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    let with_memory = model.greedy_declarative(&prompt, 8, Some(memory.clone()))?;
    assert_eq!(
        with_memory,
        model.greedy_declarative(&prompt, 8, Some(memory.clone()))?
    );
    assert_eq!(model.execution().outputs(), activity);
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().noise_stream_state(), rng);
    assert_eq!(
        with_memory,
        greedy_with_memory(&mut model, &prompt, 8, memory)?
    );
    assert!(model.greedy_declarative(&[6], 1, None).is_err());
    Ok(())
}

#[test]
fn declarative_evaluation_matches_native_full_and_suffix_reports() -> TokenResult<()> {
    for seed in [11, 37, 91] {
        let mut model = TokenModel::new(
            6,
            TokenConfig {
                seed,
                ..TokenConfig::default()
            },
        )?;
        model.use_continuous_backbone(ContinuousParams::default())?;
        let tokens = [0, 3, 5, 2, 0, 1, 4];
        let memory = MultiScaleReadout {
            retentions: vec![0.2, 0.8],
            mix: 0.6,
        };
        assert_eq!(
            model.evaluate_declarative_suffix(&tokens, 0, None)?.0,
            model.evaluate(&tokens)?
        );
        let before = model.execution().state().time();
        let activity = model.execution().outputs().to_vec();
        let declarative = model.evaluate_declarative_suffix(&tokens, 3, Some(memory.clone()))?;
        assert_eq!(declarative.0.tokens, 3);
        assert_eq!(model.execution().state().time(), before);
        assert_eq!(model.execution().outputs(), activity);
        assert_eq!(
            declarative,
            model.evaluate_memory_suffix(&tokens, memory, 3)?
        );
        assert!(
            model
                .evaluate_declarative_suffix(&tokens, tokens.len() - 1, None)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn declarative_batch_reuses_plan_with_independent_noisy_state() -> TokenResult<()> {
    use nerva::core::stochastic::{AdditiveNoise, NoiseDistribution};

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.02,
        }),
        ..ContinuousParams::default()
    })?;
    model.forward(2)?;
    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    let sequences = vec![vec![0, 3, 5, 2], vec![2, 0, 1, 4, 2], vec![0, 3, 5, 2]];
    let initial_time = model.execution().state().time();
    let initial_rng = model.execution().noise_stream_state();
    let singles = sequences
        .iter()
        .map(|tokens| model.evaluate_declarative_suffix(tokens, 1, Some(memory.clone())))
        .collect::<TokenResult<Vec<_>>>()?;
    let batch = model.evaluate_declarative_batch(&sequences, 1, Some(memory.clone()))?;
    assert_eq!(singles, batch);
    assert_eq!(batch[0], batch[2]);
    assert!(
        model
            .evaluate_declarative_batch(&[], 1, Some(memory.clone()))?
            .is_empty()
    );
    assert!(
        model
            .evaluate_declarative_batch(&[vec![0, 3, 5], vec![0, 1]], 1, Some(memory))
            .is_err()
    );
    assert_eq!(model.execution().state().time(), initial_time);
    assert_eq!(model.execution().noise_stream_state(), initial_rng);
    Ok(())
}

#[test]
fn declarative_association_matches_native_projection_and_generation() -> TokenResult<()> {
    use nerva_token::{
        AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, DeclarativeReadout,
        greedy_with_projected_associative_memory,
    };
    use std::num::NonZeroUsize;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let prompt = [0, 3, 5, 2, 1, 0];
    let sequences = vec![prompt.to_vec(), vec![2, 4, 1, 0, 5]];
    let block = NonZeroUsize::new(5).unwrap();
    for key_projection in [
        AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN),
        AssociativeKeyProjection::BlockMean(block),
        AssociativeKeyProjection::BlockAffine(block),
    ] {
        for write_rule in [AssociativeWriteRule::Additive, AssociativeWriteRule::Delta] {
            let options = AssociativeReadout {
                retention: 0.8,
                mix: 0.45,
                write_rule,
            };
            let readout = DeclarativeReadout::Associative {
                options,
                key_projection,
            };
            let reports = model.evaluate_declarative_batch(&sequences, 1, readout.clone())?;
            for (sequence, report) in sequences.iter().zip(reports) {
                assert_eq!(
                    report,
                    model.evaluate_projected_associative_memory_suffix(
                        sequence,
                        options,
                        key_projection,
                        1,
                    )?
                );
            }
            assert_eq!(
                model.greedy_declarative(&prompt, 5, readout)?,
                greedy_with_projected_associative_memory(
                    &mut model,
                    &prompt,
                    5,
                    options,
                    key_projection,
                )?
            );
        }
    }
    Ok(())
}

#[test]
fn declarative_attention_matches_native_after_the_window_wraps() -> TokenResult<()> {
    use nerva_token::{
        AttentionReadout, DeclarativeReadout, DiscardedMassBudget, WindowAttentionSelection,
    };
    use std::num::NonZeroUsize;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.initialize_attention_relative_bias(vec![0.1, -0.05, 0.02])?;
    let tokens = [0, 3, 5, 2, 1, 0, 4, 3];
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.45,
        rotary_base: Some(10_000.0),
    };
    for projected in [false, true] {
        if projected {
            model.enable_trainable_attention_scales()?;
        }
        for selection in [
            WindowAttentionSelection::Dense,
            WindowAttentionSelection::TopK(NonZeroUsize::MIN),
            WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.3).unwrap()),
        ] {
            let (report, hits) = model.evaluate_declarative_suffix(
                &tokens,
                0,
                DeclarativeReadout::Attention { options, selection },
            )?;
            let mut session = match selection {
                WindowAttentionSelection::Dense => model.attention_session(options)?,
                WindowAttentionSelection::TopK(keys) => {
                    model.top_k_attention_session(options, keys)?
                }
                WindowAttentionSelection::Mass(budget) => {
                    model.mass_attention_session(options, budget)?
                }
            };
            let mut expected = 0.0;
            let mut expected_hits = 0;
            for pair in tokens.windows(2) {
                let logits = session.forward(pair[0])?.logits;
                let (winner, &largest) = logits
                    .iter()
                    .enumerate()
                    .max_by(|(a_index, a), (b_index, b)| {
                        a.total_cmp(b).then_with(|| b_index.cmp(a_index))
                    })
                    .unwrap();
                let normalizer = logits
                    .iter()
                    .map(|score| (score - largest).exp())
                    .sum::<f32>();
                expected += largest + normalizer.ln() - logits[pair[1]];
                expected_hits += usize::from(winner == pair[1]);
            }
            assert_eq!(session.cached_tokens(), options.window.get());
            assert_eq!(report.tokens, tokens.len() - 1);
            assert!((report.loss - expected / report.tokens as f32).abs() < 1e-6);
            assert_eq!(hits, expected_hits);
        }
    }
    Ok(())
}

#[test]
fn declarative_cascade_preserves_stage_order_and_session_boundaries() -> TokenResult<()> {
    use nerva_token::{AttentionReadout, DeclarativeReadout, WindowAttentionSelection};
    use std::num::NonZeroUsize;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.initialize_attention_relative_bias(vec![-4.0, 4.0, 0.0])?;
    let sequence = vec![0, 3, 5, 2, 1, 0, 4, 3];
    let memory = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    });
    let attention = DeclarativeReadout::Attention {
        options: AttentionReadout {
            window: NonZeroUsize::new(3).unwrap(),
            mix: 0.5,
            rotary_base: Some(10_000.0),
        },
        selection: WindowAttentionSelection::TopK(NonZeroUsize::MIN),
    };
    let flat = DeclarativeReadout::Cascade(vec![memory.clone(), attention.clone(), memory.clone()]);
    let nested = DeclarativeReadout::Cascade(vec![
        memory.clone(),
        DeclarativeReadout::Cascade(vec![
            DeclarativeReadout::Backbone,
            attention.clone(),
            DeclarativeReadout::Cascade(vec![]),
        ]),
        memory.clone(),
    ]);
    let reference = model.evaluate_declarative_suffix(&sequence, 1, flat.clone())?;
    assert_eq!(
        model.evaluate_declarative_batch(&[sequence.clone(), sequence.clone()], 1, nested)?,
        vec![reference; 2]
    );

    let reordered = DeclarativeReadout::Cascade(vec![attention, memory.clone(), memory.clone()]);
    assert_ne!(
        model
            .evaluate_declarative_suffix(&sequence, 1, reordered)?
            .0
            .loss,
        reference.0.loss
    );
    let doubled_memory = DeclarativeReadout::Cascade(vec![memory.clone(), memory.clone()]);
    assert_ne!(
        model
            .evaluate_declarative_suffix(&sequence, 1, doubled_memory)?
            .0
            .loss,
        model
            .evaluate_declarative_suffix(&sequence, 1, memory)?
            .0
            .loss
    );
    assert_eq!(
        model.greedy_declarative(&sequence, 4, flat.clone())?,
        model.greedy_declarative(&sequence, 4, flat)?
    );
    assert_eq!(
        model.evaluate_declarative_suffix(&sequence, 1, DeclarativeReadout::Cascade(vec![]))?,
        model.evaluate_declarative_suffix(&sequence, 1, None)?
    );
    Ok(())
}

#[test]
fn parallel_contexts_share_inputs_and_isolate_branch_states() -> TokenResult<()> {
    use nerva_token::{AttentionReadout, DeclarativeReadout, WindowAttentionSelection};
    use std::num::NonZeroUsize;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.initialize_attention_relative_bias(vec![-4.0, 4.0, 0.0])?;
    let tokens = vec![0, 3, 5, 2, 1, 0, 4, 3];
    let memory = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    });
    let attention = DeclarativeReadout::Attention {
        options: AttentionReadout {
            window: NonZeroUsize::new(3).unwrap(),
            mix: 0.5,
            rotary_base: Some(10_000.0),
        },
        selection: WindowAttentionSelection::TopK(NonZeroUsize::MIN),
    };
    let parallel = |left, right, right_weight| DeclarativeReadout::Parallel {
        left: Box::new(left),
        right: Box::new(right),
        right_weight,
    };
    let single = model.evaluate_declarative_suffix(&tokens, 1, memory.clone())?;
    assert_eq!(
        model.evaluate_declarative_suffix(
            &tokens,
            1,
            parallel(memory.clone(), memory.clone(), 0.5)
        )?,
        single
    );
    let left = DeclarativeReadout::Cascade(vec![attention.clone(), memory.clone()]);
    let right = parallel(DeclarativeReadout::Backbone, attention, 0.5);
    let readout = parallel(left.clone(), right.clone(), 0.25);
    let expected = model.evaluate_declarative_suffix(&tokens, 1, readout.clone())?;
    assert_eq!(
        expected,
        model.evaluate_declarative_suffix(
            &tokens,
            1,
            parallel(right.clone(), left.clone(), 0.75)
        )?
    );
    assert_eq!(
        model.evaluate_declarative_suffix(&tokens, 1, left.clone())?,
        model.evaluate_declarative_suffix(
            &tokens,
            1,
            parallel(left.clone(), right.clone(), 0.0)
        )?
    );
    assert_eq!(
        model.evaluate_declarative_batch(&[tokens.clone(), tokens.clone()], 1, readout)?,
        vec![expected; 2]
    );
    assert!(
        model
            .evaluate_declarative_suffix(&tokens, 1, parallel(left, right, f32::NAN))
            .is_err()
    );

    let too_deep = (0..64).fold(memory, |inner, _| DeclarativeReadout::Cascade(vec![inner]));
    assert!(
        model
            .evaluate_declarative_suffix(&tokens, 1, too_deep)
            .is_err()
    );
    Ok(())
}

#[test]
fn conditional_readout_can_select_context_or_backbone() -> TokenResult<()> {
    use nerva_token::DeclarativeReadout;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let tokens = [0, 3, 5, 2, 1, 0, 4, 3];
    let memory = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    });
    let route = |min_rms| DeclarativeReadout::Conditional {
        min_rms,
        when_high: Box::new(memory.clone()),
        when_low: Box::new(DeclarativeReadout::Backbone),
    };
    assert_eq!(
        model.evaluate_declarative_suffix(&tokens, 1, route(0.0))?,
        model.evaluate_declarative_suffix(&tokens, 1, memory.clone())?
    );
    assert_eq!(
        model.evaluate_declarative_suffix(&tokens, 1, route(f32::MAX))?,
        model.evaluate_declarative_suffix(&tokens, 1, None)?
    );
    assert!(
        model
            .evaluate_declarative_suffix(&tokens, 1, route(f32::NAN))
            .is_err()
    );
    Ok(())
}

#[test]
fn profiled_declarative_batch_counts_prefix_and_unused_branch_budget() -> TokenResult<()> {
    use nerva_token::DeclarativeReadout;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let sequences = vec![vec![0, 3, 5, 2, 1], vec![2, 1, 0, 4, 3]];
    let route = |min_rms| DeclarativeReadout::Conditional {
        min_rms,
        when_high: Box::new(DeclarativeReadout::MultiScale(MultiScaleReadout {
            retentions: vec![0.2, 0.8],
            mix: 0.6,
        })),
        when_low: Box::new(DeclarativeReadout::Backbone),
    };
    for (threshold, high, calls, visits) in [(0.0, true, 5, 7), (f32::MAX, false, 3, 5)] {
        let config = route(threshold);
        let reference = model.evaluate_declarative_batch(&sequences, 2, config.clone())?;
        let profiles = model.evaluate_declarative_batch_profiled(&sequences, 2, config)?;
        assert_eq!(profiles.len(), sequences.len());
        for (profile, expected) in profiles.iter().zip(reference) {
            assert_eq!((profile.report, profile.correct), expected);
            assert_eq!(profile.report.tokens, 2);
            assert_eq!(profile.executed_tokens, 4);
            assert_eq!(profile.budget_per_token.calls, 5);
            assert_eq!(profile.budget_per_token.node_visits, 7);
            assert_eq!(profile.executed.calls, calls * 4);
            assert_eq!(profile.executed.node_visits, visits * 4);
            assert_eq!(profile.executed.decisions.len(), 1);
            let decisions = profile.executed.decisions.values().next().unwrap();
            assert_eq!(decisions.when_true, usize::from(high) * 4);
            assert_eq!(decisions.when_false, usize::from(!high) * 4);
        }
    }
    Ok(())
}

#[test]
fn soft_gate_supports_nested_contexts_and_checks_width() -> TokenResult<()> {
    use nerva_token::DeclarativeReadout;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let tokens = [0, 3, 5, 2, 1, 0, 4, 3];
    let memory = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    });
    let nested = DeclarativeReadout::Cascade(vec![memory.clone(), memory]);
    let gate = |rms_width| DeclarativeReadout::SoftGate {
        rms_center: 0.5,
        rms_width,
        when_high: Box::new(nested.clone()),
        when_low: Box::new(nested.clone()),
    };
    assert_eq!(
        model.evaluate_declarative_suffix(&tokens, 1, gate(0.1))?,
        model.evaluate_declarative_suffix(&tokens, 1, nested.clone())?
    );
    for width in [0.0, -0.1, f32::INFINITY, f32::NAN] {
        assert!(
            model
                .evaluate_declarative_suffix(&tokens, 1, gate(width))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn packed_declarative_contexts_match_serial_with_noisy_ragged_sequences() -> TokenResult<()> {
    use nerva::core::stochastic::{AdditiveNoise, NoiseDistribution};
    use nerva_token::{AttentionReadout, DeclarativeReadout, WindowAttentionSelection};
    use std::num::NonZeroUsize;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.02,
        }),
        ..ContinuousParams::default()
    })?;
    model.forward(2)?;
    let time = model.execution().state().time();
    let rng = model.execution().noise_stream_state();
    let readout = DeclarativeReadout::Cascade(vec![
        DeclarativeReadout::MultiScale(MultiScaleReadout {
            mix: 0.5,
            retentions: vec![0.2, 0.8],
        }),
        DeclarativeReadout::Attention {
            options: AttentionReadout {
                mix: 0.4,
                window: NonZeroUsize::new(2).unwrap(),
                rotary_base: Some(10_000.0),
            },
            selection: WindowAttentionSelection::Dense,
        },
    ]);
    let sequences = vec![
        vec![2, 3, 5],
        vec![1, 0, 4, 3, 2, 5],
        vec![2, 3, 5],
        vec![5, 0, 4, 2],
    ];
    let serial = model.evaluate_declarative_batch(&sequences, 1, readout.clone())?;
    let packed = model.evaluate_declarative_batch_packed(&sequences, 1, readout)?;
    assert_eq!(packed, serial);
    assert_eq!(packed[0], packed[2]);
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().noise_stream_state(), rng);
    Ok(())
}

#[test]
fn branched_generation_matches_replayed_prompts_with_noise_and_memory() -> TokenResult<()> {
    use nerva::core::stochastic::{AdditiveNoise, NoiseDistribution};

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.02,
        }),
        ..ContinuousParams::default()
    })?;
    model.forward(2)?;
    let time = model.execution().state().time();
    let noise = model.execution().noise_stream_state();
    let prefix = [0, 3, 5];
    let suffixes = vec![vec![2, 1], vec![], vec![4], vec![2, 1], vec![1, 0, 3, 5]];
    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    for count in [0, 8] {
        let generated =
            model.greedy_declarative_branches(&prefix, &suffixes, count, Some(memory.clone()))?;
        let (packed, profile) = model.greedy_declarative_branches_packed_profiled(
            &prefix, &suffixes, count, Some(memory.clone()),
        )?;
        assert_eq!(generated, packed);
        let waves = prefix.len() + 4 + count;
        let transitions = prefix.len() + 9 + suffixes.len() * count;
        assert_eq!(profile.output_projections, suffixes.len() * count);
        if count == 0 {
            assert!(profile.output_projection_time.is_zero());
        }
        assert_eq!(profile.token_waves, waves);
        assert_eq!(profile.token_transitions, transitions);
        assert_eq!(profile.lane_iterations, (transitions * 4) as u64);
        assert_eq!(profile.packed_iterations, (waves * 4) as u64);
        assert_eq!(profile.peak_active_lanes, if count == 0 { 4 } else { 5 });
        for (suffix, output) in suffixes.iter().zip(generated) {
            let prompt = [prefix.as_slice(), suffix.as_slice()].concat();
            assert_eq!(output, model.greedy_declarative(&prompt, count, Some(memory.clone()))?);
        }
    }
    assert!(model.greedy_declarative_branches(&prefix, &[vec![6]], 1, None).is_err());
    assert!(model.greedy_declarative_branches(&[], &suffixes, 1, None).is_err());
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().noise_stream_state(), noise);
    Ok(())
}

#[test]
fn sized_learning_rates_leave_initial_predictions_identical() -> TokenResult<()> {
    use nerva_token::ModelSize;
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 2,
        context_length: 6,
        vocabulary_size: 6,
    };
    let mut baseline = TokenModel::from_size_with_seed(size, 17)?.into_model();
    let mut faster = TokenModel::from_size_with_learning_rates(size, 17, 0.001, 0.02)?.into_model();
    assert_eq!(faster.config().backbone_learning_rate, 0.001);
    let inputs = [vec![0, 3, 5, 2, 1, 0]];
    assert_eq!(baseline.forward(0)?.logits, faster.forward(0)?.logits);
    baseline.train_batch_through_sequence(&inputs, None, None)?;
    faster.train_batch_through_sequence(&inputs, None, None)?;
    assert_ne!(
        baseline.execution().network().synapses().map(|edge| edge.weight()).collect::<Vec<_>>(),
        faster.execution().network().synapses().map(|edge| edge.weight()).collect::<Vec<_>>(),
    );
    assert!(TokenModel::from_size_with_learning_rates(size, 17, f32::NAN, 0.02).is_err());
    Ok(())
}
