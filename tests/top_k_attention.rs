use nerva::compute::tensor::attention::{Attention, AttentionMask, TopKAttention};
use nerva_token::{
    AttentionReadout, TokenConfig, TokenModel, TokenResult, greedy_with_top_k_attention,
};
use std::num::NonZeroUsize;

#[test]
fn streaming_top_k_reuses_causal_keys_after_wrap() -> TokenResult<()> {
    let mut baseline = TokenModel::new(8, TokenConfig::default())?;
    let mut model = TokenModel::new(8, TokenConfig::default())?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.4,
        rotary_base: None,
    };
    let k = NonZeroUsize::MIN;
    let mut session = model.top_k_attention_session(options, k)?;
    let tokens = [1, 2, 3, 5, 6, 0, 1, 7];
    let mut history = Vec::new();
    for (position, token) in tokens.into_iter().enumerate() {
        let features = baseline.forward(token)?.features;
        let width = features.len();
        history.extend_from_slice(&features);
        let visible = (position + 1).min(options.window.get());
        let keys = &history[history.len() - visible * width..];
        let tape = Attention::forward_top_k(
            &features,
            keys,
            keys,
            width,
            width,
            TopKAttention {
                keys: k,
                mask: AttentionMask::Causal {
                    query_offset: visible - 1,
                },
                relative_bias: &[],
            },
        )?;
        let observed = session.forward(token)?;
        if position == 0 {
            assert_eq!(observed.features, features);
        } else {
            for ((&value, &context), feature) in
                features.iter().zip(tape.output()).zip(observed.features)
            {
                assert_eq!(feature, (1.0 - options.mix) * value + options.mix * context);
            }
        }
        assert_eq!(session.cached_tokens(), visible);
    }
    drop(session);
    let first = greedy_with_top_k_attention(&mut model, &tokens[..2], 4, options, k)?;
    let second = greedy_with_top_k_attention(&mut model, &tokens[..2], 4, options, k)?;
    assert_eq!(first, second);
    assert_eq!(first.len(), 6);
    Ok(())
}

#[test]
fn top_k_training_matches_streaming_loss_and_keeps_topology() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut model = TokenModel::new(8, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.enable_trainable_attention_scales()?;
    model.initialize_attention_relative_bias(vec![0.1, -0.3, 0.2])?;
    let sequence = vec![1, 2, 1, 3, 4, 2, 7];
    let options = AttentionReadout {
        window: NonZeroUsize::new(4).unwrap(),
        mix: 0.55,
        rotary_base: Some(100.0),
    };
    let k = NonZeroUsize::new(2).unwrap();
    let first = 3;
    let score = |model: &mut TokenModel| -> TokenResult<f32> {
        let mut session = model.top_k_attention_session(options, k)?;
        let mut loss = 0.0;
        for (index, pair) in sequence.windows(2).enumerate() {
            let logits = session.forward(pair[0])?.logits;
            if index >= first {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                loss += max
                    + logits
                        .iter()
                        .map(|value| (value - max).exp())
                        .sum::<f32>()
                        .ln()
                    - logits[pair[1]];
            }
        }
        Ok(loss / (sequence.len() - 1 - first) as f32)
    };

    let before = score(&mut model)?;
    let edges = model.execution().edges().synapse_ids().to_vec();
    let report = model.train_batch_with_top_k_attention_on_suffix(
        std::slice::from_ref(&sequence),
        options,
        k,
        first,
    )?;
    assert_eq!(report.tokens, sequence.len() - 1 - first);
    assert!((report.loss - before).abs() < 1e-5);
    assert!(score(&mut model)? < before);
    assert_eq!(model.execution().edges().synapse_ids(), edges);
    Ok(())
}

#[test]
fn full_top_k_training_replays_dense_attention() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut dense = TokenModel::new(8, TokenConfig::default())?;
    dense.use_continuous_backbone(ContinuousParams::default())?;
    let mut sparse = TokenModel::from_checkpoint(&dense.training_checkpoint()?)?;
    let sequences = [vec![1, 2, 3, 4, 5]];
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.5,
        rotary_base: None,
    };
    assert_eq!(
        dense.train_batch_with_attention_on_suffix(&sequences, options, 1)?,
        sparse.train_batch_with_top_k_attention_on_suffix(
            &sequences,
            options,
            options.window,
            1
        )?
    );
    assert_eq!(dense.execution().network(), sparse.execution().network());
    assert_eq!(dense.forward(2)?, sparse.forward(2)?);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_backbone_matches_cpu_with_count_and_mass_selection() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut cpu = TokenModel::new(8, TokenConfig::default())?;
    cpu.use_continuous_backbone(ContinuousParams::default())?;
    cpu.initialize_attention_relative_bias(vec![-32.0, 1.0, 0.0])?;
    let mut cuda = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
    cuda.use_cuda(0)?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.55,
        rotary_base: Some(100.0),
    };
    for count in [1, 2] {
        let keys = NonZeroUsize::new(count).unwrap();
        let mut host = cpu.top_k_attention_session(options, keys)?;
        let mut device = cuda.top_k_attention_session(options, keys)?;
        for token in [1, 2, 3, 5, 6, 0, 1, 7] {
            let expected = host.forward(token)?;
            let observed = device.forward(token)?;
            for (lhs, rhs) in expected.logits.iter().zip(&observed.logits) {
                assert!((lhs - rhs).abs() < 1e-5, "k {count}, CPU {lhs}, CUDA {rhs}");
            }
            assert_eq!(host.cached_tokens(), device.cached_tokens());
        }
    }
    let budget = nerva_token::DiscardedMassBudget::new(0.35).unwrap();
    for options in [
        options,
        AttentionReadout {
            window: NonZeroUsize::new(513).unwrap(),
            ..options
        },
    ] {
        let mut host = cpu.mass_attention_session(options, budget)?;
        let mut hybrid = cuda.mass_attention_session(options, budget)?;
        for token in [1, 2, 3, 5, 6, 0, 1, 7] {
            let expected = host.forward(token)?;
            let observed = hybrid.forward(token)?;
            for (lhs, rhs) in expected.logits.iter().zip(&observed.logits) {
                assert!(
                    (lhs - rhs).abs() < 1e-5,
                    "mass budget CPU {lhs}, CUDA {rhs}"
                );
            }
            assert_eq!(host.cached_tokens(), hybrid.cached_tokens());
        }
    }
    Ok(())
}

#[test]
fn mass_attention_session_matches_tape_and_resets_after_wrap() -> TokenResult<()> {
    use nerva::compute::tensor::{attention::MassAttention, positions::Rotary};
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::{DiscardedMassBudget, greedy_with_mass_attention};

    let mut baseline = TokenModel::new(8, TokenConfig::default())?;
    baseline.use_continuous_backbone(ContinuousParams::default())?;
    let bias = [0.0, -0.5, 0.4];
    baseline.initialize_attention_relative_bias(bias.to_vec())?;
    let mut model = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
    let topology = model.execution().network().clone();
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.4,
        rotary_base: Some(100.0),
    };
    let budget = DiscardedMassBudget::new(0.35).unwrap();
    let tokens = [1, 2, 3, 5, 6, 0, 1, 7];
    let mut session = model.mass_attention_session(options, budget)?;
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut first_pass = Vec::new();
    for (position, token) in tokens.into_iter().enumerate() {
        let features = baseline.forward(token)?.features;
        let width = features.len();
        let query = Rotary::new(width, 100.0)?.forward(&features, position)?;
        keys.extend_from_slice(&query);
        values.extend_from_slice(&features);
        let visible = (position + 1).min(options.window.get());
        let start = keys.len() - visible * width;
        let expected = Attention::forward_with_mass_budget(
            &query,
            &keys[start..],
            &values[start..],
            width,
            width,
            MassAttention {
                mask: AttentionMask::Causal {
                    query_offset: visible - 1,
                },
                relative_bias: &bias,
                budget,
            },
        )?;
        let observed = session.forward(token)?;
        if position == 0 {
            assert_eq!(observed.features, features);
        } else {
            for ((&direct, &context), feature) in features
                .iter()
                .zip(expected.output())
                .zip(&observed.features)
            {
                assert_eq!(
                    *feature,
                    (1.0 - options.mix) * direct + options.mix * context
                );
            }
        }
        assert_eq!(
            session.last_host_attention_keys(),
            expected.selected_key_counts().next(),
        );
        assert_eq!(session.cached_tokens(), visible);
        first_pass.push(observed);
    }
    drop(session);
    let mut replay = model.mass_attention_session(options, budget)?;
    assert_eq!(replay.cached_tokens(), 0);
    assert_eq!(replay.last_host_attention_keys(), None);
    for (token, expected) in tokens.into_iter().zip(first_pass) {
        assert_eq!(replay.forward(token)?, expected);
    }
    drop(replay);
    let generated = greedy_with_mass_attention(&mut model, &tokens[..2], 4, options, budget)?;
    assert_eq!(generated.len(), 6);
    assert_eq!(&generated[..2], &tokens[..2]);
    assert_eq!(
        greedy_with_mass_attention(&mut model, &tokens[..2], 4, options, budget)?,
        generated
    );
    assert_eq!(model.execution().network(), &topology);
    Ok(())
}

#[test]
fn mass_attention_training_matches_streaming_suffix_loss() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::DiscardedMassBudget;

    let mut model = TokenModel::new(8, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.enable_trainable_attention_scales()?;
    model.initialize_attention_relative_bias(vec![0.1, -0.3, 0.2])?;
    let sequence = vec![1, 2, 1, 3, 4, 2, 7];
    let options = AttentionReadout {
        window: NonZeroUsize::new(4).unwrap(),
        mix: 0.55,
        rotary_base: Some(100.0),
    };
    let budget = DiscardedMassBudget::new(0.35).unwrap();
    let first = 3;
    let score = |model: &mut TokenModel| -> TokenResult<f32> {
        let mut session = model.mass_attention_session(options, budget)?;
        let mut loss = 0.0;
        for (index, pair) in sequence.windows(2).enumerate() {
            let logits = session.forward(pair[0])?.logits;
            if index >= first {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                loss += max
                    + logits
                        .iter()
                        .map(|value| (value - max).exp())
                        .sum::<f32>()
                        .ln()
                    - logits[pair[1]];
            }
        }
        Ok(loss / (sequence.len() - 1 - first) as f32)
    };

    let before = score(&mut model)?;
    let edges = model.execution().edges().synapse_ids().to_vec();
    let report = model.train_batch_with_mass_attention_on_suffix(
        std::slice::from_ref(&sequence),
        options,
        budget,
        first,
    )?;
    assert_eq!(report.tokens, sequence.len() - 1 - first);
    assert!((report.loss - before).abs() < 1e-5);
    assert!(score(&mut model)? < before);
    assert_eq!(model.execution().edges().synapse_ids(), edges);
    Ok(())
}

#[test]
fn zero_mass_budget_training_replays_dense_attention() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::DiscardedMassBudget;

    let mut dense = TokenModel::new(8, TokenConfig::default())?;
    dense.use_continuous_backbone(ContinuousParams::default())?;
    let mut budgeted = TokenModel::from_checkpoint(&dense.training_checkpoint()?)?;
    let sequences = [vec![1, 2, 3, 4, 5]];
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.5,
        rotary_base: None,
    };
    assert_eq!(
        dense.train_batch_with_attention_on_suffix(&sequences, options, 1)?,
        budgeted.train_batch_with_mass_attention_on_suffix(
            &sequences,
            options,
            DiscardedMassBudget::new(0.0).unwrap(),
            1
        )?
    );
    assert_eq!(dense.execution().network(), budgeted.execution().network());
    assert_eq!(dense.forward(2)?, budgeted.forward(2)?);
    Ok(())
}
