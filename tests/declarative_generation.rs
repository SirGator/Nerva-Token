use nerva::core::continuous::ContinuousParams;
use nerva_token::{
    MultiScaleReadout, TokenConfig, TokenModel, TokenResult, greedy, greedy_with_memory,
};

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
