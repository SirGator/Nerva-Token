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
