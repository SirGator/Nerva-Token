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
