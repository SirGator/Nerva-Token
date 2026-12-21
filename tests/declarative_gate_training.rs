use nerva::{core::continuous::ContinuousParams, framework::mechanism::RmsGate, training::Sgd};
use nerva_token::{
    DeclarativeReadout, MultiScaleReadout, RmsGateTraining, TokenConfig, TokenModel, TokenResult,
};
use std::num::NonZeroUsize;

#[test]
fn gate_training_matches_declarative_inference_and_keeps_model_frozen() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.forward(2)?;
    let tokens = [0, 3, 5, 2, 1, 0, 4, 3];
    let sequences = [tokens.to_vec(), vec![5, 0, 1, 4, 2, 3]];
    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.8,
    };
    let rate = 0.3;
    let training = RmsGateTraining {
        center_bounds: 0.0..=4.0,
        width_bounds: 0.05..=3.0,
        optimizer: Sgd::new(rate)?,
        segment_size: NonZeroUsize::new(2).unwrap(),
    };
    let score = |model: &mut TokenModel, center, width| -> TokenResult<f32> {
        let readout = DeclarativeReadout::SoftGate {
            rms_center: center,
            rms_width: width,
            when_high: Box::new(DeclarativeReadout::MultiScale(memory.clone())),
            when_low: Box::new(DeclarativeReadout::Backbone),
        };
        let measures = model.evaluate_declarative_batch(&sequences, 1, readout)?;
        let count: usize = measures.iter().map(|(report, _)| report.tokens).sum();
        Ok(measures
            .iter()
            .map(|(report, _)| report.loss * report.tokens as f32)
            .sum::<f32>()
            / count as f32)
    };

    let baseline = model.evaluate_declarative_suffix(&tokens, 1, None)?;
    let time = model.execution().state().time();
    let activity = model.execution().outputs().to_vec();
    let noise = model.execution().noise_stream_state();
    let gate = RmsGate::new(0.9, 0.5)?;
    let (report, updated) =
        model.train_declarative_memory_gate(&sequences, 1, &memory, gate, &training)?;
    let before = score(&mut model, gate.center(), gate.width())?;
    assert!((report.loss - before).abs() < 1e-6);
    assert_eq!(report.tokens, 10);
    assert!(score(&mut model, updated.center(), updated.width())? < before);
    let delta = 0.005;
    for (plus, minus, analytic) in [
        (
            (gate.center() + delta, gate.width()),
            (gate.center() - delta, gate.width()),
            (gate.center() - updated.center()) / rate,
        ),
        (
            (gate.center(), gate.width() + delta),
            (gate.center(), gate.width() - delta),
            (gate.width() - updated.width()) / rate,
        ),
    ] {
        let numeric = (score(&mut model, plus.0, plus.1)? - score(&mut model, minus.0, minus.1)?)
            / (2.0 * delta);
        assert!((numeric - analytic).abs() < 0.0001);
    }
    assert_eq!(
        baseline,
        model.evaluate_declarative_suffix(&tokens, 1, None)?
    );
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().outputs(), activity);
    assert_eq!(model.execution().noise_stream_state(), noise);
    model.enter_inference();
    assert!(
        model
            .train_declarative_memory_gate(&sequences, 1, &memory, gate, &training)
            .is_err()
    );
    Ok(())
}
