use nerva_token::{ModelSize, TokenModel, TokenResult};

#[test]
fn intrinsic_trace_runs_without_role_labels_or_write_controls() -> TokenResult<()> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
    model.forward_with_intrinsic_trace(3, 0.9995)?;
    assert!(model.execution().synaptic_trace().iter().all(|&x| x == 0.0));
    for token in [0, 4, 1, 5, 2, 7] {
        model.forward_with_intrinsic_trace(token, 0.9995)?;
    }
    let trace = model.execution().synaptic_trace().to_vec();
    assert!(trace.iter().any(|&value| value != 0.0));
    assert!(trace.iter().any(|&value| value == 0.0));
    model.reset_state()?;
    model.forward_with_intrinsic_trace(3, 1.0)?;
    assert_eq!(trace, model.execution().synaptic_trace());
    Ok(())
}

#[test]
fn trace_survives_reset_and_affects_autoregressive_continuation() -> TokenResult<()> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let generate = |erase| -> TokenResult<(Vec<Vec<f32>>, Vec<f32>)> {
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        for token in [3, 0, 4, 1, 5, 2, 7] {
            model.forward_with_synaptic_trace(token, 0.9995, false, 1.0)?;
        }
        let trace = model.execution().synaptic_trace().to_vec();
        assert!(trace.iter().any(|&value| value != 0.0));
        model.reset_state()?;
        assert_eq!(trace, model.execution().synaptic_trace());
        if erase {
            model.clear_synaptic_trace();
        }
        let mut token = 3;
        let mut predictions = Vec::new();
        for _ in 0..8 {
            let step = model.forward_with_synaptic_trace(token, 1.0, true, 0.0)?;
            token = (0..step.logits.len())
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]))
                .unwrap();
            predictions.push(step.logits);
        }
        Ok((predictions, model.execution().synaptic_trace().to_vec()))
    };
    let intact = generate(false)?;
    assert_eq!(intact, generate(false)?);
    let erased = generate(true)?;
    assert_ne!(intact.0[0], erased.0[0]);
    assert!(erased.1.iter().all(|&value| value == 0.0));
    Ok(())
}
