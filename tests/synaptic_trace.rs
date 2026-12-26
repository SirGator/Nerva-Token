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

#[test]
fn gated_trace_is_reproducible_during_free_generation() -> TokenResult<()> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let gate = nerva_token::SynapticWriteGate::new([-5.0, 8.0, -12.0, 0.0])?;
    let generate = |erase| -> TokenResult<Vec<Vec<f32>>> {
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        for token in [3, 0, 4, 1, 5, 2, 7] {
            model.forward_with_gated_trace(token, 0.9995, gate)?;
        }
        let trace = model.execution().synaptic_trace().to_vec();
        assert!(trace.iter().any(|&value| value != 0.0));
        assert!(model.forward_with_gated_trace(3, f32::NAN, gate).is_err());
        assert_eq!(trace, model.execution().synaptic_trace());
        if erase {
            model.clear_synaptic_trace();
        }
        let mut scores = Vec::new();
        let mut token = 3;
        for _ in 0..16 {
            let step = model.forward_with_gated_trace(token, 0.9995, gate)?;
            assert!(step.logits.iter().all(|x| x.is_finite()));
            token = (0..step.logits.len())
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]))
                .unwrap();
            scores.push(step.logits);
        }
        assert_ne!(trace, model.execution().synaptic_trace());
        Ok(scores)
    };
    let intact = generate(false)?;
    assert_eq!(intact, generate(false)?);
    assert_ne!(intact[0], generate(true)?[0]);
    Ok(())
}

#[test]
fn local_damping_survives_free_generation_and_clears_with_the_trace() -> TokenResult<()> {
    use nerva_token::{SynapticWriteGate, WriteDamping};
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let base = SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?;
    let generate = |rule| -> TokenResult<Vec<Vec<f32>>> {
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        let gate = base.with_damping(rule);
        for token in [3, 0, 4, 1, 5, 2, 6, 1, 3, 4, 5, 6, 7] {
            model.forward_with_gated_trace(token, 0.9995, gate)?;
        }
        let mut token = 3;
        let mut scores = Vec::new();
        for _ in 0..16 {
            let step = model.forward_with_gated_trace(token, 0.9995, gate)?;
            assert!(step.logits.iter().all(|v| v.is_finite()));
            token = (0..step.logits.len())
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]))
                .unwrap();
            scores.push(step.logits);
        }
        let history = model.execution().write_depression().to_vec();
        if rule == WriteDamping::Depression {
            assert_eq!(history.len(), model.execution().synaptic_trace().len());
            assert!(history.iter().any(|&v| v > 0.0));
        } else {
            assert!(history.is_empty());
        }
        model.reset_state()?;
        assert_eq!(model.execution().write_depression(), history);
        model.clear_synaptic_trace();
        assert!(model.execution().write_depression().is_empty());
        Ok(scores)
    };
    let ordinary = generate(WriteDamping::Off)?;
    for rule in [WriteDamping::Half, WriteDamping::Agreement, WriteDamping::Depression] {
        let scores = generate(rule)?;
        assert_eq!(scores, generate(rule)?);
        assert_ne!(scores, ordinary);
    }
    Ok(())
}

#[test]
fn local_reads_are_session_scoped_and_reproducible_during_generation() -> TokenResult<()> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let write = nerva_token::SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?;
    let read = nerva_token::SynapticReadGate::new([6.0, -12.0, 16.0, 0.0, 0.0])?;
    let generate = |enabled| -> TokenResult<Vec<Vec<f32>>> {
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        assert_eq!(model.execution().synaptic_read_gate(), None);
        model.set_synaptic_read_gate(Some(read));
        for token in [3, 0, 4, 1, 5, 2, 6, 1, 7] {
            model.forward_with_gated_trace(token, 0.9995, write)?;
        }
        let stored = model.execution().synaptic_trace().to_vec();
        model.reset_state()?;
        assert_eq!(model.execution().synaptic_read_gate(), Some(read));
        if !enabled {
            model.set_synaptic_read_gate(None);
        }
        assert_eq!(model.execution().synaptic_trace(), stored);
        let mut scores = Vec::new();
        let mut token = 3;
        for _ in 0..16 {
            let step = model.forward_with_gated_trace(token, 0.9995, write)?;
            assert!(step.logits.iter().all(|x| x.is_finite()));
            token = (0..step.logits.len())
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]))
                .unwrap();
            scores.push(step.logits);
        }
        Ok(scores)
    };
    let adaptive = generate(true)?;
    assert_eq!(adaptive, generate(true)?);
    assert_ne!(adaptive[0], generate(false)?[0]);
    Ok(())
}

#[test]
fn transmission_dynamics_preserve_the_trace_across_reconfiguration() -> TokenResult<()> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    let write = nerva_token::SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?;
    let dynamics = nerva_token::TransmissionDynamics::new([0.125, 0.875, 0.0, 0.0])?;
    let generate = |configuration| -> TokenResult<Vec<Vec<f32>>> {
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        for token in [3, 0, 4, 1, 5, 2, 6, 1, 7] {
            model.forward_with_gated_trace(token, 0.9995, write)?;
        }
        let trace = model.execution().synaptic_trace().to_vec();
        model.set_transmission_dynamics(configuration)?;
        model.reset_state()?;
        assert_eq!(model.execution().transmission_dynamics(), configuration);
        assert!(model.execution().synaptic_read_gate().is_none());
        assert_eq!(model.execution().synaptic_trace(), trace);
        let mut token = 3;
        let mut scores = Vec::new();
        for _ in 0..16 {
            let step = model.forward_with_gated_trace(token, 0.9995, write)?;
            assert!(step.logits.iter().all(|x| x.is_finite()));
            token = (0..step.logits.len())
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]))
                .unwrap();
            scores.push(step.logits);
        }
        assert_ne!(model.execution().synaptic_trace(), trace);
        Ok(scores)
    };
    let adaptive = generate(Some(dynamics))?;
    assert_eq!(adaptive, generate(Some(dynamics))?);
    assert_ne!(adaptive[0], generate(None)?[0]);
    assert_ne!(adaptive[0], generate(Some(dynamics.instantaneous()))?[0]);
    // At a high threshold the small graph can lose all projected signal.
    // Compare with the very same C/D/E strengths and no competition.
    let strong = nerva_token::TransmissionDynamics::new([0.5; 4])?;
    let unopposed = nerva_token::TransmissionDynamics::new([0.5, 0.5, 0.5, 0.0])?;
    assert!(generate(Some(strong))?[0].iter().all(|&x| x == 0.0));
    assert!(generate(Some(unopposed))?[0].iter().any(|&x| x != 0.0));
    Ok(())
}
