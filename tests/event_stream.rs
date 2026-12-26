use nerva::core::{
    NeuronId,
    continuous::SlowState,
    stochastic::{AdditiveNoise, NoiseDistribution},
};
use nerva::runtime::iterative::IterativeExecution;
use nerva_token::{
    EventTrace, ModelSize, SynapticReadGate, SynapticWriteGate, TokenConfig, TokenModel,
    TokenResult, TransmissionDynamics, WriteDamping,
};

fn model() -> TokenResult<TokenModel> {
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 4,
        context_length: 32,
        vocabulary_size: 8,
    };
    Ok(TokenModel::from_size_with_seed(size, 37)?.into_model())
}

fn trace(period: u32) -> TokenResult<EventTrace> {
    Ok(EventTrace {
        gate: SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?
            .with_damping(WriteDamping::Depression),
        period,
        retention: 0.9995,
        scale: 1.0,
    })
}

fn same_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!(x.is_finite());
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

fn same_state(a: &IterativeExecution, b: &IterativeExecution) {
    assert_eq!(a.state().time(), b.state().time());
    assert_eq!(a.noise_stream_state(), b.noise_stream_state());
    same_bits(a.outputs(), b.outputs());
    same_bits(a.state().previous_outputs(), b.state().previous_outputs());
    same_bits(a.gates(), b.gates());
    same_bits(a.slow_states(), b.slow_states());
    same_bits(a.synaptic_trace(), b.synaptic_trace());
    same_bits(a.write_depression(), b.write_depression());
}

#[test]
fn rectangular_pulses_match_token_runs_at_every_boundary() -> TokenResult<()> {
    let mut a = model()?;
    let mut b = model()?;
    let t = trace(4)?;
    for m in [&mut a, &mut b] {
        let mut params = m.execution().continuous_params().unwrap();
        params.slow = Some(SlowState {
            retention: 0.98,
            input_gain: 0.05,
            coupling: 0.1,
        });
        params.noise = Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.001,
        });
        m.use_continuous_backbone(params)?;
        m.set_synaptic_read_gate(Some(SynapticReadGate::new([0.3, -1.0, 2.0, 0.5, 0.2])?));
        m.set_transmission_dynamics(Some(TransmissionDynamics::new([0.125, 0.875, 0.0, 0.0])?))?;
        // Attach after a real prefix, including a nonempty trace and depression.
        for token in [3, 0, 4] {
            m.forward_with_gated_trace(token, t.retention, t.gate)?;
        }
    }
    let start = a.execution().state().time().as_micros();
    let step_us = a.config().step_us;
    let mut stream = b.event_stream(&[1.0; 4], Some(t))?;
    for i in 0..256 {
        let token = (5 * i + i / 7) % 8;
        let expected = a.forward_with_gated_trace(token, t.retention, t.gate)?;
        assert_eq!(expected.steps, 4);
        for tick in 0..4 {
            stream.tick((tick == 0).then_some(token))?;
            let obs = stream.observe()?;
            assert_eq!((obs.steps, obs.spikes), (0, 0));
            assert_eq!(obs, stream.observe()?);
        }
        let observed = stream.observe()?;
        same_bits(&expected.logits, &observed.logits);
        same_bits(&expected.features, &observed.features);
        assert_eq!(stream.ticks(), 4 * (i as u64 + 1));
        assert_eq!(
            stream.execution().state().time().as_micros(),
            start + stream.ticks() * step_us
        );
        same_state(a.execution(), stream.execution());
    }
    assert!(stream.execution().slow_states().iter().any(|&v| v != 0.0));
    assert!(
        stream
            .execution()
            .write_depression()
            .iter()
            .any(|&d| d > 0.0)
    );
    assert!(
        stream
            .execution()
            .synaptic_trace()
            .iter()
            .any(|&s| s != 0.0)
    );
    assert!(stream.execution().gates().iter().any(|&g| g != 0.5));
    assert!(stream.execution().synaptic_trace_read());
    drop(stream);
    assert!(!b.execution().synaptic_trace_read());
    same_state(a.execution(), b.execution());
    Ok(())
}

#[test]
fn packet_boundaries_preserve_pending_drive_and_write_clock() -> TokenResult<()> {
    let mut a = model()?;
    let mut b = model()?;
    let kernel = [0.7, 0.3, 0.1, 0.05];
    let bytes =
        kernel.len() * (size_of::<f32>() + a.input_ids().len() * size_of::<(NeuronId, f32)>());
    let total = bytes + size_of_val(a.execution().outputs());
    let mut whole = a.event_stream(&kernel, Some(trace(5)?))?;
    let mut split = b.event_stream(&kernel, Some(trace(5)?))?;
    let events: Vec<_> = (0..100).map(|i| (i % 3 != 1).then_some(i % 8)).collect();
    for &event in &events {
        whole.tick(event)?;
    }
    let mut offset = 0;
    for len in [2, 1, 16, 8, 24, 49] {
        for &event in &events[offset..offset + len] {
            split.tick(event)?;
        }
        offset += len;
        assert_eq!(split.ticks(), offset as u64);
        assert_eq!(split.buffer_bytes(), total);
        assert_eq!(split.observe()?, split.observe()?);
    }
    same_state(whole.execution(), split.execution());
    assert_eq!(whole.observe()?, split.observe()?);
    Ok(())
}

#[test]
fn irregular_overlapping_pulses_match_direct_graph_ticks() -> TokenResult<()> {
    let mut m = model()?;
    let kernel = [0.7, 0.0, 0.25, 0.05];
    let events = [(0, 2), (1, 7), (2, 0), (5, 3), (12, 4), (14, 6)];
    let mut drives = Vec::new();
    for (time, token) in events {
        drives.push((time, m.token_drive(token)?));
    }
    let mut lane = m
        .execution()
        .continuous_template()?
        .spawn_from_replay(&m.execution().continuous_replay_point()?)?;
    let mut row = drives[0].1.clone();
    let mut stream = m.event_stream(&kernel, None)?;
    for tick in 0..20 {
        // Explicit causal convolution, independent of the stream's ring buffer.
        for (i, (_, value)) in row.iter_mut().enumerate() {
            *value = 0.0;
            for (time, drive) in &drives {
                if *time <= tick && tick - time < kernel.len() {
                    *value += kernel[tick - time] * drive[i].1;
                }
            }
        }
        lane.tick_inference(&row)?;
        stream.tick(
            events
                .iter()
                .find(|(t, _)| *t == tick)
                .map(|&(_, token)| token),
        )?;
        same_state(&lane, stream.execution());
        assert_eq!(
            stream.buffer_bytes(),
            size_of_val(&kernel) + kernel.len() * size_of_val(row.as_slice())
        );
    }
    Ok(())
}

#[test]
fn writes_continue_on_ticks_without_any_external_drive() -> TokenResult<()> {
    let mut m = model()?;
    let mut t = trace(2)?;
    t.scale = 0.25;
    let mut stream = m.event_stream(&[1.0], Some(t))?;
    stream.tick(Some(3))?;
    stream.tick(Some(0))?;
    let mut changed = false;
    for i in 1..=4 {
        let prior = stream.execution().synaptic_trace().to_vec();
        let mut expected = Vec::new();
        stream.tick_observed(None, |edge, old, _, update| {
            assert_eq!(edge, expected.len());
            assert_eq!(old, prior[edge]);
            changed |= update != 0.0;
            expected.push((old * t.retention + update).clamp(-0.9, 0.9));
        })?;
        if i % 2 == 0 {
            same_bits(&expected, stream.execution().synaptic_trace());
        } else {
            assert!(expected.is_empty());
            same_bits(&prior, stream.execution().synaptic_trace());
        }
    }
    assert!(changed);
    Ok(())
}

#[test]
fn invalid_configuration_or_token_leaves_trajectory_unchanged() -> TokenResult<()> {
    let mut legacy = TokenModel::new(8, TokenConfig::default())?;
    assert!(legacy.event_stream(&[1.0], None).is_err());
    let mut a = model()?;
    let mut b = model()?;
    let t = trace(3)?;
    for kernel in [&[][..], &[-1.0], &[1.0, f32::NAN], &[f32::INFINITY]] {
        assert!(a.event_stream(kernel, Some(t)).is_err());
    }
    for bad in [
        EventTrace { period: 0, ..t },
        EventTrace {
            retention: -0.1,
            ..t
        },
        EventTrace {
            retention: f32::NAN,
            ..t
        },
        EventTrace { scale: 1.01, ..t },
        EventTrace {
            scale: f32::INFINITY,
            ..t
        },
    ] {
        assert!(a.event_stream(&[1.0], Some(bad)).is_err());
    }
    assert!(!a.execution().synaptic_trace_read());
    same_state(a.execution(), b.execution());
    let mut attempted = a.event_stream(&[1.0, 0.5, 0.3], Some(t))?;
    let mut clean = b.event_stream(&[1.0, 0.5, 0.3], Some(t))?;
    for token in [Some(1), Some(3), None, Some(0), None, None] {
        assert!(attempted.tick(Some(8)).is_err());
        assert_eq!(attempted.ticks(), clean.ticks());
        same_state(attempted.execution(), clean.execution());
        attempted.tick(token)?;
        clean.tick(token)?;
    }
    same_state(attempted.execution(), clean.execution());
    Ok(())
}
