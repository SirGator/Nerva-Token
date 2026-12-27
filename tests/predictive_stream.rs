//! H83. Reconstruct the prediction and write from raw activity, independently
//! of the stream's estimator, source detector and modulated edge updater.
use nerva::runtime::iterative::{SignalChannel, logistic};
use nerva_token::{
    ActivityTrace, EventStream, ForecastMode, ModelSize, SynapticWriteGate, TokenModel,
    TokenResult, WriteDamping,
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
    Ok(TokenModel::from_size_with_seed(size, 11401)?.into_model())
}

fn fast() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.673,
        peak_retention: 0.5,
        threshold: 1e-5,
        release_fraction: 0.5,
        delayed: false,
    })
}

fn irregular(t: usize) -> Option<usize> {
    match t % 80 {
        0 | 11 | 36 => Some(3),
        3 | 16 => Some(0),
        8 | 24 | 45 => Some(5),
        21 | 32 => Some(2),
        41 | 49 => Some(6),
        _ => None,
    }
}

fn same_bits(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (x, y) in left.iter().zip(right) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

type Write = (usize, u32, u32, u32);

fn tick(stream: &mut EventStream<'_>, t: usize) -> TokenResult<Vec<Write>> {
    let mut writes = Vec::new();
    stream.tick_observed(irregular(t), |i, old, raw, scaled| {
        writes.push((i, old.to_bits(), raw.to_bits(), scaled.to_bits()));
    })?;
    Ok(writes)
}

#[test]
fn each_release_uses_the_last_peak_prediction_on_its_own_trajectory() -> TokenResult<()> {
    let rule = fast()?;
    for (mode, erase) in [
        (ForecastMode::Predict, false),
        (ForecastMode::Mirror, false),
        (ForecastMode::Observe, false),
        (ForecastMode::Predict, true),
    ] {
        let mut m = model()?;
        let pending = m.token_drive(irregular(41).unwrap())?;
        // Include a saturated prefix so reporting the post-clip difference
        // in place of the proposed scaled write would fail this comparison.
        let warm = matches!(mode, ForecastMode::Mirror);
        if warm {
            let open = SynapticWriteGate::new([64., 0., 0., 0.])?;
            for _ in 0..64 {
                m.forward_with_gated_trace(3, 1., open)?;
            }
        }
        let mut origin = m.execution().outputs().to_vec();
        let n = origin.len();
        let mut stats = vec![(0_f64, 0_f64, 0_f64); n];
        let mut peaks = vec![0.0; n];
        let mut armed = vec![false; n];
        let mut gains = vec![0.75; n];
        let mut trace = m.execution().synaptic_trace().to_vec();
        let mut clipped = false;
        let mut stream = m.predictive_activity_stream(&[1.; 4], rule, mode)?;
        let bytes = stream.buffer_bytes();
        same_bits(stream.peak_write_gains().unwrap(), &gains);
        let (mut above, mut below, mut retained) = (false, false, false);
        for t in 0..160 {
            let before = stream.execution().outputs().to_vec();
            let mut reference = None;
            if erase && t == 42 {
                // The pulse started at tick 41 and is still the only active input.
                let lane = stream.execution();
                let state = lane.state().clone();
                let mut direct = lane
                    .continuous_template()?
                    .spawn_from_replay(&lane.continuous_replay_point()?)?;
                direct.clear_synaptic_trace();
                direct.tick_inference(&pending)?;
                reference = Some(direct);
                assert!(trace.iter().any(|&v| v != 0.0));
                trace.clear();
                stream.clear_synaptic_trace();
                assert!(stream.execution().synaptic_trace().is_empty());
                assert_eq!(*stream.execution().state(), state);
                assert_eq!(stream.ticks(), t as u64);
                assert!(stream.execution().synaptic_trace_read());
                same_bits(stream.peak_write_gains().unwrap(), &gains);
                // Continue the independent detector simulation without resetting
                // peaks, armed sources, write origins or prediction statistics.
            }
            let observed = tick(&mut stream, t)?;
            let lane = stream.execution();
            if let Some(direct) = reference {
                same_bits(lane.outputs(), direct.outputs());
            }
            let mut selected = vec![false; n];
            for (i, &now) in lane.outputs().iter().enumerate() {
                let delta = now - before[i];
                let d = f64::from(delta);
                let (x, cross, energy) = stats[i];
                let p = x * (cross / (energy + 1e-10)).clamp(-1., 1.);
                let c = ((d - p).abs() - (d + p).abs()) / (d.abs() + p.abs() + 1e-5);
                let q = (0.75 + 0.25 * c) as f32;
                stats[i] = (d, 0.9375 * cross + x * d, 0.9375 * energy + x * x);
                peaks[i] = delta.abs().max(rule.peak_retention * peaks[i]);
                if delta.abs() == peaks[i] && delta.abs() > rule.threshold {
                    armed[i] = true;
                    gains[i] = q;
                }
                if armed[i] && delta.abs() <= rule.release_fraction * peaks[i] {
                    selected[i] = true;
                    armed[i] = false;
                    retained |= gains[i] != q && origin[i] != 0.0;
                }
            }
            same_bits(stream.peak_write_gains().unwrap(), &gains);
            assert_eq!(stream.buffer_bytes(), bytes);
            let edges = lane.edges();
            if selected.contains(&true) {
                trace.resize(edges.len(), 0.0_f32);
            }
            let mut expected = Vec::new();
            for (edge, &row) in edges.sources().iter().enumerate() {
                let i = row as usize;
                if !selected[i] {
                    continue;
                }
                let q = gains[i];
                assert!((0.5..=1.0).contains(&q));
                let factor = match mode {
                    ForecastMode::Predict => q,
                    ForecastMode::Mirror => 1.5 - q,
                    ForecastMode::Observe => 1.0,
                };
                let pre = origin[i].clamp(-1., 1.);
                let post = lane.outputs()[edges.targets()[edge] as usize].clamp(-1., 1.);
                let sign = match edges.channels()[edge] {
                    SignalChannel::Excitatory => 1.0,
                    SignalChannel::Inhibitory => -1.0,
                    SignalChannel::Gate => 0.0,
                };
                let s = trace[edge];
                let z = s / (0.001 + s.abs());
                let e = sign * pre * post;
                let raw = logistic(-0.5 + 12. * e.abs() + 9. * z.abs() + 8. * e * z)
                    * (0.225 * sign * pre * post);
                let change = raw * (rule.scale * factor);
                expected.push((edge, s.to_bits(), raw.to_bits(), change.to_bits()));
                clipped |= (s + change).abs() > 0.9;
                trace[edge] = (s + change).clamp(-0.9, 0.9);
                above |= q > 0.75 && raw != 0.0;
                below |= q < 0.75 && raw != 0.0;
            }
            assert_eq!(observed, expected, "tick {t}");
            same_bits(lane.synaptic_trace(), &trace);
            for (i, released) in selected.into_iter().enumerate() {
                if released {
                    origin[i] = lane.outputs()[i];
                }
            }
        }
        assert!(above && below && retained);
        assert!(!warm || clipped);
    }
    Ok(())
}

#[test]
fn observe_preserves_fast_including_after_rejected_tokens() -> TokenResult<()> {
    let mut a = model()?;
    let mut b = model()?;
    let kernel = [0.5, 0.5, 1., 1., 0.5, 0.5];
    let mut plain = a.activity_stream(&kernel, fast()?)?;
    let mut shadow = b.predictive_activity_stream(&kernel, fast()?, ForecastMode::Observe)?;
    assert!(plain.peak_write_gains().is_none());
    let bytes = shadow.buffer_bytes();
    assert!(bytes > plain.buffer_bytes());
    for t in 0..320 {
        if t % 9 == 0 {
            let old = shadow.peak_write_gains().unwrap().to_vec();
            assert!(shadow.tick(Some(8)).is_err());
            same_bits(shadow.peak_write_gains().unwrap(), &old);
        }
        assert_eq!(tick(&mut plain, t)?, tick(&mut shadow, t)?);
        assert_eq!(plain.ticks(), shadow.ticks());
        assert_eq!(shadow.buffer_bytes(), bytes);
        same_bits(plain.execution().outputs(), shadow.execution().outputs());
        same_bits(
            plain.execution().synaptic_trace(),
            shadow.execution().synaptic_trace(),
        );
        same_bits(&plain.observe()?.logits, &shadow.observe()?.logits);
        assert_eq!(shadow.observe()?, shadow.observe()?);
    }
    Ok(())
}

#[test]
fn forecasts_require_immediate_release_and_an_undamped_gate() -> TokenResult<()> {
    let mut m = model()?;
    let cfg = fast()?;
    let state = m.execution().state().clone();
    for mode in [
        ForecastMode::Predict,
        ForecastMode::Mirror,
        ForecastMode::Observe,
    ] {
        for invalid in [
            ActivityTrace {
                delayed: true,
                ..cfg
            },
            ActivityTrace {
                scale: f32::NAN,
                ..cfg
            },
            ActivityTrace {
                threshold: 0.0,
                ..cfg
            },
            ActivityTrace {
                gate: cfg.gate.with_damping(WriteDamping::Half),
                ..cfg
            },
        ] {
            assert!(m.predictive_activity_stream(&[1.], invalid, mode).is_err());
        }
        assert!(m.predictive_activity_stream(&[], cfg, mode).is_err());
        assert_eq!(*m.execution().state(), state);
        assert!(!m.execution().synaptic_trace_read());
    }
    let gate = cfg.gate.with_damping(WriteDamping::Depression);
    m.forward_with_gated_trace(3, 1., gate)?;
    let d = m.execution().write_depression().to_vec();
    assert!(
        m.predictive_activity_stream(&[1.], cfg, ForecastMode::Predict)
            .is_err()
    );
    same_bits(m.execution().write_depression(), &d);
    assert!(!m.execution().synaptic_trace_read());
    Ok(())
}

#[test]
fn reset_clears_forecast_and_pending_dense_inputs_at_a_sequence_boundary() -> TokenResult<()> {
    let (mut a, mut b) = (model()?, model()?);
    let kernel = [0.7, 0.3, 0.4, 0.6];
    let mut used = a.predictive_activity_stream(&kernel, fast()?, ForecastMode::Predict)?;
    let mut fresh = b.predictive_activity_stream(&kernel, fast()?, ForecastMode::Predict)?;
    for t in 0..50 {
        tick(&mut used, t)?;
    }
    let time = used.execution().state().time();
    let bytes = used.buffer_bytes();
    used.reset_sequence()?;
    assert_eq!(used.ticks(), 0);
    assert_eq!(used.buffer_bytes(), bytes);
    assert_eq!(used.execution().state().time(), time);
    for t in 0..80 {
        assert_eq!(used.peak_write_gains(), fresh.peak_write_gains());
        assert_eq!(tick(&mut used, t)?, tick(&mut fresh, t)?);
        assert_eq!(used.observe()?, fresh.observe()?);
        same_bits(used.execution().synaptic_trace(), fresh.execution().synaptic_trace());
    }
    Ok(())
}
