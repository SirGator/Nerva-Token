//! H82 comparisons against an independent clock and source histories.
use nerva::runtime::iterative::{IterativeExecution, SignalChannel, logistic};
use nerva_token::{
    ActivityTrace, EventTrace, ModelSize, SynapticWriteGate, TokenModel, TokenResult, WriteDamping,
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

fn rule() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.5,
        peak_retention: 0.875,
        threshold: 1e-5,
        release_fraction: 0.5,
        delayed: false,
    })
}

fn fork(model: &TokenModel) -> TokenResult<IterativeExecution> {
    let lane = model.execution();
    let mut copy = lane
        .continuous_template()?
        .spawn_from_replay(&lane.continuous_replay_point()?)?;
    copy.set_synaptic_trace_read(true);
    Ok(copy)
}

fn same_trace(a: &IterativeExecution, b: &IterativeExecution) {
    assert_eq!(a.synaptic_trace().len(), b.synaptic_trace().len());
    for (x, y) in a.synaptic_trace().iter().zip(b.synaptic_trace()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

#[test]
fn irregular_drives_match_independent_per_source_releases() -> TokenResult<()> {
    let kernel = [0.5, 0.5, 1., 1., 0.5, 0.5];
    let inputs = [
        (0, 3),
        (1, 0),
        (3, 5),
        (9, 6),
        (11, 4),
        (23, 2),
        (25, 1),
        (40, 7),
        (53, 3),
    ];
    for (rho, delayed) in [(0.875, false), (0.875, true), (0.5, false)] {
        let cfg = ActivityTrace {
            peak_retention: rho,
            delayed,
            ..rule()?
        };
        let mut m = model()?;
        if delayed {
            // The first local reference can be a nonzero activity row.
            m.forward_with_gated_trace(4, 1., cfg.gate)?;
        }
        let drives = (0..8)
            .map(|token| m.token_drive(token))
            .collect::<TokenResult<Vec<_>>>()?;
        // A replay starts a fresh step counter at the same physical time.
        let start = m.execution().state().step();
        let mut lane = fork(&m)?;
        let mut origin = lane.outputs().to_vec();
        let mut peaks = vec![0.0; origin.len()];
        let mut armed = vec![false; origin.len()];
        let mut pending = vec![false; origin.len()];
        let mut stream = m.activity_stream(&kernel, cfg)?;
        let bytes = stream.buffer_bytes();
        let (mut quiet, mut protected, mut changed_in_gap) = (false, false, false);
        for t in 0..96 {
            // Convolve events by their original timestamps, independently of
            // the stream's pending-drive slots.
            let token = inputs.iter().find(|e| e.0 == t).map(|e| e.1);
            let mut row = drives[0].clone();
            for (i, (_, amplitude)) in row.iter_mut().enumerate() {
                *amplitude = 0.0;
                for &(at, id) in &inputs {
                    if at <= t && t - at < kernel.len() {
                        *amplitude += kernel[t - at] * drives[id][i].1;
                    }
                }
            }
            let before = lane.outputs().to_vec();
            lane.tick_inference(&row)?;
            let mut release = vec![false; origin.len()];
            for (i, &now) in lane.outputs().iter().enumerate() {
                let d = (now - before[i]).abs();
                peaks[i] = d.max(rho * peaks[i]);
                armed[i] |= d > cfg.threshold && d == peaks[i];
                release[i] = armed[i] && d <= cfg.release_fraction * peaks[i];
                armed[i] &= !release[i];
            }
            if delayed {
                std::mem::swap(&mut release, &mut pending);
            }
            if t == 2 {
                // Rejected events cannot consume scheduled pulses or releases.
                assert!(stream.tick(Some(8)).is_err());
                assert_eq!(stream.ticks(), t as u64);
            }
            let mut writes = Vec::new();
            stream.tick_observed(token, |i, old, raw, v| {
                writes.push((i, old.to_bits(), raw.to_bits(), v.to_bits()));
            })?;
            assert_eq!(stream.ticks(), t as u64 + 1);
            assert_eq!(stream.buffer_bytes(), bytes);
            let observation = stream.observe()?;
            assert_eq!((observation.steps, observation.spikes), (0, 0));
            assert_eq!(observation, stream.observe()?);
            assert_eq!(
                lane.state().step() + start,
                stream.execution().state().step()
            );
            assert_eq!(lane.state().time(), stream.execution().state().time());
            assert_eq!(lane.outputs(), stream.execution().outputs());
            assert_eq!(lane.gates(), stream.execution().gates());
            quiet |= writes.is_empty() && before != lane.outputs();

            let mut trace = lane.synaptic_trace().to_vec();
            let mut expected = Vec::new();
            let edges = lane.edges();
            if release.contains(&true) {
                trace.resize(edges.len(), 0.0);
            }
            let silent = row.iter().all(|&(_, x)| x == 0.0);
            for (edge, &source) in edges.sources().iter().enumerate() {
                let source = source as usize;
                if !release[source] {
                    protected |= !writes.is_empty() && trace.get(edge).is_some_and(|s| *s != 0.0);
                    continue;
                }
                let sign = match edges.channels()[edge] {
                    SignalChannel::Excitatory => 1.0,
                    SignalChannel::Inhibitory => -1.0,
                    SignalChannel::Gate => 0.0,
                };
                let pre = origin[source].clamp(-1., 1.);
                let post = lane.outputs()[edges.targets()[edge] as usize].clamp(-1., 1.);
                let s = trace[edge];
                let e = sign * pre * post;
                let z = s / (0.001 + s.abs());
                let g = logistic(-0.5 + 12. * e.abs() + 9. * z.abs() + 8. * e * z);
                let u = g * (0.225 * sign * pre * post);
                let change = u * cfg.scale;
                expected.push((edge, s.to_bits(), u.to_bits(), change.to_bits()));
                trace[edge] = (s + change).clamp(-0.9, 0.9);
                changed_in_gap |= silent && trace[edge] != s;
            }
            assert_eq!(writes, expected, "tick {t}, delay {delayed}, rho {rho}");
            if !writes.is_empty() {
                lane.set_synaptic_trace(trace)?;
            }
            same_trace(stream.execution(), &lane);
            for (i, fired) in release.into_iter().enumerate() {
                if fired {
                    origin[i] = lane.outputs()[i];
                }
            }
            if delayed && t >= 40 && pending.contains(&true) {
                break;
            }
        }
        assert!(quiet, "no moving tick without release");
        assert!(protected, "no previously written edge left unselected");
        assert!(changed_in_gap, "no changed trace during silent intervals");
        assert!(!delayed || pending.contains(&true));
        drop(stream);
        // A pending late release must not be flushed on drop.
        same_trace(m.execution(), &lane);
        assert!(!m.execution().synaptic_trace_read());
    }
    Ok(())
}

#[test]
fn half_and_end_shift_writes_without_adding_steps() -> TokenResult<()> {
    let cfg = EventTrace {
        gate: rule()?.gate,
        period: 4,
        retention: 1.,
        scale: 0.5,
    };
    for (phase, first) in [(0, 4), (2, 2)] {
        let mut m = model()?;
        m.forward_with_gated_trace(5, 1., cfg.gate)?;
        let tokens = [3, 0, 4, 2];
        let drives = tokens.map(|token| m.token_drive(token).unwrap());
        let mut lane = fork(&m)?;
        let mut reference = lane.outputs().to_vec();
        let mut stream = m.event_stream_with_phase(&[1.; 4], cfg, phase)?;
        assert_eq!(stream.ticks(), 0);
        assert_eq!(stream.execution().state().time(), lane.state().time());
        let mut times = Vec::new();
        for tick in 1..=16 {
            let event = (tick - 1) / 4;
            lane.tick_inference(&drives[event])?;
            let mut writes = 0;
            stream.tick_observed((tick % 4 == 1).then_some(tokens[event]), |_, _, _, _| {
                writes += 1
            })?;
            if writes > 0 {
                times.push(tick);
                assert_eq!(writes, lane.edges().len());
            }
            if tick % 4 == first % 4 {
                lane.advance_gated_trace_observed(
                    &reference,
                    1.,
                    cfg.gate,
                    cfg.scale,
                    |_, _, _, _| {},
                )?;
                reference.copy_from_slice(lane.outputs());
            }
            same_trace(stream.execution(), &lane);
            assert_eq!(stream.execution().state().time(), lane.state().time());
            assert_eq!(stream.execution().outputs(), lane.outputs());
        }
        assert_eq!(times, [first, first + 4, first + 8, first + 12]);
    }
    Ok(())
}

#[test]
fn invalid_rules_and_phases_leave_the_lane_untouched() -> TokenResult<()> {
    let mut m = model()?;
    let cfg = rule()?;
    let periodic = EventTrace {
        gate: cfg.gate,
        period: 4,
        retention: 1.,
        scale: 0.5,
    };
    assert!(m.event_stream_with_phase(&[1.], periodic, 4).is_err());
    assert!(
        m.event_stream_with_phase(&[1.], periodic, u32::MAX)
            .is_err()
    );
    assert!(m.activity_stream(&[], cfg).is_err());
    for x in [0., -0.5, f32::NAN, f32::INFINITY] {
        for bad in [
            ActivityTrace {
                peak_retention: x,
                ..cfg
            },
            ActivityTrace {
                release_fraction: x,
                ..cfg
            },
            ActivityTrace {
                threshold: x,
                ..cfg
            },
        ] {
            assert!(m.activity_stream(&[1.], bad).is_err());
        }
    }
    for bad in [
        ActivityTrace {
            scale: -0.01,
            ..cfg
        },
        ActivityTrace { scale: 1.01, ..cfg },
        ActivityTrace {
            scale: f32::NAN,
            ..cfg
        },
        ActivityTrace {
            peak_retention: 1.01,
            ..cfg
        },
        ActivityTrace {
            release_fraction: 1.,
            ..cfg
        },
        ActivityTrace {
            gate: cfg.gate.with_damping(WriteDamping::Half),
            ..cfg
        },
    ] {
        assert!(m.activity_stream(&[1.], bad).is_err());
    }
    assert_eq!(m.execution().state().step(), 0);
    assert!(!m.execution().synaptic_trace_read());
    let depressed = cfg.gate.with_damping(WriteDamping::Depression);
    m.forward_with_gated_trace(3, 1., depressed)?;
    let prior = m.execution().write_depression().to_vec();
    assert!(m.activity_stream(&[1.], cfg).is_err());
    assert_eq!(m.execution().write_depression(), prior);
    assert!(!m.execution().synaptic_trace_read());
    Ok(())
}
