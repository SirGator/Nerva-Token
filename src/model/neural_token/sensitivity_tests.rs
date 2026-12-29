use super::{tests::rule, *};
use nerva::core::{continuous::SlowState, gated::UpdateGate};

fn fixture(period: u32, slow: bool) -> TokenResult<NeuralTokenModel> {
    let (network, inputs, outputs) = NeuralTokenModel::seed_graph(32, 5, 12, 123)?;
    let mut m = NeuralTokenModel::from_network_with_period(
        network,
        inputs,
        outputs,
        NeuralTokenConfig {
            temperature: 0.21,
            input_amplitude: 0.72,
            ..Default::default()
        },
        period,
    )?;
    m.initialize_update_gate(UpdateGate {
        recurrent: -0.8,
        input: 1.2,
        bias: -0.33,
    })?;
    if slow {
        m.initialize_slow_state(SlowState {
            retention: 0.92,
            input_gain: 0.1,
            coupling: -0.65,
        })?;
    }
    m.enable_trainable_cell_biases()?;
    m.set_trainable_cell_memory(|id| 0.58 + 0.03 * (id.get() % 5) as f32)?;
    Ok(m)
}

#[test]
fn separate_occurrences_match_perturbations_of_individual_port_currents() -> TokenResult<()> {
    let inputs = [2, 1, 2, 4, 0];
    let other = [0, 3, 1, 4, 3];
    let target = 3;
    let mut checked = 0;
    for period in [1, 3, 6] {
        for slow in [false, true] {
            let mut m = fixture(period, slow)?;
            let mut frozen = NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?;
            let off = ActivityTrace {
                scale: 0.,
                ..rule()?
            };
            let (report, rows) = frozen.final_sensitivities(off, &inputs, target, &other)?;
            assert_eq!(report.tokens, 1);
            assert_eq!(rows.len(), inputs.len());
            assert_eq!(rows[3].toward_contrast, 0.);
            assert_ne!(rows[0].amplitude, rows[2].amplitude);
            assert_eq!(rows[4].trace, 0.);
            assert_eq!(rows[4].carried_slow, 0.);
            assert_eq!(rows[2].carried_slow > 0., slow);
            assert!(rows[1].trace > 0.);
            assert!(rows[4].activity > 0.);
            let mut varied = |index: usize, eps: f32, toward: bool| -> TokenResult<f32> {
                m.reset_state()?;
                m.clear_synaptic_trace();
                for (i, &id) in inputs.iter().enumerate() {
                    let x = m.input_amplitude();
                    let a = m.input_ids()[id];
                    let b = m.input_ids()[other[i]];
                    let drive = if i != index {
                        vec![(a, x)]
                    } else if !toward {
                        vec![(a, x + eps)]
                    } else if a == b {
                        vec![(a, x)]
                    } else {
                        vec![(a, x * (1. - eps)), (b, x * eps)]
                    };
                    for _ in 0..period {
                        m.inner.execution.tick_inference(&drive)?;
                    }
                }
                let logits = m
                    .inner
                    .readout_rows
                    .iter()
                    .map(|&i| m.execution().outputs()[i] / m.temperature())
                    .collect::<Vec<_>>();
                Ok(cross_entropy(&logits, target))
            };
            assert!((varied(9, 0., false)? - report.loss).abs() < 2e-6);
            for (i, row) in rows.iter().enumerate() {
                for (toward, value) in [(false, row.amplitude), (true, row.toward_contrast)] {
                    let eps = 0.003;
                    let fd = (varied(i, eps, toward)? - varied(i, -eps, toward)?) / (2. * eps);
                    assert!(
                        (f64::from(fd) - value).abs() < 0.00015 + 0.003 * value.abs(),
                        "period={period} slow={slow} index={i} toward={toward} {fd} vs {value}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 60);
    Ok(())
}

#[test]
fn active_trace_diagnostic_is_reproducible_and_the_contrast_is_never_delivered() -> TokenResult<()>
{
    let mut m = fixture(3, true)?;
    let mut frozen = NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?;
    let inputs = [0, 1, 4, 1, 3, 0, 4];
    let other = [1, 4, 1, 3, 0, 4, 0];
    let target = 1;
    let r = rule()?;
    let original = frozen.execution().edges().amplitudes().to_vec();
    let (report, rows) = frozen.final_sensitivities(r, &inputs, target, &other)?;
    let (second, mut plain) = frozen.final_sensitivities(r, &inputs, target, &inputs)?;
    assert_eq!(second, report);
    for (a, b) in rows.iter().zip(&mut plain) {
        assert_eq!(b.toward_contrast, 0.);
        b.toward_contrast = a.toward_contrast;
        assert_eq!(a, b);
    }
    assert_eq!(frozen.execution().edges().amplitudes(), original);
    let mut stream = m.session(r)?;
    for &token in &inputs {
        stream.advance_token(token)?;
    }
    assert!((cross_entropy(&stream.observe()?.logits, target) - report.loss).abs() < 2e-6);
    drop(stream);
    assert_eq!(m.execution().outputs(), frozen.execution().outputs());
    assert_eq!(
        m.execution().synaptic_trace(),
        frozen.execution().synaptic_trace()
    );
    assert!(m.execution().synaptic_trace().iter().any(|&v| v != 0.));
    let before = frozen.execution().outputs().to_vec();
    for (x, y, z) in [
        (&inputs[..], target, &other[..6]),
        (&inputs, 5, &other),
        (&inputs, target, &[1, 2, 3, 4, 0, 1, 5]),
        (&[], 1, &[]),
    ] {
        assert!(frozen.final_sensitivities(r, x, y, z).is_err());
    }
    assert_eq!(frozen.execution().outputs(), before);
    Ok(())
}
