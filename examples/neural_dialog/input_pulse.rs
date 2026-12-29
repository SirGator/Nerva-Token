//! Local timing response of each receptor without synaptic input.
//! Only applies exactly to a live port if it receives no other signals.

use super::*;
use nerva::core::continuous::ContinuousParams;
use std::collections::HashMap;

fn response<const N: usize>(
    p: ContinuousParams,
    amplitude: f32,
    period: u32,
    quiet: u32,
) -> TokenResult<[f32; N]> {
    if p.noise.is_some() {
        return Err("isolated pulse probe requires deterministic cells".into());
    }
    let mut baseline = (0., 0.);
    let advance = |(h, s): (f32, f32), stimulus: f32| {
        let step = p.forward_state(h, s, stimulus);
        (step.output, step.slow)
    };
    for _ in 0..quiet {
        baseline = advance(baseline, 0.);
    }
    let mut values = [0.; N];
    for (at, out) in values.iter_mut().enumerate() {
        let mut state = baseline;
        for slot in 0..N {
            let input = if slot == at { amplitude } else { 0. };
            for _ in 0..period {
                state = advance(state, input);
            }
        }
        if !state.0.is_finite() || !state.1.is_finite() {
            return Err("non-finite isolated cell response".into());
        }
        *out = state.0;
    }
    Ok(values)
}

pub(super) fn run(
    model: &NeuralTokenInference,
    quiet: u32,
    three_slots: bool,
    mut out: impl Write,
) -> TokenResult<()> {
    let graph = model.execution();
    let mut incoming = HashMap::new();
    for &dest in graph.edges().targets() {
        let id = graph.neuron_ids()[dest as usize];
        *incoming.entry(id).or_insert(0usize) += 1;
    }
    let base = graph
        .continuous_params()
        .ok_or("expected continuous cells")?;
    let ticks = model.ticks_per_token();
    let drive = model.input_amplitude();
    let fields = if three_slots {
        "early\tmiddle\tlate"
    } else {
        "old\tfresh\tbase_memory_old\tbase_memory_fresh\tbase_bias_old\tbase_bias_fresh\tshared_old\tshared_fresh"
    };
    writeln!(
        out,
        "port\tid\tincoming\tticks\tquiet\tdrive\tmemory\tbias\t{fields}"
    )?;
    for (port, id) in model.input_ids().iter().enumerate() {
        let memory = base.memory
            + graph
                .continuous_memory_offsets()
                .get(id)
                .copied()
                .unwrap_or_default();
        let bias = base.bias
            + graph
                .continuous_bias_offsets()
                .get(id)
                .copied()
                .unwrap_or_default();
        let n = incoming.get(id).copied().unwrap_or_default();
        write!(
            out,
            "{port}\t{}\t{n}\t{ticks}\t{quiet}\t{drive}\t{memory}\t{bias}",
            id.get()
        )?;
        let fitted = ContinuousParams {
            memory,
            bias,
            ..base
        };
        if three_slots {
            let [a, b, c] = response(fitted, drive, ticks, quiet)?;
            writeln!(out, "\t{a}\t{b}\t{c}")?;
            continue;
        }
        for p in [
            fitted,
            ContinuousParams { bias, ..base },
            ContinuousParams { memory, ..base },
            base,
        ] {
            let [old, fresh] = response(p, drive, ticks, quiet)?;
            write!(out, "\t{old}\t{fresh}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::core::{continuous::SlowState, gated::UpdateGate};
    use nerva_token::NeuralTokenModel;
    #[test]
    fn isolated_input_matches_stream_on_each_clock_even_with_offsets_and_slow_state()
    -> TokenResult<()> {
        for t in 1..=3 {
            let (g, ids, outs) = NeuralTokenModel::seed_graph(32, 4, 6, 9)?;
            let mut trained =
                NeuralTokenModel::from_network_with_period(g, ids, outs, Default::default(), t)?;
            let mut ports = trained.input_ids().to_vec();
            ports.reverse();
            trained.initialize_update_gate(UpdateGate {
                recurrent: -1.,
                input: 8.,
                bias: -0.5,
            })?;
            trained.initialize_slow_state(SlowState {
                retention: 0.9,
                input_gain: 0.04,
                coupling: 0.4,
            })?;
            trained.initialize_cell_biases(
                ports
                    .iter()
                    .enumerate()
                    .map(|(i, &id)| (id, -0.03 + 0.02 * i as f32))
                    .collect(),
            )?;
            trained.set_trainable_cell_memory(|id| 0.1 + 0.1 * id.get() as f32 % 0.5)?;
            let mut model =
                NeuralTokenInference::from_checkpoint(&trained.inference_checkpoint()?)?;
            let mut buf = vec![];
            let mut spaced = vec![];
            run(&model, 5, false, &mut buf)?;
            run(&model, 5, true, &mut spaced)?;
            let mut slot = vec![];
            for id in model.input_ids() {
                slot.push(
                    model
                        .execution()
                        .neuron_ids()
                        .iter()
                        .position(|k| k == id)
                        .unwrap(),
                );
            }
            let mut lane = model.tick_stream(rule()?)?;
            for (buf, n, columns) in [(&buf, 2, 16), (&spaced, 3, 11)] {
                for (i, line) in std::str::from_utf8(buf)?.lines().skip(1).enumerate() {
                    let v: Vec<_> = line.split('\t').collect();
                    assert_eq!(v.len(), columns);
                    assert_eq!(v[0].parse::<usize>()?, i);
                    assert_eq!(v[2], "0");
                    for j in 0..n {
                        lane.reset_sequence()?;
                        for _ in 0..5 {
                            lane.tick(None)?;
                        }
                        for k in 0..n {
                            for _ in 0..t {
                                lane.tick(Some(if j == k { i } else { (i + 1) % 4 }))?;
                            }
                        }
                        let actual = lane.execution().outputs()[slot[i]];
                        assert_eq!(v[8 + j].parse::<f32>()?, actual);
                    }
                }
                assert_eq!(std::str::from_utf8(buf)?.lines().count(), 5);
            }
        }
        Ok(())
    }
}
