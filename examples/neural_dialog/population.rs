//! Observe an entire population at a selected point in a stimulus stream.
//! Topology is reported once, keyed by stable IDs. Base weights do not
//! include presynaptic transfer, sparse routing or temporary traces.
use super::*;
use std::collections::HashMap;

fn inventory(m: &NeuralTokenInference, out: &mut impl Write) -> TokenResult<()> {
    let labels = separation::port_groups(m)?;
    let inputs: HashMap<_, _> = m
        .input_ids()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let outputs: HashMap<_, _> = m
        .output_ids()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let graph = m.execution();
    let ids = graph.neuron_ids();
    for (&id, &role) in ids.iter().zip(&labels) {
        let (kind, i) = match role {
            0 => ("input", inputs[&id].to_string()),
            1 => ("core", "-".to_string()),
            _ => ("output", outputs[&id].to_string()),
        };
        writeln!(out, "cell\t{}\t{kind}\t{i}", id.get())?;
    }
    let edges = graph.edges();
    for (i, &w) in edges.amplitudes().iter().enumerate() {
        let a = edges.sources()[i] as usize;
        let b = edges.targets()[i] as usize;
        if labels[a] == 0 && edges.enabled()[i] && edges.channels()[i].carries_amplitude() {
            writeln!(out, "contact\t{}\t{}\t{w}", inputs[&ids[a]], ids[b].get())?;
        }
    }
    writeln!(out, "--")?;
    Ok(())
}

pub(super) fn run(
    format: &Format,
    m: &mut NeuralTokenInference,
    trace: ActivityTrace,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    inventory(m, &mut out)?;
    let period = m.ticks_per_token();
    let mut lane = m.tick_stream(trace)?;
    for line in src.lines() {
        let s = line?;
        let mut f = s.split('\t');
        let (Some(raw), Some(at), Some(wait), None) = (f.next(), f.next(), f.next(), f.next())
        else {
            return Err("expected hex prompt, optional gap index (- for none), final wait".into());
        };
        let text = from_hex(raw)?;
        let ids = match format {
            Format::Plain(t) => t.encode(&text)?,
            Format::Dialog(t) => t.prompt(&text)?,
        };
        let gaps = if at == "-" {
            vec![]
        } else {
            transfer::parse_gaps(at)?
        };
        let wait = wait.parse::<u32>()?;
        lane.reset_sequence()?;
        transfer::play_prefix(&mut lane, &ids, period, &gaps)?;
        for _ in 0..wait {
            lane.tick(None)?;
        }
        write!(out, "{}", lane.ticks())?;
        for &value in lane.execution().outputs() {
            if !value.is_finite() {
                return Err("non-finite cell response".into());
            }
            write!(out, "\t{value}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::NeuralTokenModel;
    #[test]
    fn port_order_and_state_match_an_independent_stream() -> TokenResult<()> {
        let (network, mut ins, mut outs) = NeuralTokenModel::seed_graph(64, 8, 7, 9)?;
        ins.reverse();
        outs.rotate_right(3);
        let mut taught = NeuralTokenModel::from_network_with_period(
            network,
            ins.clone(),
            outs.clone(),
            Default::default(),
            2,
        )?;
        taught.enable_trainable_cell_biases()?;
        let mut m = NeuralTokenInference::from_checkpoint(&taught.inference_checkpoint()?)?;
        let fmt = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let mut out = vec![];
        run(
            &fmt,
            &mut m,
            rule()?,
            &b"4142\t1\t2\n4142\t-\t0\n4142\t1:3\t2\n4142\t1\t2\n"[..],
            &mut out,
        )?;
        let mut lines = std::str::from_utf8(&out)?.lines();
        let mut contacts = 0;
        for info in lines.by_ref().take_while(|s| *s != "--") {
            let f = info.split('\t').collect::<Vec<_>>();
            match f[0] {
                "cell" => {
                    let id = f[1].parse::<u64>()?;
                    match f[2] {
                        "input" => assert_eq!(ins[f[3].parse::<usize>()?].get(), id),
                        "output" => assert_eq!(outs[f[3].parse::<usize>()?].get(), id),
                        "core" => assert_eq!(f[3], "-"),
                        _ => panic!(),
                    }
                }
                "contact" => {
                    contacts += 1;
                    assert!(f[3].parse::<f32>()?.is_finite());
                }
                _ => panic!(),
            }
        }
        assert_eq!(contacts, 8 * 7);
        let mut stream = m.tick_stream(rule()?)?;
        for gap in [1, 0, 3, 1] {
            let mut cells = lines.next().unwrap().split('\t');
            stream.reset_sequence()?;
            for i in [0, 1] {
                stream.tick(Some(i))?;
                stream.tick(Some(i))?;
                let idle = if i == 0 || gap == 0 { gap } else { 2 };
                for _ in 0..idle {
                    stream.tick(None)?;
                }
            }
            assert_eq!(cells.next().unwrap().parse::<u64>()?, stream.ticks());
            let actual = cells.map(str::parse).collect::<Result<Vec<f32>, _>>()?;
            assert_eq!(actual, stream.execution().outputs());
        }
        assert!(lines.next().is_none());
        drop(stream);
        for bad in ["4142\t3\t0\n", "4142\t1\n", "4142\t0\t0\tbad\n"] {
            assert!(run(&fmt, &mut m, rule()?, bad.as_bytes(), vec![]).is_err());
        }
        Ok(())
    }
}
