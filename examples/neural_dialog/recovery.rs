//! Read-only CPU interventions. Scored rows never carry the expected answer.
//! A drive-only row advances the same frozen stream without eliciting an output.
use super::*;
use nerva::core::{NeuronId, SynapseId};
use nerva_token::{EventStream, FrozenGroup};

/// A second, matched copy with feedback blocked gets exactly the same pulse.
/// Other intervention combinations remain unsupported.
fn split_pulse(opts: &[String]) -> TokenResult<(&[String], Vec<(NeuronId, f32)>)> {
    let [base @ .., flag, drives] = opts else {
        return Ok((opts, vec![]));
    };
    if flag != "--pulse" {
        return Ok((opts, vec![]));
    }
    if !(base.is_empty() || matches!(base, [k, _] if k == "--block")) {
        return Err("pulse may follow only a block".into());
    }
    let mut pulse = Vec::new();
    for pair in drives.split(',') {
        let (i, x) = pair.split_once(':').ok_or("expected ID:CURRENT")?;
        pulse.push((NeuronId(i.parse()?), x.parse()?));
    }
    Ok((base, pulse))
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, mode, opts @ ..] = args else {
        return Err("expected recovery FILE graph|answers|states|path [INTERVENTION]".into());
    };
    let (mut writes, cp, vocab) = Writes::read(BufReader::new(File::open(path)?))?;
    let mut read = true;
    let (opts, pulse) = split_pulse(opts)?;
    let mut model = match opts {
        [] => NeuralTokenInference::from_checkpoint(&cp)?,
        [flag] if flag == "--no-read" => {
            read = false;
            NeuralTokenInference::from_checkpoint(&cp)?
        }
        [flag, x] if flag == "--write-scale" => {
            writes = writes.probe_scale(x)?;
            NeuralTokenInference::from_checkpoint(&cp)?
        }
        [flag, x] if flag == "--gate-delta" => {
            let original = NeuralTokenInference::from_checkpoint(&cp)?;
            let mut gate = original
                .execution()
                .continuous_params()
                .and_then(|p| p.gate)
                .ok_or("no fitted update gate")?;
            gate.bias += x.parse::<f32>()?;
            NeuralTokenInference::from_checkpoint_probing_gate(&cp, gate)?
        }
        [flag, ids] if flag == "--block" => {
            let ids = ids
                .split(',')
                .map(|x| x.parse().map(SynapseId))
                .collect::<Result<Vec<_>, _>>()?;
            NeuralTokenInference::from_checkpoint_blocking(&cp, &ids)?
        }
        [flag, file, groups] if flag == "--restore" => {
            let (rule, donor, tok) = Writes::read(BufReader::new(File::open(file)?))?;
            if rule != writes || tok != vocab {
                return Err("mismatched vocabulary or local write rule".into());
            }
            let mut parts = vec![];
            for s in groups.split(',') {
                parts.push(match s {
                    "weights" => FrozenGroup::Weights,
                    "biases" => FrozenGroup::Biases,
                    "memory" => FrozenGroup::Memory,
                    "gate" => FrozenGroup::Gate,
                    _ => return Err("expected weights,biases,memory,gate or a subset".into()),
                });
            }
            NeuralTokenInference::from_checkpoints_restoring(&cp, &donor, &parts)?
        }
        _ => return Err("unknown intervention or combination".into()),
    };
    let out = io::BufWriter::new(io::stdout().lock());
    if mode == "graph" {
        if !pulse.is_empty() {
            return Err("a pulse needs a timed measurement".into());
        }
        return graph(&model, out);
    }
    if model.ticks_per_token() != 1 || !matches!(mode.as_str(), "answers" | "states" | "path") {
        return Err("expected answers, states or path with one tick per token".into());
    }
    let mut stream = model.tick_stream(writes.rule()?)?;
    stream.set_synaptic_trace_read(read);
    replay(&vocab, &mut stream, mode, &pulse, io::stdin().lock(), out)
}

fn graph(model: &NeuralTokenInference, mut out: impl Write) -> TokenResult<()> {
    let lane = model.execution();
    let p = lane
        .continuous_params()
        .ok_or("continuous cells required")?;
    let g = p.gate.ok_or("no fitted update gate")?;
    writeln!(out, "gate\t{}\t{}\t{}", g.recurrent, g.input, g.bias)?;
    for &id in lane.neuron_ids() {
        let kind = if model.input_ids().contains(&id) {
            "in"
        } else if model.output_ids().contains(&id) {
            "out"
        } else {
            "core"
        };
        let bias = p.bias
            + lane
                .continuous_bias_offsets()
                .get(&id)
                .copied()
                .unwrap_or(0.);
        let mem = p.memory
            + lane
                .continuous_memory_offsets()
                .get(&id)
                .copied()
                .unwrap_or(0.);
        let sign = lane
            .network()
            .neuron(id)
            .ok_or("missing neuron")?
            .polarity()
            .sign();
        writeln!(out, "cell\t{}\t{kind}\t{sign}\t{bias}\t{mem}", id.get())?;
    }
    for &id in lane.edges().synapse_ids() {
        let s = lane.network().synapse(id).ok_or("missing contact")?;
        writeln!(
            out,
            "edge\t{}\t{}\t{}\t{}",
            id.get(),
            s.pre().get(),
            s.post().get(),
            s.weight().get()
        )?;
    }
    out.flush()?;
    Ok(())
}

fn winner(values: &[f32]) -> TokenResult<usize> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("non-finite scores".into());
    }
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .ok_or_else(|| "missing scores".into())
}

fn log_path(s: &EventStream<'_>, out: &mut impl Write) -> TokenResult<()> {
    let lane = s.execution();
    let trace_l1 = lane
        .synaptic_trace()
        .iter()
        .map(|x| x.abs() as f64)
        .sum::<f64>();
    write!(out, "tick\t{}\t{trace_l1}", s.ticks())?;
    for v in lane.outputs() {
        write!(out, "\t{v}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn replay(
    vocab: &Tokenizer,
    stream: &mut EventStream<'_>,
    mode: &str,
    pulse: &[(NeuronId, f32)],
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let mut previous_drive = false;
    for line in src.lines() {
        let line = line?;
        let fields = line.split('\t').collect::<Vec<_>>();
        let [start, a, n, cut, b, delay] = fields.as_slice() else {
            return Err("expected start, hex prefix, pause, cut, hex suffix and wait".into());
        };
        let pause = n.parse::<u32>()?;
        let delay = delay.parse::<u32>()?;
        let prefix = vocab.encode(&from_hex(a)?)?;
        let suffix = vocab.encode(&from_hex(b)?)?;
        let drive = *start == "drive";
        if prefix.is_empty() && suffix.is_empty() {
            return Err("empty row".into());
        }
        match *start {
            "new" | "drive" => stream.reset_sequence()?,
            "carry" if previous_drive => {}
            _ => return Err("new or drive required, carry must follow an unscored drive".into()),
        }
        previous_drive = drive;
        if drive && (delay != 0 || *cut != "intact" || !pulse.is_empty()) {
            return Err("unscored replay requires intact dynamics and no final wait".into());
        }
        let mut tick = |s: &mut EventStream<'_>, token: Option<usize>| -> TokenResult<()> {
            s.tick(token)?;
            if mode == "path" {
                log_path(s, &mut out)?;
            }
            Ok(())
        };
        for x in prefix {
            tick(stream, Some(x))?;
        }
        for _ in 0..pause {
            tick(stream, None)?;
        }
        match *cut {
            "intact" => {}
            "cells" => stream.reset_activity_keep_trace()?,
            "traces" => stream.clear_synaptic_trace(),
            "empty" => {
                stream.clear_synaptic_trace();
                stream.reset_activity_keep_trace()?;
            }
            _ => return Err("unknown cut".into()),
        }
        for x in suffix {
            tick(stream, Some(x))?;
        }
        if drive {
            continue;
        }
        if delay == 0 && !pulse.is_empty() {
            return Err("probe requires a response delay".into());
        }
        for i in 0..delay {
            if i == 0 && !pulse.is_empty() {
                stream.tick_with_probe(pulse)?;
            } else {
                stream.tick(None)?;
            }
            if mode == "path" {
                log_path(stream, &mut out)?;
            }
        }
        let first = stream.observe()?.logits;
        let x = winner(&first)?;
        let state = (mode == "states").then(|| stream.execution().outputs().to_vec());
        stream.tick(Some(x))?;
        if mode == "path" {
            log_path(stream, &mut out)?;
        }
        let second = stream.observe()?.logits;
        let y = winner(&second)?;
        write!(out, "{}\t{x}\t{y}", stream.ticks())?;
        if let Some(state) = state {
            for value in first.iter().chain(&second).chain(&state) {
                write!(out, "\t{value}")?;
            }
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::{NeuralTokenModel, RegionalContacts};

    #[test]
    fn block_and_current_can_be_crossed_without_changing_the_drive() -> TokenResult<()> {
        let both = ["--block", "1,3", "--pulse", "15:0.4,16:-0.4"].map(String::from);
        let expected = vec![(NeuronId(15), 0.4), (NeuronId(16), -0.4)];
        assert_eq!(split_pulse(&both)?, (&both[..2], expected.clone()));
        assert_eq!(split_pulse(&both[2..])?, (&both[..0], expected));
        assert_eq!(split_pulse(&both[..2])?, (&both[..2], vec![]));
        assert!(split_pulse(&["--gate-delta", "1", "--pulse", "1:0"].map(String::from)).is_err());
        assert!(split_pulse(&["--block", "1", "--pulse", "0"].map(String::from)).is_err());
        Ok(())
    }

    fn setup() -> TokenResult<(Tokenizer, NeuralTokenInference)> {
        let tok = Tokenizer::from_text("ABCDEF12");
        let contacts = RegionalContacts {
            input_to_core: 64,
            core_to_output: 64,
            core_to_core: 128,
            output_to_core: 8,
        };
        let (g, a, b) = NeuralTokenModel::regional_graph(48, 8, contacts, 8023)?;
        let m = NeuralTokenModel::from_network_with_period(g, a, b, Default::default(), 1)?;
        Ok((
            tok,
            NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?,
        ))
    }

    #[test]
    fn free_answers_and_driven_context_match_native_greedy() -> TokenResult<()> {
        let (tok, mut m) = setup()?;
        let mut out = vec![];
        let input=b"new\t41\t0\tintact\t42\t2\ndrive\t31\t2\tintact\t32\t0\ncarry\t4142\t0\tintact\t\t2\nnew\t4142\t0\tintact\t\t2\n";
        replay(
            &tok,
            &mut m.tick_stream(rule()?)?,
            "states",
            &[],
            &input[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], rows[2]);
        let mut s = m.session(rule()?)?;
        for (i, row) in rows.iter().enumerate() {
            let values = row
                .split('\t')
                .map(str::parse)
                .collect::<Result<Vec<f32>, _>>()?;
            assert_eq!(values.len(), 3 + 8 + 8 + 48);
            s.reset_sequence()?;
            if i == 1 {
                s.advance_token(tok.encode("1")?[0])?;
                for _ in 0..2 {
                    s.tick_without_input()?;
                }
                s.advance_token(tok.encode("2")?[0])?;
            }
            for x in tok.encode("AB")? {
                s.advance_token(x)?;
            }
            for _ in 0..2 {
                s.tick_without_input()?;
            }
            assert_eq!(values[3..11], s.observe()?.logits);
            assert_eq!(values[1], s.greedy_next()? as f32);
            assert_eq!(values[0], s.ticks() as f32);
            assert_eq!(values[11..19], s.observe()?.logits);
            assert_eq!(values[2], s.greedy_next()? as f32);
        }
        Ok(())
    }

    #[test]
    fn refuse_ambiguous_resets_and_leaking_test_history() -> TokenResult<()> {
        let (tok, mut m) = setup()?;
        for data in [
            "carry\t41\t0\tintact\t\t2\n",
            "new\t41\t0\tintact\t\t2\ncarry\t41\t0\tintact\t\t2\n",
            "new\t41\t0\tfoo\t\t2\n",
            "new\t\t0\tintact\t\t2\n",
            "drive\t41\t0\ttraces\t\t2\n",
        ] {
            let mut s = m.tick_stream(rule()?)?;
            assert!(replay(&tok, &mut s, "answers", &[], data.as_bytes(), vec![]).is_err());
        }
        Ok(())
    }
}
