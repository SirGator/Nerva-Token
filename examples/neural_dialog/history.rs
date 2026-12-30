//! Diagnostic branches from a distractor before the actual question.
//! A branch point is used only to replay many independent trials efficiently.
use super::*;

fn prime(
    stream: &mut NeuralTokenSession<'_>,
    period: u32,
    mode: &str,
    tokens: &[usize],
) -> TokenResult<()> {
    stream.reset_sequence()?;
    match mode {
        "intact" | "cells" | "traces" | "reset" => {
            for &id in tokens {
                stream.advance_token(id)?;
            }
            match mode {
                "cells" => stream.clear_synaptic_trace()?,
                "traces" => stream.reset_activity_keep_trace()?,
                "reset" => stream.reset_sequence()?,
                _ => (),
            }
        }
        "dry" => {
            for &id in tokens {
                stream.advance_without_trace_writes(id)?;
            }
        }
        "silent" => {
            for _ in tokens {
                for _ in 0..period {
                    stream.tick_without_input()?;
                }
            }
        }
        _ => return Err("unrecognized history intervention".into()),
    }
    Ok(())
}

pub(super) fn run(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    period: u32,
) -> TokenResult<()> {
    let Format::Dialog(t) = format else {
        return Err("history requires a dialogue checkpoint".into());
    };
    let mut out = io::stdout().lock();
    let mut lines = io::stdin().lock().lines();
    while let Some(header) = lines.next() {
        let header = header?;
        let parts = header.split('\t').collect::<Vec<_>>();
        let [mode, raw, tail, n] = &parts[..] else {
            return Err("expected mode, hex prefix, tail length in tokens and trial count".into());
        };
        let prefix = t.encode(&from_hex(raw)?)?;
        let len = tail.parse::<usize>()?;
        let count = n.parse::<usize>()?;
        if count == 0 || len > prefix.len() {
            return Err("invalid history length or empty panel".into());
        }
        prime(stream, period, mode, &prefix[prefix.len() - len..])?;
        let point = stream.point()?;
        writeln!(out, "{}\t{}\t{}", len, stream.ticks(), count)?;
        for _ in 0..count {
            let item = lines.next().ok_or("truncated trial group")??;
            let (limit, query) = item
                .split_once('\t')
                .ok_or("expected limit and hex question")?;
            stream.restore_point(&point)?;
            let reply = format.continue_with(stream, &from_hex(query)?, limit.parse()?)?;
            write_reply(&mut out, &reply)?;
        }
    }
    Ok(())
}

/// Read-only snapshots of all non-zero transmission paths, with no suffix
/// or answer symbols. The signed and absolute sums use baseline edge mass.
pub(super) fn activity(
    format: &Format,
    model: &mut NeuralTokenInference,
    period: u32,
    trace: ActivityTrace,
) -> TokenResult<()> {
    let Format::Dialog(t) = format else {
        return Err("activity requires a dialogue checkpoint".into());
    };
    let mut lane = model.tick_stream(trace)?;
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (n, raw) = line
            .split_once('\t')
            .ok_or("expected history length and hex prefix")?;
        let ids = t.encode(&from_hex(raw)?)?;
        let n = n.parse::<usize>()?;
        let prefix = &ids[ids.len().checked_sub(n).ok_or("prefix too short")?..];
        lane.reset_sequence()?;
        let mut writes = 0_u64;
        let mut clipped = 0_u64;
        for &id in prefix {
            for _ in 0..period {
                lane.tick_observed(Some(id), |_, s, _, change| {
                    if change != 0.0 {
                        writes += 1;
                        clipped += u64::from((s + change).abs() > 0.9);
                    }
                })?;
            }
        }
        let graph = lane.execution();
        let edges = graph.edges();
        let mut total = 0usize;
        let mut nonzero = 0usize;
        let mut capped = 0usize;
        let (mut mass, mut abs, mut signed) = (0.0, 0.0, 0.0);
        for (i, &w) in edges.amplitudes().iter().enumerate() {
            if w == 0. || !edges.enabled()[i] {
                continue;
            }
            let s = graph.synaptic_trace().get(i).copied().unwrap_or(0.);
            let weight = f64::from(w.abs());
            total += 1;
            nonzero += usize::from(s != 0.);
            capped += usize::from(s.abs() == 0.9);
            mass += weight;
            abs += weight * f64::from(s.abs());
            signed += weight * f64::from(s);
        }
        let mut high = 0;
        let mut energy = 0.;
        let outputs = graph.outputs();
        for &x in outputs {
            high += usize::from(x.abs() >= 0.95);
            energy += f64::from(x).powi(2);
        }
        writeln!(
            out,
            "{n}\t{}\t{writes}\t{clipped}\t{total}\t{nonzero}\t{capped}\t{mass}\t{abs}\t{signed}\t{}\t{high}\t{energy}",
            lane.ticks(),
            outputs.len()
        )?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(device: Option<usize>) -> TokenResult<()> {
        let t = DialogTokenizer::train(["Udo hat Zeit."; 3], 4)?;
        let prefix = "Udo hat Zeit.\n";
        let suffix = "Wie heißt er?";
        let ids = t.encode(prefix)?;
        let vocab = t.tokenizer().vocab_size();
        let format = Format::Dialog(t);
        let mut graph = nerva_token::NeuralTokenModel::from_size(
            2 * vocab + 64,
            vocab,
            6,
            nerva_token::NeuralTokenConfig::default(),
        )?;
        let period = graph.ticks_per_token();
        #[cfg(feature = "cuda")]
        let gpu = device.map(nerva::compute::CudaCompute::new).transpose()?;
        #[cfg(not(feature = "cuda"))]
        assert!(device.is_none());
        let mut session = match () {
            #[cfg(feature = "cuda")]
            _ if gpu.is_some() => graph.cuda_session(gpu.as_ref().unwrap(), rule()?)?,
            _ => graph.session(rule()?)?,
        };
        // Compare independent explicit replay including every unforced tick.
        // No post-response ticks occur after the last generated token.
        let timing = Delays {
            input: 0,
            prompt: 2,
            response: 1,
            output: 4,
        };
        let observed = format.generate_timed(&mut session, prefix, 4, timing)?;
        assert!(observed.ids.len() >= 2);
        let after = session.observe()?.logits;
        assert_eq!(observed.prefix, ids.len() + 1);
        assert_eq!(
            session.ticks(),
            (ids.len() + 1 + observed.ids.len()) as u64 * u64::from(period)
                + 3
                + 4 * (observed.ids.len() - 1) as u64
        );
        session.reset_sequence()?;
        for &id in &ids {
            session.advance_token(id)?;
        }
        session.tick_without_input()?;
        session.tick_without_input()?;
        session.advance_token(DialogTokenizer::ANSWER)?;
        session.tick_without_input()?;
        for (k, &id) in observed.ids.iter().enumerate() {
            if k > 0 {
                for _ in 0..4 {
                    session.tick_without_input()?;
                }
            }
            assert_eq!(id, session.greedy_next()?);
        }
        assert_eq!(session.observe()?.logits, after);
        let full = format.generate(&mut session, &format!("{prefix}{suffix}"), 4)?;
        let fresh = format.generate(&mut session, suffix, 4)?;
        for mode in ["intact", "traces", "dry", "cells", "silent", "reset"] {
            prime(&mut session, period, mode, &ids)?;
            let before = if mode == "reset" {
                0
            } else {
                ids.len() as u64 * u64::from(period)
            };
            assert_eq!(session.ticks(), before);
            let point = session.point()?;
            let a = format.continue_with(&mut session, suffix, 4)?;
            let after = session.observe()?.logits;
            session.restore_point(&point)?;
            assert_eq!(session.ticks(), before);
            let b = format.continue_with(&mut session, suffix, 4)?;
            assert_eq!(session.observe()?.logits, after);
            assert_eq!(a.ids, b.ids);
            if mode == "intact" {
                assert_eq!(a.ids, full.ids);
                assert_eq!(full.prefix, ids.len() + a.prefix);
            }
            if mode == "reset" {
                assert_eq!(a.ids, fresh.ids);
            }
        }
        assert!(prime(&mut session, period, "unknown", &ids).is_err());
        Ok(())
    }

    #[test]
    fn history_replays_independent_suffixes() -> TokenResult<()> {
        check(None)
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn history_replays_on_cuda() -> TokenResult<()> {
        check(Some(0))
    }
}
