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
