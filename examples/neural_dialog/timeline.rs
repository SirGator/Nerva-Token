//! Replay arbitrary sequences on a plain frozen graph. Scores are in port
//! order. The optional response delay runs after the complete suffix. It
//! is independent of the silence before the diagnostic cut.
use super::*;

pub(super) fn run(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    response_wait: u32,
) -> TokenResult<()> {
    let Format::Plain(vocab) = format else {
        return Err("plain token graph required".into());
    };
    replay(
        vocab,
        stream,
        response_wait,
        io::stdin().lock(),
        io::BufWriter::new(io::stdout().lock()),
    )
}

fn replay(
    vocab: &Tokenizer,
    stream: &mut NeuralTokenSession<'_>,
    response_wait: u32,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    for line in src.lines() {
        let line = line?;
        let mut fields = line.split('\t');
        let (Some(a), Some(n), Some(cut), Some(b), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            return Err("expected hex prefix, silent ticks, cut, hex suffix".into());
        };
        let pause = n.parse::<u32>()?;
        let (prefix, suffix) = (vocab.encode(&from_hex(a)?)?, vocab.encode(&from_hex(b)?)?);
        if prefix.is_empty() && suffix.is_empty() {
            return Err("at least one token is required".into());
        }
        stream.reset_sequence()?;
        for id in prefix {
            stream.advance_token(id)?;
        }
        for _ in 0..pause {
            stream.tick_without_input()?;
        }
        match cut {
            "intact" => {}
            "traces" => stream.clear_synaptic_trace()?,
            "cells" => stream.reset_activity_keep_trace()?,
            "empty" => {
                stream.clear_synaptic_trace()?;
                stream.reset_activity_keep_trace()?;
            }
            _ => return Err("expected intact, traces, cells or empty".into()),
        }
        for id in suffix {
            stream.advance_token(id)?;
        }
        for _ in 0..response_wait {
            stream.tick_without_input()?;
        }
        let z = stream.observe()?.logits;
        if z.iter().any(|x| !x.is_finite()) {
            return Err("non-finite output".into());
        }
        write!(out, "{}", stream.ticks())?;
        for x in z {
            write!(out, "\t{x}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_pause_follows_the_cut_and_the_last_stimulus() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let mut m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut s = m.session(rule()?)?;
        let mut out = vec![];
        let requests = b"4142\t2\ttraces\t31\n414231\t0\tintact\t\n";
        replay(&vocab, &mut s, 1, &requests[..], &mut out)?;
        let rows = std::str::from_utf8(&out)?.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 2);
        for (row, cut) in rows.iter().zip([true, false]) {
            let z = row
                .split('\t')
                .map(str::parse)
                .collect::<Result<Vec<f32>, _>>()?;
            s.reset_sequence()?;
            for id in [0, 1] {
                s.advance_token(id)?;
            }
            if cut {
                s.tick_without_input()?;
                s.tick_without_input()?;
                s.clear_synaptic_trace()?;
            }
            s.advance_token(6)?;
            s.tick_without_input()?;
            assert_eq!(z[0], if cut { 15. } else { 13. });
            assert_eq!(z[1..], s.observe()?.logits);
        }
        Ok(())
    }

    #[test]
    fn delayed_measures_the_live_trajectory_and_restarts_each_line() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let mut m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut s = m.session(rule()?)?;
        let mut out = vec![];
        let requests = b"4142\t6\tintact\t31\n4344\t0\tempty\t32\n4142\t6\tintact\t31\n";
        replay(&vocab, &mut s, 0, &requests[..], &mut out)?;
        let rows = std::str::from_utf8(&out)?.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], rows[2]);
        assert!(rows[1].starts_with("12\t"));
        let z = rows[0]
            .split('\t')
            .map(str::parse)
            .collect::<Result<Vec<f32>, _>>()?;
        assert_eq!(z[0], 18.);
        s.reset_sequence()?;
        for id in [0, 1] {
            s.advance_token(id)?;
        }
        for _ in 0..6 {
            s.tick_without_input()?;
        }
        s.advance_token(6)?;
        assert_eq!(z[1..], s.observe()?.logits);
        let fmt = Format::Plain(vocab.clone());
        let reply = fmt.generate_timed(
            &mut s,
            "AB",
            3,
            Delays {
                prompt: 0,
                response: 2,
                output: 3,
            },
        )?;
        assert_eq!(s.ticks(), 28);
        s.reset_sequence()?;
        for id in [0, 1] {
            s.advance_token(id)?;
        }
        for _ in 0..2 {
            s.tick_without_input()?;
        }
        for (k, id) in reply.ids.into_iter().enumerate() {
            if k != 0 {
                for _ in 0..3 {
                    s.tick_without_input()?;
                }
            }
            assert_eq!(id, s.greedy_next()?);
        }
        assert_eq!(s.ticks(), 28);
        for bad in [
            "\t1\tintact\t\n",
            "41\t-1\tintact\t31\n",
            "41\t2\tunknown\t31\n",
            "41\t2\tcells\n",
        ] {
            assert!(replay(&vocab, &mut s, 0, bad.as_bytes(), io::sink()).is_err());
        }
        Ok(())
    }
}
