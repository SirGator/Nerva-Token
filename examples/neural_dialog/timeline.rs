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
    for (row, line) in src.lines().enumerate() {
        let line = line?;
        let mut fields = line.split('\t');
        let (Some(a), Some(n), Some(cut), Some(b)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err("expected hex prefix, silent ticks, cut, hex suffix".into());
        };
        let mut generation = None;
        let mut onset = None;
        let mut carry = false;
        let mut stimuli = Vec::new();
        for field in fields {
            if let Some(value) = field.strip_prefix("generate=") {
                let k = value.parse::<std::num::NonZeroUsize>()?.get();
                if generation.replace(k).is_some() {
                    return Err("duplicate generation count".into());
                }
            } else if let Some(value) = field.strip_prefix("onset=") {
                let n = value.parse::<u32>()?;
                if n == u32::MAX || onset.replace(n).is_some() {
                    return Err("invalid or duplicate onset".into());
                }
            } else if field == "carry" {
                if row == 0 || carry {
                    return Err("carry needs a preceding row and may appear once".into());
                }
                carry = true;
            } else if let Some(value) = field.strip_prefix("stimulus=") {
                let (hex, gap) = value.split_once('/').ok_or("expected stimulus=HEX/TICKS")?;
                let ids = vocab.encode(&from_hex(hex)?)?;
                let gap = gap.parse::<u32>()?;
                if ids.is_empty() || gap == u32::MAX {
                    return Err("empty intervening stimulus or invalid gap".into());
                }
                stimuli.push((ids, gap));
            } else {
                return Err(
                    "expected generate=COUNT, onset=TICKS, stimulus=HEX/TICKS or carry".into(),
                );
            }
        }
        let pause = n.parse::<u32>()?;
        let (prefix, suffix) = (vocab.encode(&from_hex(a)?)?, vocab.encode(&from_hex(b)?)?);
        if prefix.is_empty() && suffix.is_empty() && stimuli.is_empty() {
            return Err("at least one token is required".into());
        }
        if !carry {
            stream.reset_sequence()?;
        }
        for _ in 0..onset.unwrap_or(0) {
            stream.tick_without_input()?;
        }
        for id in prefix {
            stream.advance_token(id)?;
        }
        for _ in 0..pause {
            stream.tick_without_input()?;
        }
        // An intervening stimulus has its normal duration. The caller
        // controls the silent time on either side and sees the full clock.
        for (ids, gap) in stimuli {
            for id in ids {
                stream.advance_token(id)?;
            }
            for _ in 0..gap {
                stream.tick_without_input()?;
            }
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
        if let Some(count) = generation {
            // The first field is always the clock before the first
            // prediction. All later choices see the model's own tokens.
            write!(out, "{}", stream.ticks())?;
            for _ in 0..count {
                write!(out, "\t{}", stream.greedy_next()?)?;
            }
            writeln!(out)?;
            continue;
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
    fn delayed_generation_keeps_the_clock_and_the_free_running_output() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let mut m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut s = m.session(rule()?)?;
        let mut out = vec![];
        let text = b"4142\t6\tintact\t31\tgenerate=5\n414231\t0\tintact\t\tgenerate=5\n";
        replay(&vocab, &mut s, 2, &text[..], &mut out)?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|line| {
                line.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0], 20);
        assert_eq!(rows[1][0], 14);
        s.reset_sequence()?;
        s.advance_token(0)?;
        s.advance_token(1)?;
        for _ in 0..6 {
            s.tick_without_input()?;
        }
        s.advance_token(6)?;
        for _ in 0..2 {
            s.tick_without_input()?;
        }
        for &id in &rows[0][1..] {
            assert_eq!(s.greedy_next()?, id);
        }
        assert_eq!(s.ticks(), 40);
        let fmt = Format::Plain(vocab.clone());
        let reply = fmt.generate_timed(
            &mut s,
            "AB1",
            5,
            Delays {
                input: 0,
                prompt: 0,
                response: 2,
                output: 0,
            },
        )?;
        assert_eq!(reply.ids, rows[1][1..]);
        for bad in ["", "generate=0", "generate=-1", "2", "generate=1\t1"] {
            let line = format!("41\t2\tintact\t31\t{bad}\n");
            assert!(replay(&vocab, &mut s, 0, line.as_bytes(), io::sink()).is_err());
        }
        Ok(())
    }

    #[test]
    fn independent_onset_and_delay_match_manual_stepping() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let mut m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut s = m.session(rule()?)?;
        let mut out = vec![];
        let text = b"41\t2\tintact\t42\tonset=3\n41\t2\tintact\t42\tonset=3\tgenerate=3\n41\t2\tintact\t42\tgenerate=3\tonset=3\n\t3\tintact\t4142\tonset=0\n41\t0\tintact\t42\tonset=3\n";
        replay(&vocab, &mut s, 1, &text[..], &mut out)?;
        let rows: Vec<_> = std::str::from_utf8(&out)?.lines().collect();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[1], rows[2]);
        assert_eq!(rows[3], rows[4]);
        s.reset_sequence()?;
        for _ in 0..3 {
            s.tick_without_input()?;
        }
        s.advance_token(0)?;
        for _ in 0..2 {
            s.tick_without_input()?;
        }
        s.advance_token(1)?;
        s.tick_without_input()?;
        let scores = rows[0]
            .split('\t')
            .map(str::parse)
            .collect::<Result<Vec<f32>, _>>()?;
        assert_eq!(scores[0], 14.);
        assert_eq!(scores[1..], s.observe()?.logits);
        assert_eq!(
            rows[1],
            format!(
                "14\t{}\t{}\t{}",
                s.greedy_next()?,
                s.greedy_next()?,
                s.greedy_next()?
            )
        );
        for bad in [
            "onset=",
            "onset=4294967295",
            "onset=-1",
            "onset=0\tonset=1",
            "generate=2\tgenerate=2",
        ] {
            let line = format!("41\t2\tintact\t31\t{bad}\n");
            assert!(replay(&vocab, &mut s, 0, line.as_bytes(), io::sink()).is_err());
        }
        Ok(())
    }

    #[test]
    fn intervening_tokens_and_own_outputs_survive_across_rows() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let mut m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut s = m.session(rule()?)?;
        let mut out = vec![];
        let text = concat!(
            "4142\t1\tintact\t31\tgenerate=2\tstimulus=43/2\tstimulus=4445/3\n",
            "46\t0\tintact\t32\tcarry\tonset=1\n",
            "46\t0\tintact\t32\tonset=1\n"
        );
        replay(&vocab, &mut s, 2, text.as_bytes(), &mut out)?;
        let rows = std::str::from_utf8(&out)?.lines().collect::<Vec<_>>();
        let answer = rows[0]
            .split('\t')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        assert_eq!(answer.len(), 3);
        s.reset_sequence()?;
        for i in [0, 1] {
            s.advance_token(i)?;
        }
        s.tick_without_input()?;
        s.advance_token(2)?;
        for _ in 0..2 {
            s.tick_without_input()?;
        }
        for i in [3, 4] {
            s.advance_token(i)?;
        }
        for _ in 0..3 {
            s.tick_without_input()?;
        }
        s.advance_token(6)?;
        for _ in 0..2 {
            s.tick_without_input()?;
        }
        assert_eq!((s.ticks(), answer[0]), (32, 32));
        for &id in &answer[1..] {
            assert_eq!(s.greedy_next()?, id);
        }
        for (idx, clock) in [(1, 51), (2, 11)] {
            if idx == 2 {
                s.reset_sequence()?;
            }
            s.tick_without_input()?;
            for i in [5, 7] {
                s.advance_token(i)?;
            }
            for _ in 0..2 {
                s.tick_without_input()?;
            }
            let values = rows[idx]
                .split('\t')
                .map(str::parse)
                .collect::<Result<Vec<f32>, _>>()?;
            assert_eq!(s.ticks(), clock);
            assert_eq!(values[0], clock as f32);
            assert_eq!(values[1..], s.observe()?.logits);
        }
        for invalid in [
            "41\t0\tintact\t\tcarry\n",
            "41\t0\tintact\t\n41\t0\tintact\t\tcarry\tcarry\n",
            "41\t1\tintact\t31\tstimulus=/3\n",
            "41\t1\tintact\t31\tstimulus=43\n",
            "41\t1\tintact\t31\tstimulus=44/-1\n",
            "41\t1\tintact\t31\tstimulus=44/1/1\n",
        ] {
            assert!(replay(&vocab, &mut s, 0, invalid.as_bytes(), io::sink()).is_err());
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
                input: 0,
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
