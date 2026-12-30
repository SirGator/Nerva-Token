//! Interactive transport for a single frozen graph. No input history is retained here.
use super::{Delays, Format, NeuralTokenSession, Reply, TokenResult};
use std::io::{BufRead, Write};

fn display(mut out: impl Write, reply: &Reply) -> std::io::Result<()> {
    for ch in String::from_utf8_lossy(&reply.bytes).chars() {
        if ch.is_control() && !matches!(ch, '\n' | '\t') {
            write!(out, "{}", ch.escape_default())?;
        } else {
            write!(out, "{ch}")?;
        }
    }
    writeln!(out)?;
    out.flush()
}

pub(super) fn run(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    delays: Delays,
    limit: usize,
    src: impl BufRead,
    mut out: impl Write,
    mut diagnostics: impl Write,
) -> TokenResult<()> {
    if limit == 0 {
        return Err("chat requires a positive token limit".into());
    }
    let dialogue = matches!(format, Format::Dialog(_));
    if delays.prompt != 0 && !dialogue {
        return Err("a pre-event pause requires a dialogue model".into());
    }
    stream.reset_sequence()?;
    for line in src.lines() {
        let prompt = line?;
        if prompt.is_empty() {
            stream.reset_sequence()?;
            continue;
        }
        let reply = format.continue_timed(stream, &prompt, limit, delays)?;
        if reply.reason == "unsupported" {
            writeln!(diagnostics, "unsupported character, input skipped")?;
            continue;
        }
        display(&mut out, &reply)?;
        if reply.reason == "invalid" || (dialogue && reply.reason == "length") {
            writeln!(diagnostics, "finish={}", reply.reason)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DialogTokenizer, Tokenizer, batch, rule};
    use nerva_token::NeuralTokenModel;

    #[test]
    fn chat_preserves_graph_state_like_the_measured_dialogues() -> TokenResult<()> {
        for (vocab, n, pre) in [
            (Tokenizer::from_text("ABC12.?ß"), 8, 0),
            (
                DialogTokenizer::train(["ABC 12?"], 0)?.tokenizer().clone(),
                258,
                2,
            ),
        ] {
            let f = Format::for_inference("chat", vocab)?;
            assert_eq!(matches!(&f, Format::Dialog(_)), pre > 0);
            let mut model = NeuralTokenModel::from_size(2 * n + 32, n, 17, Default::default())?;
            let mut stream = model.session(rule()?)?;
            let delays = Delays {
                input: 0,
                prompt: pre,
                response: 1,
                output: 2,
            };
            let mut shown = vec![];
            let mut notes = vec![];
            let source = if pre == 0 {
                "AB\n€\nCA\n"
            } else {
                "AB\nCA\n"
            };
            run(
                &f,
                &mut stream,
                delays,
                3,
                source.as_bytes(),
                &mut shown,
                &mut notes,
            )?;
            let ticks = stream.ticks();
            let logits = stream.observe()?.logits.to_vec();
            batch(
                &f,
                &mut stream,
                delays,
                Some(0),
                b"3\t4142\n3\t4341\n".as_slice(),
                Vec::new(),
            )?;
            assert_eq!(ticks, stream.ticks());
            assert_eq!(logits, stream.observe()?.logits);
            let mut expected = vec![];
            display(
                &mut expected,
                &f.generate_timed(&mut stream, "AB", 3, delays)?,
            )?;
            display(
                &mut expected,
                &f.continue_timed(&mut stream, "CA", 3, delays)?,
            )?;
            assert_eq!(shown, expected);
            if pre == 0 {
                assert_eq!(notes, b"unsupported character, input skipped\n");
            }
            run(
                &f,
                &mut stream,
                delays,
                3,
                b"AB\n\nCA\n".as_slice(),
                Vec::new(),
                Vec::new(),
            )?;
            let restart = stream.observe()?.logits.to_vec();
            f.generate_timed(&mut stream, "CA", 3, delays)?;
            assert_eq!(restart, stream.observe()?.logits);
            assert!(
                run(
                    &f,
                    &mut stream,
                    delays,
                    0,
                    "".as_bytes(),
                    Vec::new(),
                    Vec::new()
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn terminal_escapes_control_bytes_without_altering_replies() -> TokenResult<()> {
        let reply = Reply {
            reason: "invalid",
            prefix: 1,
            ids: vec![],
            bytes: b"\x1b[2J\xff\n\t".to_vec(),
        };
        let mut out = vec![];
        display(&mut out, &reply)?;
        assert_eq!(String::from_utf8(out)?, "\\u{1b}[2J\u{fffd}\n\t\n");
        assert_eq!(reply.bytes, b"\x1b[2J\xff\n\t");
        Ok(())
    }
}
