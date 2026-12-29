//! Diagnostic counterfactuals on two aligned branches of one CPU stream.
//! Mask bits: inputs, internal cells, outputs, and all residual state.
//! Zero picks the first branch throughout, 15 the second. These branches
//! exist only during the probe and never participate in text generation.

use super::*;
use nerva_token::EventStream;

pub(super) fn run(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
) -> TokenResult<()> {
    measure(
        format,
        model,
        trace,
        io::stdin().lock(),
        io::BufWriter::new(io::stdout().lock()),
    )
}

fn encode(format: &Format, a: &str, b: &str, tail: &str) -> TokenResult<[Vec<usize>; 3]> {
    let ids = |text: &str| match format {
        Format::Plain(t) => t.encode(text),
        Format::Dialog(t) => t.encode(text),
    };
    let [x, y, mut rest] = [ids(a)?, ids(b)?, ids(tail)?];
    if x.is_empty() || x.len() != y.len() {
        return Err("branches need equal positive numbers of tokens".into());
    }
    for (prefix, part) in [(a, &x), (b, &y)] {
        let full = ids(&format!("{prefix}{tail}"))?;
        if !full.iter().eq(part.iter().chain(&rest)) {
            return Err("transfer would change tokenization at the intervention".into());
        }
    }
    if matches!(format, Format::Dialog(_)) {
        rest.push(DialogTokenizer::ANSWER);
    }
    Ok([x, y, rest])
}

fn play(lane: &mut EventStream<'_>, ids: &[usize], period: u32) -> TokenResult<()> {
    for &id in ids {
        for _ in 0..period {
            lane.tick(Some(id))?;
        }
    }
    Ok(())
}

fn measure(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let groups = separation::port_groups(model)?;
    let period = model.ticks_per_token();
    let mut lane = model.tick_stream(trace)?;
    let mut selected = vec![false; groups.len()];
    for line in src.lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        let [a, b, tail, wait] = fields.as_slice() else {
            return Err("expected two hex prefixes, hex continuation and final wait".into());
        };
        let pause = wait.parse::<u32>()?;
        let [left, right, suffix] = encode(format, &from_hex(a)?, &from_hex(b)?, &from_hex(tail)?)?;
        lane.reset_sequence()?;
        let start = lane.point()?;
        play(&mut lane, &left, period)?;
        let x = lane.point()?;
        lane.restore_point(&start)?;
        play(&mut lane, &right, period)?;
        let y = lane.point()?;
        for mask in 0u8..16 {
            // The residual branch determines the edge state, release history
            // and any pending pulses. Start from it anew for every subset.
            let (base, donor) = if mask & 8 == 0 { (&x, &y) } else { (&y, &x) };
            lane.restore_point(base)?;
            if mask != 0 && mask != 15 {
                for (take, &k) in selected.iter_mut().zip(&groups) {
                    *take = (mask & (1 << k) != 0) != (mask & 8 != 0);
                }
                let mut hybrid = lane.point()?;
                hybrid.copy_cells_from(donor, &selected)?;
                lane.restore_point(&hybrid)?;
            }
            play(&mut lane, &suffix, period)?;
            for _ in 0..pause {
                lane.tick(None)?;
            }
            let z = lane.observe()?.logits;
            if z.iter().any(|v| !v.is_finite()) {
                return Err("non-finite intervention result".into());
            }
            write!(out, "{}\t{mask}", lane.ticks())?;
            for x in z {
                write!(out, "\t{x}")?;
            }
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::NeuralTokenModel;
    #[test]
    fn endpoints_match_generation_and_complements_match_reverse() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let mut out = vec![];
        measure(
            &vocab,
            &mut f,
            rule()?,
            &b"4142\t4241\t31\t2\n4241\t4142\t31\t2\n4142\t4142\t31\t2\n4142\t4241\t\t0\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|s| {
                s.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 64);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[0], if i < 48 { 14. } else { 8. });
            assert_eq!(row[1], (i % 16) as f32);
        }
        for i in 0..16 {
            assert_eq!(rows[i][2..], rows[31 - i][2..]);
            assert_eq!(rows[i + 32][2..], rows[0][2..]);
            // Reading immediately depends only on the chosen output cells.
            let j = if i & 4 != 0 { 63 } else { 48 };
            assert_eq!(rows[i + 48][2..], rows[j][2..]);
        }
        let mut session = f.session(rule()?)?;
        for (mask, ids) in [(0, [0, 1, 6]), (15, [1, 0, 6])] {
            session.reset_sequence()?;
            for id in ids {
                session.advance_token(id)?;
            }
            session.tick_without_input()?;
            session.tick_without_input()?;
            assert_eq!(session.observe()?.logits, rows[mask][2..]);
        }
        assert_ne!(rows[0][2..], rows[15][2..]);
        Ok(())
    }

    #[test]
    fn reject_changed_subwords_and_check_dialog_marker() -> TokenResult<()> {
        let plain = Format::Plain(Tokenizer::train_bpe("AB", &["AB", "AB"], 1)?);
        assert!(encode(&plain, "A", "B", "B").is_err());
        assert!(encode(&plain, "", "", "AB").is_err());
        assert!(encode(&plain, "AA", "B", "").is_err());
        let dialog = Format::Dialog(DialogTokenizer::train_separate_spaces(["A", "B"], 0)?);
        let [x, y, t] = encode(&dialog, "A", "B", "!")?;
        assert_eq!(x, [67]);
        assert_eq!(y, [68]);
        assert_eq!(t, [35, DialogTokenizer::ANSWER]);
        Ok(())
    }
}
