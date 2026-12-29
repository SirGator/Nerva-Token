//! Training coverage of the direct ports. No network or generation is involved.
use super::*;

pub(super) fn tokenizer(
    rows: &[(String, String)],
    merges: usize,
    separate: bool,
) -> TokenResult<DialogTokenizer> {
    let docs = rows.iter().flat_map(|(q, a)| [q.as_str(), a.as_str()]);
    if separate {
        DialogTokenizer::train_separate_spaces(docs, merges)
    } else {
        DialogTokenizer::train(docs, merges)
    }
}

fn inventory(
    enc: &DialogTokenizer,
    rows: &[(String, String)],
    mut out: impl Write,
) -> TokenResult<()> {
    let mut counts = vec![[0usize; 2]; enc.tokenizer().vocab_size()];
    for (q, a) in rows {
        let (tokens, weights) = enc.example(q, a)?;
        counts[tokens[0]][0] += 1;
        for (&id, weight) in tokens[1..].iter().zip(weights) {
            counts[id][usize::from(weight != 0)] += 1;
        }
    }
    for (id, [q, a]) in counts.into_iter().enumerate() {
        write!(out, "{id}\t{q}\t{a}\t")?;
        if id > DialogTokenizer::END {
            for b in enc.decode_bytes(&[id])? {
                write!(out, "{b:02x}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, merges, opts @ ..] = args else {
        return Err("expected corpus PAIRS MERGES [--separate-spaces] [--encode]".into());
    };
    let (separate, encode) = match opts {
        [] => (false, false),
        [a] if a == "--separate-spaces" => (true, false),
        [a] if a == "--encode" => (false, true),
        [a, b] if a == "--separate-spaces" && b == "--encode" => (true, true),
        _ => return Err("unexpected corpus flags".into()),
    };
    let rows = train::pairs(BufReader::new(File::open(path)?))?;
    let enc = tokenizer(&rows, merges.parse()?, separate)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    inventory(&enc, &rows, &mut out)?;
    if encode {
        writeln!(out, "--")?;
        for line in io::stdin().lock().lines() {
            let ids = enc.encode(&from_hex(&line?)?)?;
            for (i, id) in ids.iter().enumerate() {
                if i > 0 {
                    write!(out, ",")?;
                }
                write!(out, "{id}")?;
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
    #[test]
    fn coverage_separates_inputs_targets_events_and_byte_fallback() -> TokenResult<()> {
        let rows = train::pairs("Aä\\t\tAA\\n\nä\tb\n".as_bytes())?;
        let enc = tokenizer(&rows, 0, true)?;
        let mut bytes = Vec::new();
        inventory(&enc, &rows, &mut bytes)?;
        let data = String::from_utf8(bytes)?;
        let lines = data.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 258);
        assert_eq!(lines[0], "0\t2\t0\t");
        assert_eq!(lines[1], "1\t0\t2\t");
        assert_eq!(lines[67], "67\t1\t2\t41");
        assert_eq!(lines[100], "100\t0\t1\t62");
        assert_eq!(lines[12], "12\t0\t1\t0a");
        assert_eq!(lines[11], "11\t1\t0\t09");
        assert_eq!(lines[197], "197\t2\t0\tc3");
        assert_eq!(lines[166], "166\t2\t0\ta4");
        Ok(())
    }
}
