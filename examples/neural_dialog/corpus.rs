//! Training coverage of the direct ports. No network or generation is involved.
use super::*;

// Use a common subset of the training rows for the vocabulary. Indices
// cannot introduce text from another source or alter the training schedule.
fn indices(reader: impl BufRead) -> TokenResult<Vec<usize>> {
    let mut ids = Vec::new();
    for line in reader.lines() {
        let n = line?.parse::<usize>()?;
        if ids.last().is_some_and(|&last| n <= last) {
            return Err("lexicon requires strictly increasing row indices".into());
        }
        ids.push(n);
    }
    if ids.is_empty() {
        return Err("empty vocabulary selection".into());
    }
    Ok(ids)
}

pub(super) fn selection(source: &str, file: &str) -> TokenResult<Vec<usize>> {
    let base = Path::new(source)
        .parent()
        .ok_or("training data path has no parent")?;
    indices(BufReader::new(File::open(base.join(file))?))
}

pub(super) fn tokenizer(
    rows: &[(String, String)],
    merges: usize,
    separate: bool,
    subset: Option<&[usize]>,
) -> TokenResult<DialogTokenizer> {
    let selected: Box<dyn Iterator<Item = &(String, String)> + '_> = match subset {
        Some(ids) => {
            if ids.last().is_none_or(|&i| i >= rows.len()) || ids.windows(2).any(|w| w[0] >= w[1]) {
                return Err("invalid lexicon selection for training rows".into());
            }
            Box::new(ids.iter().map(|&i| &rows[i]))
        }
        None => Box::new(rows.iter()),
    };
    let docs = selected.flat_map(|(q, a)| [q.as_str(), a.as_str()]);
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
        return Err(
            "expected corpus PAIRS MERGES [--separate-spaces] [--lexicon INDICES] [--encode]"
                .into(),
        );
    };
    let (mut separate, mut encode, mut lexicon) = (false, false, None);
    let mut remaining = opts;
    while !remaining.is_empty() {
        match remaining {
            [a, rest @ ..] if a == "--separate-spaces" && !separate => {
                separate = true;
                remaining = rest;
            }
            [a, rest @ ..] if a == "--encode" && !encode => {
                encode = true;
                remaining = rest;
            }
            [a, file, rest @ ..] if a == "--lexicon" && lexicon.is_none() => {
                lexicon = Some(selection(path, file)?);
                remaining = rest;
            }
            _ => return Err("unknown, incomplete or duplicate corpus option".into()),
        }
    }
    let rows = train::pairs(BufReader::new(File::open(path)?))?;
    let enc = tokenizer(&rows, merges.parse()?, separate, lexicon.as_deref())?;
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
    fn select_only_training_words_for_merges_without_filtering_examples() -> TokenResult<()> {
        let rows = train::pairs("Dach\tTee\nWeg\tXYXY\nDach\tTee\n".as_bytes())?;
        let ids = indices("0\n2\n".as_bytes())?;
        let enc = tokenizer(&rows, 20, true, Some(&ids))?;
        assert_eq!(
            enc,
            tokenizer(&[rows[0].clone(), rows[2].clone()], 20, true, None)?
        );
        assert_ne!(enc, tokenizer(&rows, 20, true, None)?);
        assert_eq!(enc.encode("XYXY")?.len(), 4);
        assert_eq!(enc.encode("Dach")?.len(), 1);
        let mut bytes = Vec::new();
        inventory(&enc, &rows, &mut bytes)?;
        assert_eq!(String::from_utf8(bytes)?.lines().next(), Some("0\t3\t0\t"));
        assert!(tokenizer(&rows, 20, true, Some(&[1, 3])).is_err());
        assert!(tokenizer(&rows, 20, true, Some(&[4, 0])).is_err());
        for text in ["", "-1\n", "0\n0\n", "1\n0\n", "0\n\n1\n", "1\t2"] {
            assert!(indices(text.as_bytes()).is_err());
        }
        Ok(())
    }

    #[test]
    fn coverage_separates_inputs_targets_events_and_byte_fallback() -> TokenResult<()> {
        let rows = train::pairs("Aä\\t\tAA\\n\nä\tb\n".as_bytes())?;
        let enc = tokenizer(&rows, 0, true, None)?;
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
