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

fn parse_limits(reader: impl BufRead, max_merges: usize) -> TokenResult<Vec<usize>> {
    reader
        .lines()
        .map(|line| {
            let n = line?.parse::<usize>()?;
            if n > max_merges {
                return Err("prompt merge limit exceeds requested vocabulary merges".into());
            }
            Ok(n)
        })
        .collect()
}

pub(super) fn read_limits(source: &str, file: &str, max_merges: usize) -> TokenResult<Vec<usize>> {
    let dir = Path::new(source)
        .parent()
        .ok_or("training data path has no parent")?;
    parse_limits(BufReader::new(File::open(dir.join(file))?), max_merges)
}

/// Limits refer to source rows, before any sorting, shuffling or repetition.
pub(super) fn input_limits(
    count: usize,
    limits: Option<&[usize]>,
) -> TokenResult<impl Iterator<Item = usize> + '_> {
    if limits.is_some_and(|s| s.len() != count) {
        return Err("expected one prompt merge limit per training row".into());
    }
    Ok((0..count).map(move |i| limits.map_or(usize::MAX, |m| m[i])))
}

pub(super) type Prefix = Option<std::num::NonZeroUsize>;

fn parse_prefixes(reader: impl BufRead) -> TokenResult<Vec<Prefix>> {
    reader
        .lines()
        .map(|line| {
            let s = line?;
            Ok(if s == "*" { None } else { Some(s.parse()?) })
        })
        .collect()
}

pub(super) fn read_prefixes(source: &str, file: &str) -> TokenResult<Vec<Prefix>> {
    let dir = Path::new(source)
        .parent()
        .ok_or("training data path has no parent")?;
    parse_prefixes(BufReader::new(File::open(dir.join(file))?))
}

/// Apply row limits to the exact encoded target stream. A partial target
/// must neither introduce an end event nor expose its tail to local learning.
/// Vocabulary learning still uses the original (optionally selected) rows.
pub(super) fn examples<'a>(
    enc: &'a Format,
    rows: &'a [(String, String)],
    limits: Option<&'a [usize]>,
    prefixes: Option<&'a [Prefix]>,
) -> TokenResult<impl Iterator<Item = TokenResult<train::Example>> + 'a> {
    if prefixes.is_some_and(|p| p.len() != rows.len()) {
        return Err("expected one target prefix per training row".into());
    }
    Ok(rows
        .iter()
        .zip(input_limits(rows.len(), limits)?)
        .enumerate()
        .map(move |(i, ((q, a), limit))| {
            let (mut tokens, mut weights) = enc.example(q, a, limit)?;
            if let Some(prefix) = prefixes.and_then(|p| p[i]) {
                let first = weights
                    .iter()
                    .position(|&w| w != 0)
                    .ok_or("missing target")?;
                if prefix.get() > weights.len() - first {
                    return Err(
                        format!("target prefix exceeds encoded targets in row {}", i + 1).into(),
                    );
                }
                weights.truncate(first + prefix.get());
                tokens.truncate(weights.len() + 1);
            }
            Ok((tokens, weights))
        }))
}

fn documents<'a>(
    rows: &'a [(String, String)],
    subset: Option<&'a [usize]>,
) -> TokenResult<impl Iterator<Item = &'a str>> {
    let selected: Box<dyn Iterator<Item = &(String, String)> + '_> = match subset {
        Some(ids) => {
            if ids.last().is_none_or(|&i| i >= rows.len()) || ids.windows(2).any(|w| w[0] >= w[1]) {
                return Err("invalid lexicon selection for training rows".into());
            }
            Box::new(ids.iter().map(|&i| &rows[i]))
        }
        None => Box::new(rows.iter()),
    };
    Ok(selected.flat_map(|(q, a)| [q.as_str(), a.as_str()]))
}

pub(super) fn tokenizer(
    rows: &[(String, String)],
    merges: usize,
    separate: bool,
    subset: Option<&[usize]>,
) -> TokenResult<DialogTokenizer> {
    let docs = documents(rows, subset)?;
    if separate {
        DialogTokenizer::train_separate_spaces(docs, merges)
    } else {
        DialogTokenizer::train(docs, merges)
    }
}

/// Both the training path and the port audit must induce the same vocabulary.
pub(super) fn training_format(
    rows: &[(String, String)],
    merges: usize,
    separate: bool,
    subset: Option<&[usize]>,
    alphabet: Option<&str>,
) -> TokenResult<Format> {
    let Some(symbols) = alphabet else {
        return Ok(Format::Dialog(tokenizer(rows, merges, separate, subset)?));
    };
    let t = Tokenizer::from_text(symbols);
    if t.vocab_size() == 0 || t.vocab_size() != symbols.chars().count() || separate {
        return Err(
            "plain training requires a distinct alphabet and always separates spaces".into(),
        );
    }
    if merges == 0 {
        if subset.is_some() {
            return Err("a plain lexicon requires at least one requested merge".into());
        }
        return Ok(Format::Plain(t));
    }
    // Learn subwords on training text only. Never merge across a word,
    // a prompt/answer boundary, a number, whitespace or punctuation.
    let words = documents(rows, subset)?
        .flat_map(|x| x.split(|c: char| !c.is_alphabetic()))
        .filter(|s| s.chars().nth(1).is_some())
        .collect::<Vec<_>>();
    Ok(Format::Plain(Tokenizer::train_bpe(
        symbols, &words, merges,
    )?))
}

fn inventory(
    enc: &Format,
    rows: &[(String, String)],
    limits: Option<&[usize]>,
    prefixes: Option<&[Prefix]>,
    mut out: impl Write,
) -> TokenResult<()> {
    let mut counts = vec![[0usize; 2]; enc.tokenizer().vocab_size()];
    for row in examples(enc, rows, limits, prefixes)? {
        let (tokens, weights) = row?;
        counts[tokens[0]][0] += 1;
        for (&id, weight) in tokens[1..].iter().zip(weights) {
            counts[id][usize::from(weight != 0)] += 1;
        }
    }
    for (id, [q, a]) in counts.into_iter().enumerate() {
        write!(out, "{id}\t{q}\t{a}\t")?;
        let bytes = match enc {
            Format::Dialog(t) if id > DialogTokenizer::END => t.decode_bytes(&[id])?,
            Format::Dialog(_) => Vec::new(),
            Format::Plain(t) => t.decode(&[id])?.into_bytes(),
        };
        for b in bytes {
            write!(out, "{b:02x}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, merges, opts @ ..] = args else {
        return Err(
            "expected corpus PAIRS MERGES [--separate-spaces|--alphabet SYMBOLS] [--lexicon INDICES] [--prompt-merges LIMITS] [--target-prefix LENGTHS] [--encode]"
                .into(),
        );
    };
    let (mut separate, mut encode, mut lexicon) = (false, false, None);
    let mut alphabet = None;
    let mut limits = None;
    let mut prefixes = None;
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
            [a, symbols, rest @ ..] if a == "--alphabet" && alphabet.is_none() => {
                alphabet = Some(symbols.as_str());
                remaining = rest;
            }
            [a, file, rest @ ..] if a == "--prompt-merges" && limits.is_none() => {
                limits = Some(read_limits(path, file, merges.parse()?)?);
                remaining = rest;
            }
            [a, file, rest @ ..] if a == "--target-prefix" && prefixes.is_none() => {
                prefixes = Some(read_prefixes(path, file)?);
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
    let enc = training_format(
        &rows,
        merges.parse()?,
        separate,
        lexicon.as_deref(),
        alphabet,
    )?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    inventory(
        &enc,
        &rows,
        limits.as_deref(),
        prefixes.as_deref(),
        &mut out,
    )?;
    if encode {
        writeln!(out, "--")?;
        for line in io::stdin().lock().lines() {
            let text = from_hex(&line?)?;
            let ids = match &enc {
                Format::Plain(t) => t.encode(&text)?,
                Format::Dialog(t) => t.encode(&text)?,
            };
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
        inventory(&Format::Dialog(enc), &rows, None, None, &mut bytes)?;
        assert_eq!(String::from_utf8(bytes)?.lines().next(), Some("0\t3\t0\t"));
        assert!(tokenizer(&rows, 20, true, Some(&[1, 3])).is_err());
        assert!(tokenizer(&rows, 20, true, Some(&[4, 0])).is_err());
        for text in ["", "-1\n", "0\n0\n", "1\n0\n", "0\n\n1\n", "1\t2"] {
            assert!(indices(text.as_bytes()).is_err());
        }
        Ok(())
    }

    #[test]
    fn lexical_plain_inventory_has_no_hidden_events_or_merged_targets() -> TokenResult<()> {
        let rows = train::pairs("Hase Hase?\t4.\nÄrger?\t2.\n".as_bytes())?;
        let alphabet = "Hase Ärgr?24.";
        assert!(training_format(&rows, 16, false, None, Some(alphabet)).is_err());
        let alphabet = "Hase Ärg?24.";
        let enc = training_format(&rows, 16, false, Some(&[0]), Some(alphabet))?;
        let t = enc.tokenizer();
        assert_eq!(t.vocab_size(), alphabet.chars().count() + 3);
        assert_eq!(t.encode("Hase Hase?")?.len(), 4);
        assert_eq!(t.encode("Ärger?")?.len(), 6);
        assert_eq!(t.decode(&t.encode("Ärger? Hase")?)?, "Ärger? Hase");
        assert_eq!(
            enc.example("Hase Hase?", "4.", usize::MAX)?.1,
            [0, 0, 0, 1, 1]
        );
        let mut bytes = Vec::new();
        inventory(&enc, &rows, None, None, &mut bytes)?;
        let text = String::from_utf8(bytes)?;
        assert!(text.starts_with("0\t0\t0\t48\n1\t0\t0\t61\n"));
        assert!(text.contains("\t2\t0\t48617365\n"));
        assert!(text.contains("\t0\t2\t2e\n"));
        assert!(training_format(&rows, 16, true, None, Some(alphabet)).is_err());
        assert!(training_format(&rows, 0, false, Some(&[0]), Some(alphabet)).is_err());
        Ok(())
    }

    #[test]
    fn limits_expose_components_and_preserve_every_target() -> TokenResult<()> {
        let rows = train::pairs("Hase\tHase\nHase\tHase\n".as_bytes())?;
        let enc = training_format(&rows, 3, false, None, Some("Hase"))?;
        let limits = parse_limits("0\n3\n".as_bytes(), 3)?;
        let mut bytes = Vec::new();
        inventory(&enc, &rows, Some(&limits), None, &mut bytes)?;
        let text = String::from_utf8(bytes)?;
        assert!(text.starts_with("0\t1\t0\t48\n1\t1\t0\t61\n"));
        assert!(text.contains("\t1\t2\t48617365\n"));
        for bad in ["-1", "4", "\n", "0\n2 1", "x"] {
            assert!(parse_limits(bad.as_bytes(), 3).is_err());
        }
        for bad in [&[][..], &[0], &[1, 2, 3]] {
            assert!(inventory(&enc, &rows, Some(bad), None, io::sink()).is_err());
        }
        Ok(())
    }

    #[test]
    fn partial_targets_never_append_end_or_change_the_vocabulary() -> TokenResult<()> {
        let rows = train::pairs("A\txy\nA\txy\nA\txy\n".as_bytes())?;
        let enc = training_format(&rows, 0, true, None, None)?;
        let p = parse_prefixes("1\n2\n*\n".as_bytes())?;
        let data = examples(&enc, &rows, None, Some(&p))?.collect::<TokenResult<Vec<_>>>()?;
        assert_eq!(data[0], (vec![67, 0, 122], vec![0, 1]));
        assert_eq!(data[1], (vec![67, 0, 122, 123], vec![0, 1, 1]));
        assert_eq!(data[2], (vec![67, 0, 122, 123, 1], vec![0, 1, 1, 1]));
        let mut bytes = Vec::new();
        inventory(&enc, &rows, None, Some(&p), &mut bytes)?;
        let s = String::from_utf8(bytes)?;
        assert!(s.starts_with("0\t3\t0\t\n1\t0\t1\t\n"));
        assert!(s.contains("122\t0\t3\t78\n123\t0\t2\t79\n"));
        for bad in [
            "0",
            "-1",
            "1.5",
            "",
            "1\n1",
            "1\n4\n*",
            "2\n2\n2\n2",
            "* \n*\n*",
        ] {
            if let Ok(v) = parse_prefixes(bad.as_bytes()) {
                assert!(inventory(&enc, &rows, None, Some(&v), io::sink()).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn prefix_units_are_encoded_tokens_even_with_variable_inputs() -> TokenResult<()> {
        let rows = train::pairs("Wort\tWort!\nWort\tWort!\n".as_bytes())?;
        let enc = training_format(&rows, 3, false, None, Some("Wort!"))?;
        let p = parse_prefixes("1\n*\n".as_bytes())?;
        let data =
            examples(&enc, &rows, Some(&[0, 3]), Some(&p))?.collect::<TokenResult<Vec<_>>>()?;
        assert_eq!(data[0], (vec![0, 1, 2, 3, 7], vec![0, 0, 0, 1]));
        assert_eq!(data[1], (vec![7, 7, 4], vec![1, 1]));
        Ok(())
    }

    #[test]
    fn coverage_separates_inputs_targets_events_and_byte_fallback() -> TokenResult<()> {
        let rows = train::pairs("Aä\\t\tAA\\n\nä\tb\n".as_bytes())?;
        let enc = tokenizer(&rows, 0, true, None)?;
        let mut bytes = Vec::new();
        inventory(&Format::Dialog(enc), &rows, None, None, &mut bytes)?;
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
