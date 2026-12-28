//! Word-level demo of the trained graph, without target lookup or grammar masks.
use super::generate::{Backend, generate, sampling};
use super::{ANIMAL, LEN, VERB, corpus, heldout, regions, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenModel, TokenResult};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub fn save(path: &Path, model: &NeuralTokenModel, vocabulary: &[String]) -> TokenResult<()> {
    let graph = model.inference_checkpoint()?;
    graph.write_with_vocabulary(vocabulary, BufWriter::new(File::create_new(path)?))
}

struct Demo {
    model: NeuralTokenInference,
    vocab: Vec<String>,
}

impl Demo {
    fn open(path: &Path) -> TokenResult<Self> {
        let (graph, vocab) =
            NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(path)?))?;
        has_boundaries(&vocab)?;
        Ok(Self {
            model: NeuralTokenInference::from_checkpoint(&graph)?,
            vocab,
        })
    }
}

/// The original story graphs reserve two ports. Direct word graphs can
/// instead start at their first stimulus with every port available to words.
fn has_boundaries(vocab: &[String]) -> TokenResult<bool> {
    if vocab.get(corpus::BOS).map(String::as_str) == Some("<s>")
        && vocab.get(corpus::EOS).map(String::as_str) == Some("</s>")
    {
        return Ok(true);
    }
    if vocab.iter().any(|w| matches!(w.as_str(), "<s>" | "</s>")) {
        return Err("invalid or incomplete story boundary symbols".into());
    }
    Ok(false)
}

fn encode(vocab: &[String], prompt: &str) -> TokenResult<Vec<usize>> {
    let boundaries = has_boundaries(vocab)?;
    let mut ids = Vec::new();
    if boundaries {
        ids.push(corpus::BOS);
    }
    for word in prompt
        .replace('.', " . ")
        .replace('!', " ! ")
        .split_whitespace()
    {
        let id = vocab
            .iter()
            .position(|v| v == word)
            .filter(|&id| !boundaries || id > corpus::EOS)
            .ok_or_else(|| {
                format!("unknown word {word:?} (case sensitive), use --vocabulary FILE")
            })?;
        ids.push(id);
    }
    if ids.is_empty() {
        return Err("a word graph without a start symbol needs a nonempty prompt".into());
    }
    Ok(ids)
}

pub(super) fn text(vocab: &[String], ids: &[usize]) -> String {
    ids.iter()
        .map(|&id| vocab[id].as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn complete(backend: &Backend, path: &Path, prompt: &str, rest: &[String]) -> TokenResult<()> {
    let mut demo = Demo::open(path)?;
    let input = encode(&demo.vocab, prompt)?;
    let (limit, draw) = match rest {
        [] => (32, None),
        [n, options @ ..] => (n.parse()?, sampling(options)?),
    };
    let boundaries = has_boundaries(&demo.vocab)?;
    let mut tokens = input;
    let mut session = backend.session(&mut demo.model, trace()?)?;
    tokens.extend(generate(
        &mut session,
        &tokens,
        limit,
        draw,
        boundaries.then_some(corpus::EOS),
    )?);
    if boundaries && tokens.last() == Some(&corpus::EOS) {
        tokens.pop();
    }
    println!(
        "{}",
        text(&demo.vocab, &tokens[usize::from(boundaries)..])
            .replace(" .", ".")
            .replace(" !", "!")
    );
    Ok(())
}

pub fn vocabulary(path: &Path) -> TokenResult<()> {
    let vocab = Demo::open(path)?.vocab;
    let first = if has_boundaries(&vocab)? { 2 } else { 0 };
    println!("{}", vocab[first..].join(" "));
    Ok(())
}

pub fn score(backend: &Backend, path: &Path, sample: Option<(&str, f32, u64)>) -> TokenResult<()> {
    let mut demo = Demo::open(path)?;
    let data = heldout::stories(1024);
    if demo.vocab != data.vocab {
        return Err("unexpected story port order".into());
    }
    println!("mode\trow\tprompt\tcontinuation\tverb\tvalid");
    let defaults = [
        ("greedy", None),
        ("native", Some((1., 1.))),
        ("p95", Some((1., 0.95))),
        ("p90", Some((1., 0.90))),
        ("p80", Some((1., 0.80))),
        ("cold", Some((0.7, 1.))),
    ];
    let custom;
    let (modes, rows, start) = match sample {
        Some((split, p, start)) => {
            let rows = match split {
                "validation" => &data.validation,
                "test" => &data.test,
                _ => return Err("unknown story split".into()),
            };
            custom = [("draw", Some((1., p)))];
            (&custom[..], rows, start)
        }
        None => (&defaults[..], &data.test, 13900),
    };
    let mut session = backend.session(&mut demo.model, trace()?)?;
    for &(mode, sampling) in modes {
        for (i, row) in rows.iter().enumerate() {
            let prompt = &row[..=ANIMAL];
            let out = generate(
                &mut session,
                prompt,
                LEN - ANIMAL - 1,
                sampling.map(|(t, p)| (t, p, start.wrapping_add(i as u64))),
                Some(corpus::EOS),
            )?;
            let verb = out.get(VERB - ANIMAL - 1) == Some(&row[VERB]);
            let valid = regions::valid(&out, row, &demo.vocab);
            println!(
                "{mode}\t{i}\t{}\t{}\t{}\t{}",
                text(&demo.vocab, prompt),
                text(&demo.vocab, &out),
                u8::from(verb),
                u8::from(valid)
            );
        }
    }
    Ok(())
}

#[test]
fn prompts_keep_token_identity_and_unknown_words_fail() -> TokenResult<()> {
    let data = corpus::build(0, 0, 8);
    for row in &data.test {
        let plain = text(&data.vocab, &row[1..=ANIMAL]).replace(" .", ".");
        assert_eq!(encode(&data.vocab, &plain)?, row[..=ANIMAL]);
    }
    assert!(encode(&data.vocab, "</s>").is_err());
    assert!(encode(&data.vocab, "Dinosaurier").is_err());
    assert_eq!(encode(&data.vocab, "")?, [corpus::BOS]);
    Ok(())
}

#[test]
fn words_without_story_boundaries_use_the_first_two_ports() -> TokenResult<()> {
    let words = ["Hunde", "Katzen", "."].map(str::to_owned);
    assert_eq!(encode(&words, "Hunde Katzen.")?, [0, 1, 2]);
    assert!(encode(&words, " ").is_err());
    assert!(encode(&words, "Mäuse").is_err());
    for corrupt in [["<s>", "Wort"], ["Wort", "</s>"], ["</s>", "<s>"]] {
        assert!(encode(&corrupt.map(str::to_owned), "Wort").is_err());
    }
    Ok(())
}

/// A line is an input event, never a sequence reset. The host retains only
/// the current prompt and continuation. Graphs with story delimiters use
/// their original independent-story driver.
pub fn stream(backend: &Backend, args: &[String]) -> TokenResult<()> {
    let [path, profile, count, opts @ ..] = args else {
        return Err(
            "expected --stream-words FILE reference|damped|signed COUNT [--gap TICKS] [--logits]"
                .into(),
        );
    };
    let rule = match profile.as_str() {
        "reference" => trace()?,
        "damped" => super::damped_trace()?,
        "signed" => super::signed_trace()?,
        _ => return Err("unknown local writing profile".into()),
    };
    let (gap, log) = stream_options(opts)?;
    let count = count.parse::<usize>()?;
    let mut demo = Demo::open(path.as_ref())?;
    if has_boundaries(&demo.vocab)? || count == 0 {
        return Err("continuous mode requires direct words without <s>, </s> and COUNT > 0".into());
    }
    let mut session = backend.session(&mut demo.model, rule)?;
    lines(
        &mut session,
        &demo.vocab,
        count,
        gap,
        log,
        std::io::stdin().lock(),
        std::io::stdout().lock(),
    )
}

fn stream_options(opts: &[String]) -> TokenResult<(u32, bool)> {
    let (log, rest) = match opts {
        [rest @ .., flag] if flag == "--logits" => (true, rest),
        _ => (false, opts),
    };
    match rest {
        [] => Ok((0, log)),
        [flag, ticks] if flag == "--gap" => Ok((ticks.parse()?, log)),
        _ => Err("expected [--gap TICKS] [--logits]".into()),
    }
}

fn lines(
    session: &mut nerva_token::NeuralTokenSession<'_>,
    vocab: &[String],
    count: usize,
    gap: u32,
    log: bool,
    input: impl std::io::BufRead,
    mut output: impl std::io::Write,
) -> TokenResult<()> {
    if log {
        writeln!(output, "line\tposition\tticks\ttoken\tlogits")?;
    }
    for (n, line) in input.lines().enumerate() {
        let prompt = line?;
        let ids = encode(vocab, &prompt)?;
        // Quiet physical ticks only between input events of the same
        // prompt. Keep generated words and consecutive lines adjacent.
        for (index, id) in ids.into_iter().enumerate() {
            if index != 0 {
                for _ in 0..gap {
                    session.tick_without_input()?;
                }
            }
            session.advance_token(id)?;
        }
        let mut generated = Vec::new();
        for pos in 0..count {
            let z = if log {
                Some(session.observe()?.logits)
            } else {
                None
            };
            let token = session.greedy_next()?;
            if let Some(logits) = z {
                let scores = logits
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                writeln!(output, "{n}\t{pos}\t{}\t{token}\t{scores}", session.ticks())?;
            } else {
                generated.push(token);
            }
        }
        if !log {
            writeln!(
                output,
                "{}",
                text(vocab, &generated)
                    .replace(" .", ".")
                    .replace(" !", "!")
            )?;
        }
        output.flush()?;
    }
    Ok(())
}

#[test]
fn continuous_word_lines_keep_the_feedback_and_clock() -> TokenResult<()> {
    let vocab = ["rot", "blau", "gleich", "anders", "."].map(str::to_owned);
    let mut cpu = NeuralTokenModel::from_size(64, vocab.len(), 8, Default::default())?;
    let mut serial = NeuralTokenModel::from_size(64, vocab.len(), 8, Default::default())?;
    let step = u64::from(cpu.ticks_per_token());
    let mut a = cpu.session(super::damped_trace()?)?;
    let mut b = serial.session(super::damped_trace()?)?;
    let mut output = vec![];
    lines(
        &mut a,
        &vocab,
        2,
        0,
        true,
        "rot gleich\nblau anders\n".as_bytes(),
        &mut output,
    )?;
    let table = std::str::from_utf8(&output)?;
    let mut rows = table.lines().skip(1);
    for ids in [[0, 2], [1, 3]] {
        for id in ids {
            b.advance_token(id)?;
        }
        for _ in 0..2 {
            let expected = b.observe()?.logits;
            let response = b.greedy_next()?;
            let cols: Vec<_> = rows.next().unwrap().split('\t').collect();
            assert_eq!(cols[2].parse::<u64>()?, b.ticks());
            assert_eq!(cols[3].parse::<usize>()?, response);
            assert_eq!(
                cols[4]
                    .split(',')
                    .map(str::parse::<f32>)
                    .collect::<Result<Vec<_>, _>>()?,
                expected
            );
        }
    }
    assert!(rows.next().is_none());
    assert_eq!(a.ticks(), 8 * step);
    assert_eq!(a.observe()?.logits, b.observe()?.logits);
    assert!(
        lines(
            &mut a,
            &vocab,
            2,
            3,
            false,
            "blau unbekannt\n".as_bytes(),
            &mut output
        )
        .is_err()
    );
    assert_eq!(a.ticks(), b.ticks());
    lines(
        &mut a,
        &vocab,
        2,
        3,
        false,
        "rot gleich\nblau\n".as_bytes(),
        &mut output,
    )?;
    b.advance_token(0)?;
    for _ in 0..3 {
        b.tick_without_input()?;
    }
    b.advance_token(2)?;
    for _ in 0..2 {
        b.greedy_next()?;
    }
    b.advance_token(1)?;
    for _ in 0..2 {
        b.greedy_next()?;
    }
    assert_eq!(a.ticks(), 15 * step + 3);
    assert_eq!(a.ticks(), b.ticks());
    assert_eq!(a.observe()?.logits, b.observe()?.logits);
    Ok(())
}

#[test]
fn command_options_preserve_default_timing_and_reject_invalid_delays() -> TokenResult<()> {
    let parse =
        |s: &str| stream_options(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    assert_eq!(parse("")?, (0, false));
    assert_eq!(parse("--logits")?, (0, true));
    assert_eq!(parse("--gap 2")?, (2, false));
    assert_eq!(parse("--gap 4 --logits")?, (4, true));
    for opts in [
        "--gap",
        "--gap -1",
        "--gap 0.1",
        "--logits --logits",
        "--gap 2 xyz",
    ] {
        assert!(parse(opts).is_err());
    }
    Ok(())
}
