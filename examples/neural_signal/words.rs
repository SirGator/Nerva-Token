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
