//! Word-level demo of the trained graph, without target lookup or grammar masks.
use super::{ANIMAL, LEN, VERB, corpus, heldout, regions, trace};
use nerva_token::{
    NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenModel, SplitMix64, TokenResult,
};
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
        if vocab.get(corpus::BOS).map(String::as_str) != Some("<s>")
            || vocab.get(corpus::EOS).map(String::as_str) != Some("</s>")
        {
            return Err("this demo requires the story boundary symbols".into());
        }
        Ok(Self {
            model: NeuralTokenInference::from_checkpoint(&graph)?,
            vocab,
        })
    }

    fn generate(
        &mut self,
        prompt: &[usize],
        count: usize,
        draw: Option<(f32, f32, u64)>,
    ) -> TokenResult<Vec<usize>> {
        self.model.reset_sequence()?;
        let mut session = self.model.session(trace()?)?;
        for &id in prompt {
            session.push_token(id)?;
        }
        let mut rng = draw.map(|(temp, p, seed)| (temp, p, SplitMix64::new(seed)));
        let mut output = Vec::new();
        for _ in 0..count {
            let id = match &mut rng {
                Some((temp, p, rng)) => session.sample_next(*temp, *p, rng)?,
                None => session.greedy_next()?,
            };
            output.push(id);
            if id == corpus::EOS {
                break;
            }
        }
        Ok(output)
    }
}

fn encode(vocab: &[String], prompt: &str) -> TokenResult<Vec<usize>> {
    let mut ids = vec![corpus::BOS];
    for word in prompt
        .replace('.', " . ")
        .replace('!', " ! ")
        .split_whitespace()
    {
        let id = vocab
            .iter()
            .position(|v| v == word)
            .filter(|&id| id > corpus::EOS)
            .ok_or_else(|| {
                format!("unknown story word {word:?} (case sensitive), use --vocabulary FILE")
            })?;
        ids.push(id);
    }
    Ok(ids)
}

fn text(vocab: &[String], ids: &[usize]) -> String {
    ids.iter()
        .map(|&id| vocab[id].as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn complete(path: &Path, prompt: &str, rest: &[String]) -> TokenResult<()> {
    let mut demo = Demo::open(path)?;
    let input = encode(&demo.vocab, prompt)?;
    let (limit, draw) = match rest {
        [] => (32, None),
        [n] => (n.parse()?, None),
        [n, t, p, seed] => (n.parse()?, Some((t.parse()?, p.parse()?, seed.parse()?))),
        _ => return Err("expected --complete FILE PROMPT [LIMIT [TEMPERATURE TOP_P SEED]]".into()),
    };
    let mut tokens = input;
    tokens.extend(demo.generate(&tokens, limit, draw)?);
    if tokens.last() == Some(&corpus::EOS) {
        tokens.pop();
    }
    println!(
        "{}",
        text(&demo.vocab, &tokens[1..])
            .replace(" .", ".")
            .replace(" !", "!")
    );
    Ok(())
}

pub fn vocabulary(path: &Path) -> TokenResult<()> {
    println!("{}", Demo::open(path)?.vocab[2..].join(" "));
    Ok(())
}

pub fn score(path: &Path, sample: Option<(&str, f32, u64)>) -> TokenResult<()> {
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
    for &(mode, sampling) in modes {
        for (i, row) in rows.iter().enumerate() {
            let prompt = &row[..=ANIMAL];
            let out = demo.generate(
                prompt,
                LEN - ANIMAL - 1,
                sampling.map(|(t, p)| (t, p, start.wrapping_add(i as u64))),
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
