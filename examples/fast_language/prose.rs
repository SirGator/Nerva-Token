//! H101. Separate works for training, validation and test; no held-out BPE fit.
use crate::corpus::{Corpus, LEN};
use nerva_token::{TokenResult, Tokenizer};
use std::collections::BTreeSet;
use std::path::Path;

const ALPHABET: &str = " abcdefghijklmnopqrstuvwxyz.,!?:;'-";
const OFFSET: usize = 8192;
const FIT: usize = 8192;
const VOCAB: usize = 135;

fn normalize(raw: &str) -> TokenResult<String> {
    let (_, body) = raw
        .split_once("*** START OF THE PROJECT GUTENBERG EBOOK ")
        .and_then(|(_, s)| s.split_once('\n'))
        .ok_or("missing book start")?;
    let (body, _) = body
        .split_once("*** END OF THE PROJECT GUTENBERG EBOOK ")
        .ok_or("missing book end")?;
    let mut text = String::new();
    for c in body.chars() {
        let c = match c {
            '’' | '‘' => '\'',
            c => c.to_ascii_lowercase(),
        };
        if c != ' ' && ALPHABET.contains(c) {
            text.push(c);
        } else if !text.is_empty() && !text.ends_with(' ') {
            text.push(' ');
        }
    }
    Ok(text)
}

fn source(dir: &Path, id: u32) -> TokenResult<String> {
    let text = normalize(&std::fs::read_to_string(dir.join(format!("pg{id}.raw")))?)?;
    text.get(OFFSET..OFFSET + 32768)
        .map(str::to_owned)
        .ok_or_else(|| "short book".into())
}

pub fn books(dir: &Path) -> TokenResult<Corpus> {
    let train = source(dir, 11)?;
    let tok = Tokenizer::train_bpe(ALPHABET, &[&train[..FIT]], VOCAB - ALPHABET.len())?;
    if tok.vocab_size() != VOCAB {
        return Err("wrong BPE vocabulary size".into());
    }
    let mut seen = BTreeSet::new();
    let mut rows = |source: &str, count: usize| -> TokenResult<Vec<Vec<usize>>> {
        let ids = tok.encode(source)?;
        let ids = ids.get(..count * LEN).ok_or("insufficient tokens")?;
        if count == 256 && !tok.decode(ids)?.starts_with(&train[..FIT]) {
            return Err("BPE fit extends beyond the training split".into());
        }
        let mut result = Vec::new();
        for row in ids.as_chunks::<LEN>().0 {
            if !seen.insert(tok.decode(row)?) {
                return Err("duplicate prose passage".into());
            }
            result.push(row.to_vec());
        }
        Ok(result)
    };
    Ok(Corpus {
        vocab: (0..VOCAB)
            .map(|id| tok.decode(&[id]))
            .collect::<TokenResult<_>>()?,
        train: rows(&train, 256)?,
        validation: rows(&source(dir, 12)?, 64)?,
        test: rows(&source(dir, 55)?, 64)?,
    })
}

#[test]
fn normalization_uses_only_the_book_body() -> TokenResult<()> {
    let book = "ignore *** START OF THE PROJECT GUTENBERG EBOOK A ***\n\nBOOK’S \t 12 page.\n*** END OF THE PROJECT GUTENBERG EBOOK A ***\nignore";
    assert_eq!(normalize(book)?.trim(), "book's page.");
    assert!(normalize("missing markers").is_err());
    Ok(())
}
