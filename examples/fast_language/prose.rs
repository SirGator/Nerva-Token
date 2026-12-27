//! H101. Separate works for training, validation and test; no held-out BPE fit.
use crate::corpus::{Corpus, LEN};
use nerva_token::{TokenResult, Tokenizer};
use std::collections::BTreeSet;
use std::path::Path;

const ALPHABET: &str = " abcdefghijklmnopqrstuvwxyz.,!?:;'-";
const OFFSET: usize = 8192;
pub(crate) const FIT: usize = 8192;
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

pub(crate) fn source(dir: &Path, id: u32) -> TokenResult<String> {
    let text = normalize(&std::fs::read_to_string(dir.join(format!("pg{id}.raw")))?)?;
    text.get(OFFSET..)
        .filter(|body| body.len() >= 32768)
        .map(str::to_owned)
        .ok_or_else(|| "short book".into())
}

pub fn books(dir: &Path) -> TokenResult<Corpus> {
    with_counts(dir, 256, 64, 64)
}

/// Return the normalized training book and the tokenizer fit only on its prefix.
pub fn training_source(dir: &Path) -> TokenResult<(String, Tokenizer)> {
    let train = source(dir, 11)?;
    let tok = Tokenizer::train_bpe(ALPHABET, &[&train[..FIT]], VOCAB - ALPHABET.len())?;
    if tok.vocab_size() != VOCAB {
        return Err("wrong BPE vocabulary size".into());
    }
    Ok((train, tok))
}

/// Longer prefixes keep the same training-only BPE vocabulary. The first
/// 32 KiB of each source reproduce the original H101 encoding boundary.
pub fn with_counts(
    dir: &Path,
    train_rows: usize,
    valid_rows: usize,
    test_rows: usize,
) -> TokenResult<Corpus> {
    let (train, tok) = training_source(dir)?;
    let mut seen = BTreeSet::new();
    let mut rows = |source: &str, count: usize, training: bool| -> TokenResult<Vec<Vec<usize>>> {
        let n = count
            .checked_mul(LEN)
            .ok_or("prose target count overflow")?;
        let ids = tok.encode(if count <= 256 {
            &source[..32768]
        } else {
            source
        })?;
        if ids.len() < n {
            return Err("insufficient tokens".into());
        }

        let mut result = Vec::new();
        for row in ids.as_chunks::<LEN>().0 {
            if result.len() == count {
                break;
            }
            if !seen.insert(tok.decode(row)?) {
                // A repeated passage in the training book counts once. Never
                // shift validation or test data in response to training size.
                if training {
                    continue;
                }
                return Err("duplicate prose passage".into());
            }
            result.push(row.to_vec());
        }
        if result.len() != count {
            return Err("insufficient distinct passages".into());
        }
        Ok(result)
    };
    let training = rows(&train, train_rows, true)?;
    if !tok
        .decode(&training.iter().flatten().copied().collect::<Vec<_>>())?
        .starts_with(&train[..FIT])
    {
        return Err("BPE fit extends beyond the training split".into());
    }
    Ok(Corpus {
        vocab: (0..VOCAB)
            .map(|id| tok.decode(&[id]))
            .collect::<TokenResult<_>>()?,
        train: training,
        validation: rows(&source(dir, 12)?, valid_rows, false)?,
        test: rows(&source(dir, 55)?, test_rows, false)?,
    })
}

#[test]
fn normalization_uses_only_the_book_body() -> TokenResult<()> {
    let book = "ignore *** START OF THE PROJECT GUTENBERG EBOOK A ***\n\nBOOK’S \t 12 page.\n*** END OF THE PROJECT GUTENBERG EBOOK A ***\nignore";
    assert_eq!(normalize(book)?.trim(), "book's page.");
    assert!(normalize("missing markers").is_err());
    Ok(())
}

#[test]
#[ignore = "requires NERVA_PROSE_DIR with the three pinned source books"]
fn nested_prose_prefixes_keep_the_original_splits() -> TokenResult<()> {
    let path = std::env::var("NERVA_PROSE_DIR")?;
    let original = books(path.as_ref())?;
    let medium = with_counts(path.as_ref(), 1024, 64, 64)?;
    let large = with_counts(path.as_ref(), 2048, 64, 320)?;
    assert_eq!(original.train, medium.train[..256]);
    assert_eq!(medium.train, large.train[..1024]);
    for data in [&medium, &large] {
        assert_eq!(data.vocab, original.vocab);
        assert_eq!(data.validation, original.validation);
        assert_eq!(data.test[..64], original.test);
    }
    assert_eq!(large.train.len(), 2048);
    assert_eq!(large.test.len(), 320);
    Ok(())
}
