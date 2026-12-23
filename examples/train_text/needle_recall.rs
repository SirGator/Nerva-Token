use super::*;

const WORDS: &[&str] = &[
    "red", "blue", "green", "black", "white", "gold", "silver", "stone", "bread",
    "water", "fire", "tree", "river", "hill", "horse", "bird", "boat", "house",
    "door", "wind", "rain", "snow", "glass", "crown", "hand", "time", "day",
    "man", "boy", "girl", "land", "road", "sea", "sun", "moon", "town", "rock",
];
const QUERY: &str = " the secret word is ";
const CASES_PER_BOOK: usize = 6;

fn cases(
    tokenizer: &Tokenizer,
    filler: &[usize],
    offset: usize,
    length: usize,
) -> TokenResult<([&'static str; 2], Vec<Vec<usize>>, usize)> {
    let line = tokenizer.encode(QUERY)?;
    let separator = tokenizer.encode(". ")?;
    let choices = WORDS.iter().cycle().skip(offset % WORDS.len()).take(WORDS.len())
        .filter_map(|&word| {
            let ids = tokenizer.encode(word).ok()?;
            if let [token] = ids.as_slice()
                && !filler.contains(token) && !line.contains(token) && !separator.contains(token)
                && tokenizer.decode(&ids).ok().as_deref() == Some(word)
            {
                return Some((word, *token));
            }
            None
        }).take(2).collect::<Vec<_>>();
    let [(left_word, left), (right_word, right)] = choices.as_slice() else {
        return Err("needle recall needs two single-token candidates absent from the filler".into());
    };
    let mut windows = Vec::new();
    for needle in [left, right] {
        let mut prompt = line.clone();
        prompt.push(*needle);
        prompt.extend_from_slice(&separator);
        prompt.extend_from_slice(&filler[filler.len() - length..]);
        prompt.extend_from_slice(&line);
        for target in [left, right] {
            let mut window = prompt.clone();
            window.push(*target);
            windows.push(window);
        }
    }
    let history = windows[0].len() - 2;
    Ok(([*left_word, *right_word], windows, history))
}

pub(super) fn run(
    model: &mut TokenModel,
    transformer: &Transformer,
    tokenizer: &Tokenizer,
    context: NonZeroUsize,
    readout: &DeclarativeReadout,
    documents: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> TokenResult<()> {
    let framing = 2 * tokenizer.encode(QUERY)?.len()
        + tokenizer.encode(". ")?.len() + 1;
    let longest = context.get().checked_sub(framing)
        .filter(|&value| value > 32).ok_or("needle recall requires room for a 32-token distractor")?;
    println!("document\tcase\tfiller_tokens\tneedle\tcandidate\tnerva_loss\ttransformer_loss");
    for (name, text) in documents {
        let tokens = tokenizer.encode(text.as_ref())?;
        if tokens.len() < longest * CASES_PER_BOOK {
            return Err("needle recall needs six disjoint filler passages per document".into());
        }
        let stride = tokens.len() / CASES_PER_BOOK;
        for ordinal in 0..CASES_PER_BOOK {
            let start = ordinal * stride;
            for length in [0, 32, longest] {
                // Pick the alternatives against the same full filler in both arms.
                let filler = &tokens[start..start + longest];
                let (words, windows, history) = cases(tokenizer, filler, 3 * ordinal, length)?;
                let reports = model.evaluate_declarative_batch_packed(
                    &windows, history, readout.clone(),
                )?;
                for ((window, (report, _)), (needle, candidate)) in windows.iter().zip(reports)
                    .zip(words.iter().flat_map(|needle| words.iter().map(move |candidate| (needle, candidate))))
                {
                    if report.tokens != 1 {
                        return Err("needle recall changed the scored target layout".into());
                    }
                    let loss = transformer.score_suffix(window, history)?;
                    println!("{:?}\t{ordinal}\t{length}\t{needle:?}\t{candidate:?}\t{:.9}\t{loss:.9}",
                             name.as_ref(), report.loss);
                }
            }
        }
    }
    Ok(())
}
