use super::*;

const WORDS: &[&str] = &[
    "red", "blue", "green", "black", "white", "gold", "silver", "stone", "bread",
    "water", "fire", "tree", "river", "hill", "horse", "bird", "boat", "house",
    "door", "wind", "rain", "snow", "glass", "crown", "hand", "time", "day",
    "man", "boy", "girl", "land", "road", "sea", "sun", "moon", "town", "rock",
];
const TRAIN_WORDS: &[&str] = &[
    "heart", "hope", "book", "night", "light", "king", "queen", "child", "father",
    "mother", "room", "table", "ship", "watch", "face", "voice", "horseman",
    "foot", "word", "song", "chair", "church", "wall", "field", "sword",
];
const QUERY: &str = " the secret word is ";
const CASES_PER_BOOK: usize = 6;

fn cases(
    tokenizer: &Tokenizer,
    filler: &[usize],
    offset: usize,
    length: usize,
    words: &[&'static str],
) -> TokenResult<([&'static str; 2], Vec<Vec<usize>>, usize)> {
    let line = tokenizer.encode(QUERY)?;
    let separator = tokenizer.encode(". ")?;
    let choices = words.iter().cycle().skip(offset % words.len()).take(words.len())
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

fn score_single_write(
    model: &mut TokenModel,
    readout: &DeclarativeReadout,
    windows: &[Vec<usize>],
    history: usize,
) -> TokenResult<Vec<(nerva_token::SequenceReport, usize)>> {
    let (DeclarativeReadout::AddressedAssociative(readout)
        | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout)) = readout else {
        return Err("single-write control requires an archived addressed associative readout".into());
    };
    let mut write_mask = vec![false; model.vocab_size()];
    for window in windows {
        write_mask[*window.last().ok_or("missing needle target")?] = true;
    }
    windows.iter().map(|window| {
        if window[..window.len() - 1].iter().filter(|&&token| write_mask[token]).count() != 1 {
            return Err("single-write control requires exactly one marked input token".into());
        }
        // The query token is always masked, so reading before or after its
        // absent write sees the very same matrix.
        model.masked_associative_memory_session(readout.clone(), &write_mask)?
            .score_suffix(window, history)
    }).collect()
}

pub(super) fn run(
    model: &mut TokenModel,
    transformer: &Transformer,
    tokenizer: &Tokenizer,
    context: NonZeroUsize,
    readout: &DeclarativeReadout,
    single_write: bool,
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
                let (words, windows, history) = cases(tokenizer, filler, 3 * ordinal, length, WORDS)?;
                let reports = if single_write {
                    score_single_write(model, readout, &windows, history)?
                } else {
                    model.evaluate_declarative_batch_packed(&windows, history, readout.clone())?
                };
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

/// Task calibration on separate books and candidate words, starting at an
/// existing training checkpoint and scoring only the recalled target.
pub(super) fn fit(args: &[String]) -> TokenResult<()> {
    use nerva::framework::mechanism::AssociativeReadOrder;
    use nerva_token::{AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection,
        AssociativeReadout, AssociativeTrainingRates, AssociativeWriteRule, export_declarative_model};

    let [checkpoint, output, updates, arm, documents @ ..] = args else {
        return Err("usage: train_text --fit-needle-recall CHECKPOINT OUTPUT UPDATES backbone|memory|addressed|masked-addressed TRAIN...".into());
    };
    let memory = match arm.as_str() {
        "backbone" => false,
        "memory" | "addressed" | "masked-addressed" => true,
        _ => return Err("unknown needle training arm".into()),
    };
    let updates = updates.parse::<NonZeroUsize>()?;
    if documents.is_empty() || std::path::Path::new(output).exists() {
        return Err("needle training requires training documents and a new export path".into());
    }
    let (mut model, tokenizer) = load_training_file(checkpoint)?;
    let train = documents.iter().map(|document| {
        tokenizer.encode(&normalize(&fs::read_to_string(document)?))
    }).collect::<TokenResult<Vec<_>>>()?;
    if train.iter().any(|tokens| tokens.len() <= 32) {
        return Err("each needle training document must contain more than 32 tokens".into());
    }
    let block = NonZeroUsize::new(64).unwrap();
    let (addresses, address_rate) = if matches!(arm.as_str(), "addressed" | "masked-addressed") {
        let key = super::fit_memory::block_mean_address_map(model.config().readout_width, block)?;
        (AssociativeAddresses::Linear { query: Some(key.clone()), key },
         Some(nerva::training::Sgd::new(0.3)?))
    } else {
        (AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(block)), None)
    };
    let rates = AssociativeTrainingRates { addresses: address_rate, ..AssociativeTrainingRates::default() };
    let mut readout = AddressedAssociativeReadout {
        options: AssociativeReadout { mix: 0.5, retention: 0.995,
                                      write_rule: AssociativeWriteRule::NormalizedDelta },
        addresses,
        gate: None,
    };
    let write_position = tokenizer.encode(QUERY)?.len();
    let mut rng = SplitMix64::new(0xae71);
    for update in 0..updates.get() {
        let delay = if update % 2 == 0 { 0 } else { 32 };
        let mut batch = Vec::with_capacity(8);
        let mut history = 0;
        for _ in 0..4 {
            let tokens = &train[(rng.next_u64() % train.len() as u64) as usize];
            let start = (rng.next_u64() % (tokens.len() - 32) as u64) as usize;
            let word_offset = (rng.next_u64() % TRAIN_WORDS.len() as u64) as usize;
            let (_, rows, first_prediction) = cases(
                &tokenizer, &tokens[start..start + 32], word_offset, delay, TRAIN_WORDS,
            )?;
            history = first_prediction;
            batch.extend(rows.into_iter().enumerate()
                .filter_map(|(index, row)| (index == 0 || index == 3).then_some(row)));
        }
        let report = if arm == "masked-addressed" {
            let mut writes = vec![false; history + 1];
            writes[write_position] = true;
            model.train_batch_with_position_masked_associative_memory_on_suffix(
                &batch, &mut readout, (rates, AssociativeReadOrder::BeforeWrite),
                NonZeroUsize::new(history + 1).unwrap(), history, &writes,
            )?
        } else if memory {
            model.train_batch_with_addressed_associative_memory_with_order_on_suffix(
                &batch, &mut readout, (rates, AssociativeReadOrder::BeforeWrite),
                NonZeroUsize::new(history + 1).unwrap(), history,
            )?
        } else {
            model.train_batch_supervised_suffix(&batch, history)?
        };
        if report.tokens != batch.len() {
            return Err("needle training changed the supervised target budget".into());
        }
        println!("needle_update={} filler={delay} targets={} loss={:.9}", update + 1, report.tokens, report.loss);
    }
    let readout = if memory { DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) }
        else { DeclarativeReadout::Backbone };
    export_declarative_model(&mut model, &tokenizer, &readout, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needle_training_and_test_candidate_words_are_disjoint() {
        assert!(TRAIN_WORDS.iter().all(|word| !WORDS.contains(word)));
    }
}
