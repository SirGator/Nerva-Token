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

fn cases<'a>(
    tokenizer: &Tokenizer,
    filler: &[usize],
    offset: usize,
    length: usize,
    words: &[&'a str],
) -> TokenResult<([&'a str; 2], Vec<Vec<usize>>, usize)> {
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
    aligned_query: bool,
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
        let mut session = model.masked_associative_memory_session(readout.clone(), &write_mask)?;
        if aligned_query {
            session.score_single_write_with_aligned_query(window)
        } else {
            session.score_suffix(window, history)
        }
    }).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WriteControl {
    Unrestricted,
    SingleWrite { aligned_query: bool },
    MaskFiller,
}

pub(super) fn run(
    model: &mut TokenModel,
    transformer: &Transformer,
    tokenizer: &Tokenizer,
    context: NonZeroUsize,
    readout: &DeclarativeReadout,
    control: WriteControl,
    documents: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> TokenResult<()> {
    let write_position = tokenizer.encode(QUERY)?.len();
    let filler_start = write_position + 1 + tokenizer.encode(". ")?.len();
    let framing = filler_start + write_position;
    let longest = context.get().checked_sub(framing)
        .filter(|&value| value > 32).ok_or("needle recall requires room for a 32-token distractor")?;
    let addressed = match readout {
        DeclarativeReadout::AddressedAssociative(readout)
        | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => Some(readout),
        _ => None,
    };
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
                let reports = if let WriteControl::SingleWrite { aligned_query } = control {
                    score_single_write(model, readout, &windows, history, aligned_query)?
                } else if control == WriteControl::MaskFiller {
                    let DeclarativeReadout::AddressedAssociativeReadBeforeWrite(addressed) = readout else {
                        return Err("filler masking requires an addressed read-before-write readout".into());
                    };
                    let writes: Vec<_> = (0..history)
                        .map(|position| !(filler_start..filler_start + length).contains(&position))
                        .collect();
                    let vocabulary_mask = vec![true; model.vocab_size()];
                    windows.iter().map(|window| {
                        model.masked_associative_memory_session(addressed.clone(), &vocabulary_mask)?
                            .score_masked_writes_then_read(window, &writes)
                    }).collect::<TokenResult<Vec<_>>>()?
                } else {
                    model.evaluate_declarative_batch_packed(&windows, history, readout.clone())?
                };
                if let Some(addressed) = addressed.filter(|readout| control == WriteControl::Unrestricted && readout.gate.is_some())
                {
                    for (&needle, window) in words.iter().zip(windows.iter().step_by(2)) {
                        let mut session = model.addressed_associative_memory_session(addressed.clone())?;
                        let mut write_strength = 0.0;
                        let mut filler_sum = 0.0;
                        let mut needle_key = None;
                        let mut weighted_overlap_sq = 0.0;
                        // Stop immediately before the scored query token.
                        for (position, &token) in window[..history].iter().enumerate() {
                            let in_filler = (filler_start..filler_start + length).contains(&position);
                            if position != write_position && !in_filler {
                                session.advance_gated_associative_write(token)?;
                                continue;
                            }
                            let (strength, key) = session.advance_gated_associative_write_with_key(token)?;
                            if position == write_position {
                                write_strength = strength;
                                needle_key = key;
                            } else {
                                filler_sum += f64::from(strength);
                                if let (Some(needle_key), Some(key)) = (&needle_key, key) {
                                    let overlap = needle_key.iter().zip(key)
                                        .map(|(&needle, filler)| f64::from(needle) * f64::from(filler))
                                        .sum::<f64>();
                                    weighted_overlap_sq += f64::from(strength) * overlap * overlap;
                                }
                            }
                        }
                        println!("needle_gate\t{:?}\t{ordinal}\t{length}\t{needle:?}\t{write_strength:.9}\t{filler_sum:.9}",
                                 name.as_ref());
                        println!("needle_key_overlap\t{:?}\t{ordinal}\t{length}\t{needle:?}\t{weighted_overlap_sq:.9}",
                                 name.as_ref());
                        let norm = session.associative_state_l2_norm()
                            .ok_or("gate diagnostics require an associative state")?;
                        println!("needle_state\t{:?}\t{ordinal}\t{length}\t{needle:?}\t{norm:.9}",
                                 name.as_ref());
                    }
                }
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

fn diverse_training_words(tokenizer: &Tokenizer, documents: &[String]) -> TokenResult<Vec<String>> {
    let source_words: BTreeSet<_> = documents.iter().flat_map(|text| {
        text.split(|character: char| !character.is_ascii_lowercase())
            .filter(|word| (3..=8).contains(&word.len()))
    }).collect();
    let mut words = Vec::new();
    for token in 0..tokenizer.vocab_size() {
        let word = tokenizer.decode(&[token])?;
        if source_words.contains(word.as_str()) && !WORDS.contains(&word.as_str())
            && tokenizer.encode(&word)? == [token]
        {
            words.push(word);
        }
    }
    let mut rng = SplitMix64::new(0xd163);
    for index in (1..words.len()).rev() {
        let other = (rng.next_u64() % (index as u64 + 1)) as usize;
        words.swap(index, other);
    }
    if words.len() < 2 {
        return Err("diverse needle training requires at least two eligible training words".into());
    }
    Ok(words)
}

/// Task calibration on separate books and candidate words, starting at an
/// existing training checkpoint and scoring only the recalled target.
pub(super) fn fit(args: &[String]) -> TokenResult<()> {
    use nerva::framework::mechanism::AssociativeReadOrder;
    use nerva_token::{AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection,
        AssociativeReadout, AssociativeTrainingRates, AssociativeWriteGate, AssociativeWriteRule,
        AttentionReadout, WindowAttentionSelection, export_declarative_model};

    let [checkpoint, output, updates, arm, documents @ ..] = args else {
        return Err("usage: train_text --fit-needle-recall CHECKPOINT OUTPUT UPDATES ARM [--long-filler=N] TRAIN...".into());
    };
    let mixed_filler = arm == "learned-gate-mixed-filler";
    let mixed_writes = arm == "learned-gate-mixed-writes";
    let window_attention = arm == "attention-diverse";
    let shared_address = arm == "learned-gate-shared-address";
    let learned_gate = mixed_writes || mixed_filler || shared_address
        || matches!(arm.as_str(), "learned-gate-diverse" | "learned-gate-additive");
    let gated = learned_gate || arm == "fixed-gate-diverse";
    let memory = match arm.as_str() {
        "backbone" | "attention-diverse" => false,
        "memory" | "addressed" | "masked-addressed" | "masked-diverse" | "unmasked-diverse" => true,
        _ if gated => true,
        _ => return Err("unknown needle training arm".into()),
    };
    let updates = updates.parse::<NonZeroUsize>()?;
    let (long_filler, documents) = match documents.split_first() {
        Some((option, remaining)) if option.starts_with("--long-filler=") => {
            (option["--long-filler=".len()..].parse::<NonZeroUsize>()?.get(), remaining)
        }
        _ => (32, documents),
    };
    if documents.is_empty() || std::path::Path::new(output).exists() {
        return Err("needle training requires training documents and a new export path".into());
    }
    let (mut model, tokenizer) = load_training_file(checkpoint)?;
    let texts = documents.iter().map(|document| {
        fs::read_to_string(document).map(|text| normalize(&text))
    }).collect::<Result<Vec<_>, _>>()?;
    let diverse = (window_attention || gated || matches!(arm.as_str(), "masked-diverse" | "unmasked-diverse"))
        .then(|| diverse_training_words(&tokenizer, &texts))
        .transpose()?;
    let training_words = diverse.as_ref().map(|words| words.iter().map(String::as_str).collect::<Vec<_>>());
    let training_words = training_words.as_deref().unwrap_or(TRAIN_WORDS);
    let train = texts.iter().map(|text| tokenizer.encode(text)).collect::<TokenResult<Vec<_>>>()?;
    if train.iter().any(|tokens| tokens.len() <= long_filler) {
        return Err(format!("each needle training document must contain more than {long_filler} tokens").into());
    }
    let block = NonZeroUsize::new(64).unwrap();
    let masked = matches!(arm.as_str(), "masked-addressed" | "masked-diverse");
    let (addresses, address_rate) = if gated || masked || matches!(arm.as_str(), "addressed" | "unmasked-diverse") {
        let key = super::fit_memory::block_mean_address_map(model.config().readout_width, block)?;
        let query = (!shared_address).then(|| key.clone());
        (AssociativeAddresses::Linear { query, key },
         Some(nerva::training::Sgd::new(0.3)?))
    } else {
        (AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(block)), None)
    };
    let rates = AssociativeTrainingRates {
        addresses: address_rate,
        gate: learned_gate.then(|| nerva::training::Sgd::new(0.3)).transpose()?,
        ..AssociativeTrainingRates::default()
    };
    let mut readout = AddressedAssociativeReadout {
        options: AssociativeReadout {
            mix: 0.5,
            retention: 0.995,
            write_rule: if arm == "learned-gate-additive" {
                AssociativeWriteRule::Additive
            } else {
                AssociativeWriteRule::NormalizedDelta
            },
        },
        addresses,
        gate: gated.then(|| AssociativeWriteGate {
            weights: vec![0.0; model.config().readout_width],
            bias: 0.0,
        }),
    };
    let write_position = tokenizer.encode(QUERY)?.len();
    let attention = AttentionReadout {
        window: NonZeroUsize::new(long_filler + 2 * write_position + tokenizer.encode(". ")?.len() + 1).unwrap(),
        mix: 0.5,
        rotary_base: None,
    };
    let mut rng = SplitMix64::new(0xae71);
    let mut seen_targets = BTreeSet::new();
    let mut masked_updates = 0;
    for update in 0..updates.get() {
        let delay = if update % 2 == 0 { 0 } else { long_filler };
        let mut batch = Vec::with_capacity(8);
        let mut history = 0;
        for _ in 0..4 {
            let tokens = &train[(rng.next_u64() % train.len() as u64) as usize];
            let start = (rng.next_u64() % (tokens.len() - long_filler) as u64) as usize;
            let word_offset = (rng.next_u64() % training_words.len() as u64) as usize;
            let (_, rows, first_prediction) = cases(
                &tokenizer, &tokens[start..start + long_filler], word_offset, delay, training_words,
            )?;
            history = first_prediction;
            batch.extend(rows.into_iter().enumerate()
                .filter_map(|(index, row)| (index == 0 || index == 3).then_some(row)));
        }
        seen_targets.extend(batch.iter().filter_map(|row| row.last().copied()));
        let mask_filler_update = mixed_filler && update % 4 == 1;
        let report = if window_attention {
            model.train_batch_with_attention_on_suffix(&batch, attention, history)?
        } else if masked || (mixed_writes && update % 4 < 2) || mask_filler_update {
            masked_updates += 1;
            let mut writes = vec![false; history + 1];
            if mask_filler_update {
                let filler_start = write_position + 1 + tokenizer.encode(". ")?.len();
                writes.fill(true);
                writes[filler_start..filler_start + delay].fill(false);
            } else {
                writes[write_position] = true;
            }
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
        let inputs = batch.iter().map(|sequence| sequence.len() - 1).sum::<usize>();
        println!("needle_update={} filler={delay} targets={} loss={:.9} inputs={inputs}",
                 update + 1, report.tokens, report.loss);
    }
    let readout = if window_attention {
        DeclarativeReadout::Attention { options: attention, selection: WindowAttentionSelection::Dense }
    } else if memory {
        DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout)
    } else {
        DeclarativeReadout::Backbone
    };
    println!("needle_training_pool={} needle_distinct_targets={}", training_words.len(), seen_targets.len());
    if mixed_writes || mixed_filler {
        println!("needle_masked_updates={masked_updates}");
    }
    export_declarative_model(&mut model, &tokenizer, &readout, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diverse_word_pool_uses_training_words_and_excludes_test_candidates() -> TokenResult<()> {
        let tokenizer = Tokenizer::train_bpe("oakelmrd", &["oak", "elm", "red", "oak", "elm", "red"], 12)?;
        let words = diverse_training_words(&tokenizer, &["oak elm red".to_owned()])?;
        assert_eq!(words.into_iter().collect::<BTreeSet<_>>(),
                   BTreeSet::from(["elm".to_owned(), "oak".to_owned()]));
        Ok(())
    }

    #[test]
    fn needle_training_and_test_candidate_words_are_disjoint() {
        assert!(TRAIN_WORDS.iter().all(|word| !WORDS.contains(word)));
    }
}
