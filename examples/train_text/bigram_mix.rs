use super::*;

const MIXES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

fn nll(log_nerva: f64, log_bigram: f64, nerva_weight: f64) -> f64 {
    match nerva_weight {
        0.0 => -log_bigram,
        1.0 => -log_nerva,
        mix => {
            let a = log_nerva + mix.ln();
            let b = log_bigram + (-mix).ln_1p();
            let max = a.max(b);
            -(max + (-(a - b).abs()).exp().ln_1p())
        }
    }
}

fn score(
    model: &mut TokenModel,
    tokens: &[usize],
    counts: &[Vec<usize>],
    totals: &[usize],
) -> TokenResult<[f64; MIXES.len()]> {
    let mut loss = [0.0; MIXES.len()];
    for window in full_evaluation_windows(tokens) {
        model.reset_state()?;
        for pair in window.windows(2) {
            let logits = model.forward(pair[0])?.logits;
            let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weight = |score| (f64::from(score) - f64::from(peak)).exp();
            let mass: f64 = logits.iter().copied().map(weight).sum();
            let nerva = f64::from(logits[pair[1]]) - f64::from(peak) - mass.ln();
            let bigram = (counts[pair[0]][pair[1]] as f64 / totals[pair[0]] as f64).ln();
            for (loss, mix) in loss.iter_mut().zip(MIXES) {
                *loss += nll(nerva, bigram, mix);
            }
        }
    }
    Ok(loss.map(|loss| loss / (tokens.len() - 1) as f64))
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [archive, validation, split @ ..] = args else {
        return Err("usage: train_text --mix-bigram MODEL VALIDATION TRAIN... -- TEST...".into());
    };
    let separator = split
        .iter()
        .position(|path| path == "--")
        .ok_or("separate training and test files with --")?;
    let (training, tests) = split.split_at(separator);
    let tests = &tests[1..];
    if training.is_empty() || tests.is_empty() {
        return Err("provide training and test documents".into());
    }
    let (mut model, tokenizer) = load_exported_model(archive)?;
    let mut unique = BTreeSet::new();
    let mut read = |path: &str| -> TokenResult<Vec<usize>> {
        let path = fs::canonicalize(path)?;
        if !unique.insert(path.clone()) {
            return Err("each document must have a distinct path".into());
        }
        let text = normalize(&fs::read_to_string(path)?);
        if text.len() < 2 {
            return Err("each document must have at least two normalized characters".into());
        }
        tokenizer.encode(&text)
    };
    let training = training
        .iter()
        .map(|path| read(path))
        .collect::<TokenResult<Vec<_>>>()?;
    let validation_tokens = read(validation)?;
    let (counts, totals) = bigram_counts(&training, tokenizer.vocab_size());
    let validation_loss = score(&mut model, &validation_tokens, &counts, &totals)?;
    let selected = validation_loss
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(index, _)| index)
        .expect("nonempty mixing grid");
    println!("document\tsplit\tpredictions\tnerva_weight\tloss");
    for (weight, loss) in MIXES.into_iter().zip(validation_loss) {
        println!(
            "{validation:?}\tvalidation\t{}\t{weight}\t{loss:.9}",
            validation_tokens.len() - 1
        );
    }
    for path in tests {
        let tokens = read(path)?;
        let loss = score(&mut model, &tokens, &counts, &totals)?;
        for index in 0..MIXES.len() {
            if index == 0 || index == selected || index == MIXES.len() - 1 {
                println!(
                    "{path:?}\ttest\t{}\t{}\t{:.9}",
                    tokens.len() - 1,
                    MIXES[index],
                    loss[index]
                );
            }
        }
    }
    Ok(())
}

fn mixed_draw(
    logits: &[f32],
    counts: &[usize],
    total: usize,
    mix: f64,
    draw: Option<f64>,
    allowed: Option<&[bool]>,
    repetition: Option<(&[usize], f64)>,
) -> usize {
    // At the pure neural endpoint the excluded logits cannot contribute to the peak.
    let normalization_mask = if mix == 1.0 { allowed } else { None };
    let used = |index: usize| normalization_mask.is_none_or(|mask| mask[index]);
    let peak = logits
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(index, logit)| used(index).then_some(logit))
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(index, &logit)| {
            if used(index) {
                (f64::from(logit) - f64::from(peak)).exp()
            } else {
                0.0
            }
        })
        .collect();
    let mass = weights.iter().sum::<f64>();
    let probabilities = weights
        .iter()
        .zip(counts)
        .enumerate()
        .filter(|(index, _)| allowed.is_none_or(|mask| mask[*index]))
        .map(|(index, (&weight, &count))| {
            let probability = mix * (weight / mass) + (1.0 - mix) * (count as f64 / total as f64);
            let adjusted = match repetition {
                Some((recent, factor)) if recent.contains(&index) => probability / factor,
                _ => probability,
            };
            (index, adjusted)
        });
    if let Some(draw) = draw {
        let total_mass = if allowed.is_some() || repetition.is_some() {
            probabilities
                .clone()
                .map(|(_, probability)| probability)
                .sum()
        } else {
            1.0
        };
        let mut threshold = draw * total_mass;
        let mut last = 0;
        for (index, probability) in probabilities {
            last = index;
            threshold -= probability;
            if threshold < 0.0 {
                return index;
            }
        }
        // Rounding can leave a residual below one ulp.
        return last;
    }
    probabilities
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .expect("nonempty vocabulary")
        .0
}

/// Use a weight already chosen on validation. The test prompts are never
/// involved in selecting the weight.
pub(super) fn generate(args: &[String]) -> TokenResult<()> {
    let [archive, weight, split @ ..] = args else {
        return Err("usage: train_text --generate-mix MODEL WEIGHT [--sample-seed=N] [--space-boundary] [--repetition-penalty=FACTOR] TRAIN... -- PROMPT...".into());
    };
    let weight: f64 = weight.parse()?;
    if !(0.0..=1.0).contains(&weight) {
        return Err("NERVA weight must be in [0, 1]".into());
    }
    let mut sample_seed = 73;
    let mut space_boundary = false;
    let mut repetition_penalty = 1.0_f64;
    let mut split = split;
    while let Some((option, remaining)) = split.split_first() {
        if let Some(value) = option.strip_prefix("--sample-seed=") {
            sample_seed = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--repetition-penalty=") {
            repetition_penalty = value.parse()?;
            if !repetition_penalty.is_finite() || repetition_penalty < 1.0 {
                return Err("repetition penalty must be finite and at least one".into());
            }
        } else if option == "--space-boundary" {
            space_boundary = true;
        } else {
            break;
        }
        split = remaining;
    }
    let separator = split
        .iter()
        .position(|arg| arg == "--")
        .ok_or("separate training documents and prompts with --")?;
    let (training, prompts) = split.split_at(separator);
    let prompts = &prompts[1..];
    if training.is_empty() || prompts.is_empty() {
        return Err("provide training documents and prompts".into());
    }
    let (mut model, tokenizer) = load_exported_model(archive)?;
    let texts = training
        .iter()
        .map(|path| fs::read_to_string(path).map(|text| normalize(&text)))
        .collect::<Result<Vec<_>, _>>()?;
    let training = texts
        .iter()
        .map(|text| tokenizer.encode(text))
        .collect::<TokenResult<Vec<_>>>()?;
    let lexicon: BTreeSet<_> = texts
        .iter()
        .flat_map(|text| text.split(|c: char| !c.is_ascii_alphabetic()))
        .filter(|word| !word.is_empty())
        .collect();
    let (counts, totals) = bigram_counts(&training, tokenizer.vocab_size());
    println!(
        "prompt\tpolicy\tnerva_weight\trepeated_4grams\ttotal_4grams\tknown_complete_words\tcomplete_words\tcontinuation"
    );
    let allowed = if space_boundary {
        let mask = (0..tokenizer.vocab_size())
            .map(|token| tokenizer.decode(&[token]).map(|text| text.starts_with(' ')))
            .collect::<TokenResult<Vec<_>>>()?;
        (mask.iter().filter(|&&token| token).count() > 1).then_some(mask)
    } else {
        None
    };
    for prompt in prompts {
        let prefix = allowed
            .as_ref()
            .and_then(|_| prompt.strip_suffix(' '))
            .filter(|prefix| !prefix.is_empty());
        let tokens = tokenizer.encode(prefix.unwrap_or(prompt))?;
        if tokens.is_empty() {
            return Err("prompt must not be empty".into());
        }
        for policy in ["greedy", "sample"] {
            for mix in [0.0, weight, 1.0] {
                model.reset_state()?;
                let mut rng = SplitMix64::new(sample_seed);
                let mut logits = Vec::new();
                let mut last = 0;
                for &token in &tokens {
                    logits = model.forward(token)?.logits;
                    last = token;
                }
                let mut history = tokens.clone();
                history.reserve(128);
                for index in 0..128 {
                    let draw = (policy == "sample").then(|| f64::from(rng.next_f32()));
                    let mask = if index == 0 {
                        prefix.and(allowed.as_deref())
                    } else {
                        None
                    };
                    let repetition = (repetition_penalty > 1.0).then(|| {
                        (
                            &history[history.len().saturating_sub(24)..],
                            repetition_penalty,
                        )
                    });
                    last = mixed_draw(
                        &logits,
                        &counts[last],
                        totals[last],
                        mix,
                        draw,
                        mask,
                        repetition,
                    );
                    history.push(last);
                    logits = model.forward(last)?.logits;
                }
                let generated = &history[tokens.len()..];
                let windows = generated.windows(4);
                let total = windows.len();
                let repeat = total - windows.collect::<BTreeSet<_>>().len();
                let decoded = tokenizer.decode(generated)?;
                let text = if prefix.is_some() {
                    decoded
                        .strip_prefix(' ')
                        .ok_or("missed the mixed prompt space")?
                } else {
                    decoded.as_str()
                };
                let words: Vec<_> = text.split(|c: char| !c.is_ascii_alphabetic()).collect();
                let complete = words
                    .get(1..words.len().saturating_sub(1))
                    .unwrap_or_default();
                let known = complete
                    .iter()
                    .filter(|&&word| lexicon.contains(word))
                    .count();
                let words = complete.iter().filter(|word| !word.is_empty()).count();
                println!(
                    "{prompt:?}\t{policy}\t{mix}\t{repeat}\t{total}\t{known}\t{words}\t{text:?}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_decoding_uses_the_same_probability_endpoints() {
        let logits = [3.0, 0.0];
        let counts = [1, 100];
        assert_eq!(mixed_draw(&logits, &counts, 101, 0.0, None, None, None), 1);
        assert_eq!(mixed_draw(&logits, &counts, 101, 1.0, None, None, None), 0);
        assert_eq!(
            mixed_draw(&logits, &counts, 101, 0.5, Some(0.1), None, None),
            0
        );
        assert_eq!(
            mixed_draw(&logits, &counts, 101, 0.5, Some(0.9), None, None),
            1
        );
    }

    #[test]
    fn first_draw_conditions_mixed_probability_on_allowed_tokens() {
        let mask = [false, true, true];
        let counts = [1000, 1, 3];
        let logits = [3., 1., 0.];
        assert_eq!(
            mixed_draw(&logits, &counts, 1004, 0., Some(0.2), Some(&mask), None),
            1
        );
        assert_eq!(
            mixed_draw(&logits, &counts, 1004, 0., Some(0.3), Some(&mask), None),
            2
        );
        assert_eq!(
            mixed_draw(&logits, &counts, 1004, 1., None, Some(&mask), None),
            1
        );
        assert_eq!(
            mixed_draw(
                &[1000., 1., 0.],
                &counts,
                1004,
                1.,
                Some(0.5),
                Some(&mask),
                None
            ),
            1
        );
    }

    #[test]
    fn repetition_reweights_once_then_renormalizes_the_mixed_distribution() {
        let logits = [0., 0.];
        let counts = [2, 1];
        let repeated = [0, 0];
        let penalty = Some((repeated.as_slice(), 2.));
        assert_eq!(
            mixed_draw(&logits, &counts, 3, 0., Some(0.4), None, penalty),
            0
        );
        assert_eq!(
            mixed_draw(&logits, &counts, 3, 0., Some(0.6), None, penalty),
            1
        );
    }

    #[test]
    fn mixture_endpoints_reproduce_the_component_losses() {
        let nerva = 0.25_f64.ln();
        let bigram = 0.5_f64.ln();
        assert_eq!(nll(nerva, bigram, 0.0), -bigram);
        assert_eq!(nll(nerva, bigram, 1.0), -nerva);
        assert!((nll(nerva, bigram, 0.5) + 0.375_f64.ln()).abs() < 1e-14);
        assert_eq!(nll(-1e10, -1.0, 1.0), 1e10);
        assert!(nll(-1e10, -1.0, 0.5).is_finite());
    }
}
