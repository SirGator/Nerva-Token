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

#[cfg(test)]
mod tests {
    use super::*;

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
