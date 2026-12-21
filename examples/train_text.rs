#[path = "compare/transformer.rs"]
mod transformer;

use nerva_token::{
    ModelSize, SplitMix64, TokenModel, TokenResult, Tokenizer, export_model, load_exported_model,
    sample, save_training_file,
};
use std::{fs, num::NonZeroUsize, path::PathBuf, time::Instant};
use transformer::Transformer;

const CONTEXT: usize = 24;
const BATCH: usize = 4;
const COPY_WIDTH: usize = 4;
const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'-()";

fn normalize(text: &str) -> String {
    text.to_ascii_lowercase()
        .chars()
        .map(|symbol| {
            if ALPHABET.contains(symbol) {
                symbol
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn evaluation_windows(tokens: &[usize]) -> impl ExactSizeIterator<Item = &[usize; CONTEXT + 1]> {
    tokens.as_chunks::<{ CONTEXT + 1 }>().0.iter().take(16)
}

fn evaluation(model: &mut TokenModel, tokens: &[usize]) -> TokenResult<f64> {
    let sequences: Vec<_> = evaluation_windows(tokens)
        .map(|window| window.to_vec())
        .collect();
    let reports = model.evaluate_declarative_batch_packed(&sequences, 0, None)?;
    Ok(reports
        .iter()
        .map(|(report, _)| f64::from(report.loss))
        .sum::<f64>()
        / reports.len() as f64)
}

fn bigram_loss(training: &[usize], evaluation: &[usize], vocabulary: usize) -> f64 {
    let mut counts = vec![vec![1_usize; vocabulary]; vocabulary];
    let mut totals = vec![vocabulary; vocabulary];
    for pair in training.windows(2) {
        counts[pair[0]][pair[1]] += 1;
        totals[pair[0]] += 1;
    }
    let sequences = evaluation_windows(evaluation);
    let transitions = sequences.len() * CONTEXT;
    sequences
        .flat_map(|sequence| sequence.windows(2))
        .map(|pair| (totals[pair[0]] as f64 / counts[pair[0]][pair[1]] as f64).ln())
        .sum::<f64>()
        / transitions as f64
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [train, validation, test, output, updates, options @ ..] = args.as_slice() else {
        return Err("usage: train_text TRAIN VALIDATION TEST OUTPUT_DIRECTORY UPDATES [--seed=N] [--transformer]".into());
    };
    let updates: NonZeroUsize = updates.parse()?;
    let mut seed = 17;
    let mut compare = false;
    for option in options {
        if let Some(value) = option.strip_prefix("--seed=") {
            seed = value.parse()?;
        } else if option == "--transformer" {
            compare = true;
        } else {
            return Err(format!("unknown benchmark option {option}").into());
        }
    }
    let paths = [train, validation, test].map(fs::canonicalize);
    let [train, validation, test] = paths;
    let (train, validation, test) = (train?, validation?, test?);
    if train == validation || train == test || validation == test {
        return Err("provide three distinct corpus files".into());
    }
    let raw = [train, validation, test].map(fs::read_to_string);
    let [train, validation, test] = raw;
    let (train, validation, test) = (
        normalize(&train?),
        normalize(&validation?),
        normalize(&test?),
    );
    if [&train, &validation, &test]
        .iter()
        .any(|text| text.len() < CONTEXT + 1)
        || train == validation
        || train == test
        || validation == test
    {
        return Err(
            "corpus splits must contain distinct text and at least one full context".into(),
        );
    }
    let tokenizer = Tokenizer::from_text(ALPHABET);
    let train_tokens = tokenizer.encode(&train)?;
    let validation_tokens = tokenizer.encode(&validation)?;
    let test_tokens = tokenizer.encode(&test)?;
    let output = PathBuf::from(output);
    fs::create_dir(&output)?;

    let size = ModelSize {
        neurons: 3072,
        layers: 4,
        degree: 24,
        steps: 2,
        context_length: CONTEXT as u64,
        vocabulary_size: tokenizer.vocab_size() as u64,
    };
    let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
    let config = model.config();
    let coefficients = model.execution().edges().len()
        + tokenizer.vocab_size() * (config.embedding_dim + config.readout_width + 1);
    println!(
        "synapses_embedding_head={coefficients} train_chars={} validation_chars={} test_chars={}",
        train_tokens.len(),
        validation_tokens.len(),
        test_tokens.len()
    );
    println!(
        "validation_before={:.6}",
        evaluation(&mut model, &validation_tokens)?
    );
    let vocabulary = tokenizer.vocab_size();
    let width = 128;
    let fixed = Transformer::parameters(width, 0, vocabulary);
    let hidden = ((coefficients.saturating_sub(fixed) + width) / (2 * width)).max(1);
    let mut reference = compare
        .then(|| Transformer::new(width, hidden, vocabulary, seed))
        .transpose()?;
    let validation_windows: Vec<_> = evaluation_windows(&validation_tokens)
        .map(|w| w.to_vec())
        .collect();
    let test_windows: Vec<_> = evaluation_windows(&test_tokens)
        .map(|w| w.to_vec())
        .collect();
    if let Some(transformer) = &reference {
        println!(
            "seed={seed} transformer_parameters={} transformer_width={width} transformer_ff={hidden}",
            Transformer::parameters(width, hidden, vocabulary)
        );
        println!(
            "transformer_validation_before={:.6}",
            transformer.evaluate(&validation_windows)?.0
        );
    }
    let workers = NonZeroUsize::new(BATCH).unwrap();
    let mut rng = SplitMix64::new(29);
    let mut nerva_time = std::time::Duration::ZERO;
    let mut transformer_time = std::time::Duration::ZERO;
    for update in 1..=updates.get() {
        let batch: Vec<_> = (0..BATCH)
            .map(|_| {
                let position = (rng.next_u64() % (train_tokens.len() - CONTEXT) as u64) as usize;
                train_tokens[position..=position + CONTEXT].to_vec()
            })
            .collect();
        let start = Instant::now();
        let report = model.train_batch_through_sequence_parallel(&batch, workers, None, None)?;
        nerva_time += start.elapsed();
        if let Some(transformer) = &mut reference {
            let start = Instant::now();
            transformer.train(&batch)?;
            transformer_time += start.elapsed();
        }
        if update % 256 == 0
            && let Some(transformer) = &reference
        {
            println!(
                "validation_update={update} nerva={:.6} transformer={:.6}",
                evaluation(&mut model, &validation_tokens)?,
                transformer.evaluate(&validation_windows)?.0
            );
        }
        if update == 1 || update % 8 == 0 || update == updates.get() {
            println!("update={update} train_loss={:.6}", report.loss);
        }
    }
    println!("train_seconds={:.3}", nerva_time.as_secs_f64());
    println!(
        "validation_after={:.6}",
        evaluation(&mut model, &validation_tokens)?
    );
    let test_loss = evaluation(&mut model, &test_tokens)?;
    println!("test_after={test_loss:.6}");
    println!(
        "test_bigram={:.6}",
        bigram_loss(&train_tokens, &test_tokens, tokenizer.vocab_size())
    );

    if let Some(transformer) = &reference {
        println!(
            "transformer_train_seconds={:.3}",
            transformer_time.as_secs_f64()
        );
        println!(
            "transformer_validation_after={:.6}",
            transformer.evaluate(&validation_windows)?.0
        );
        println!(
            "transformer_test_after={:.6}",
            transformer.evaluate(&test_windows)?.0
        );
    }

    save_training_file(&model, &tokenizer, output.join("training.nt"))?;
    let archive = output.join("model.nt");
    export_model(&model, &tokenizer, &archive)?;
    let (mut inference, vocabulary) = load_exported_model(&archive)?;
    if vocabulary != tokenizer || evaluation(&mut inference, &test_tokens)? != test_loss {
        return Err("loaded model changed tokenizer or test loss".into());
    }
    for prompt in [0, CONTEXT] {
        let end = (prompt + 12).min(test_tokens.len());
        let Some(prompt_tokens) = test_tokens
            .get(prompt..end)
            .filter(|tokens| !tokens.is_empty())
        else {
            continue;
        };
        if let Some(transformer) = &reference {
            let nerva = inference.greedy_declarative(prompt_tokens, 64, None)?;
            let baseline = transformer.greedy(prompt_tokens, 64, CONTEXT)?;
            println!(
                "greedy_prompt={:?} nerva={:?} transformer={:?}",
                vocabulary.decode(prompt_tokens)?,
                vocabulary.decode(&nerva[prompt_tokens.len()..])?,
                vocabulary.decode(&baseline[prompt_tokens.len()..])?
            );
        }
        let generated = sample(&mut inference, prompt_tokens, 64, 0.8)?;
        println!(
            "prompt={:?} continuation={:?}",
            vocabulary.decode(prompt_tokens)?,
            vocabulary.decode(&generated[prompt_tokens.len()..])?
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_stays_inside_the_fixed_vocabulary() {
        let text = normalize("NERVA\nCells — state 2! ä");
        assert_eq!(text, "nerva cells state 2!");
        assert!(Tokenizer::from_text(ALPHABET).encode(&text).is_ok());
    }
}
