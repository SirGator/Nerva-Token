//! Behaviour of the token model as a whole: determinism, training, generation.

use nerva_token::{greedy, sample, TokenConfig, TokenModel, TokenResult, Tokenizer};

const CORPUS: &[&str] = &["nerva denkt in zyklen. ", "nerva lernt mit gradienten. "];

/// Vocabulary and encoded training sequences of the test corpus.
fn corpus() -> TokenResult<(Tokenizer, Vec<Vec<usize>>)> {
    let tokenizer = Tokenizer::from_text(&CORPUS.concat());
    let sequences = CORPUS
        .iter()
        .map(|line| tokenizer.encode(line))
        .collect::<TokenResult<_>>()?;
    Ok((tokenizer, sequences))
}

/// Mean loss of every sequence, weighted by its number of predictions.
fn mean_loss(model: &mut TokenModel, sequences: &[Vec<usize>]) -> TokenResult<f32> {
    let mut loss = 0.0_f32;
    let mut tokens = 0;
    for sequence in sequences {
        let report = model.evaluate(sequence)?;
        loss += report.loss * report.tokens as f32;
        tokens += report.tokens;
    }
    Ok(loss / tokens as f32)
}

#[test]
fn the_same_seed_replays_the_same_forward_pass() -> TokenResult<()> {
    let mut left = TokenModel::new(6, TokenConfig::default())?;
    let mut right = TokenModel::new(6, TokenConfig::default())?;

    let first = left.forward(2)?;
    let second = right.forward(2)?;

    assert_eq!(first.logits, second.logits);
    assert_eq!(first.features, second.features);
    assert_eq!(first.steps, TokenConfig::default().steps);
    Ok(())
}

#[test]
fn a_reset_state_forgets_the_previous_token() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let fresh = model.forward(1)?.logits;

    model.reset_state()?;
    model.forward(4)?;
    model.reset_state()?;
    let replayed = model.forward(1)?.logits;

    assert_eq!(fresh, replayed);
    Ok(())
}

#[test]
fn training_reduces_the_loss_of_a_tiny_corpus() -> TokenResult<()> {
    let (tokenizer, sequences) = corpus()?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;

    let before = mean_loss(&mut model, &sequences)?;
    for _ in 0..200 {
        model.train_batch(&sequences)?;
    }
    let after = mean_loss(&mut model, &sequences)?;

    assert!(
        after < before - 0.5,
        "training should clearly reduce the loss, got {before:.4} -> {after:.4}"
    );
    Ok(())
}

#[test]
fn generation_stays_inside_the_vocabulary() -> TokenResult<()> {
    let (tokenizer, _) = corpus()?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let prompt = tokenizer.encode("nerva ")?;

    let greedy_tokens = greedy(&mut model, &prompt, 12)?;
    let sampled_tokens = sample(&mut model, &prompt, 12, 0.8)?;

    for tokens in [&greedy_tokens, &sampled_tokens] {
        assert_eq!(tokens.len(), prompt.len() + 12);
        assert_eq!(&tokens[..prompt.len()], &prompt[..]);
        assert!(tokens.iter().all(|token| *token < tokenizer.vocab_size()));
        tokenizer.decode(tokens)?;
    }
    Ok(())
}

#[test]
fn sampling_replays_the_same_tokens_for_the_same_seed() -> TokenResult<()> {
    let (tokenizer, _) = corpus()?;
    let prompt = tokenizer.encode("nerva ")?;
    let mut left = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let mut right = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;

    let first = sample(&mut left, &prompt, 10, 0.8)?;
    let second = sample(&mut right, &prompt, 10, 0.8)?;

    assert_eq!(first, second);
    Ok(())
}

#[test]
fn invalid_input_is_rejected() -> TokenResult<()> {
    let mut model = TokenModel::new(4, TokenConfig::default())?;

    assert!(model.forward(4).is_err());
    assert!(model.evaluate(&[0]).is_err());
    assert!(model.train_batch(&[]).is_err());
    assert!(greedy(&mut model, &[], 1).is_err());
    assert!(sample(&mut model, &[0], 1, 0.0).is_err());
    assert!(sample(&mut model, &[0], 1, f32::NAN).is_err());
    assert!(TokenModel::new(0, TokenConfig::default()).is_err());
    Ok(())
}

#[test]
fn a_configuration_without_width_or_steps_is_rejected() {
    let without_width = TokenConfig {
        hidden_width: 0,
        ..TokenConfig::default()
    };
    let without_steps = TokenConfig {
        steps: 0,
        ..TokenConfig::default()
    };
    let without_scale = TokenConfig {
        readout_scale: 0.0,
        ..TokenConfig::default()
    };

    assert!(without_width.validate().is_err());
    assert!(without_steps.validate().is_err());
    assert!(without_scale.validate().is_err());
}
