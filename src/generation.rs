//! Autoregressive generation over a trained model.

use crate::{model::TokenModel, TokenResult};

/// Continues `prompt` with the highest-scoring token, `count` times.
///
/// The backbone state is reset first and then warmed up with the prompt, so
/// the first generated token already sees the whole prompt.
pub fn greedy(model: &mut TokenModel, prompt: &[usize], count: usize) -> TokenResult<Vec<usize>> {
    let mut tokens = prompt.to_vec();
    let mut logits = warm_up(model, prompt)?;
    for _ in 0..count {
        let next = argmax(&logits);
        tokens.push(next);
        logits = model.forward(next)?.logits;
    }
    Ok(tokens)
}

/// Continues `prompt` with tokens drawn from the scaled distribution.
///
/// A temperature of `1.0` samples the model's own distribution; smaller values
/// sharpen it. The draws come from the model's generator, so a run stays
/// reproducible.
pub fn sample(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    temperature: f32,
) -> TokenResult<Vec<usize>> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err("temperature must be finite and positive".into());
    }
    let mut tokens = prompt.to_vec();
    let mut logits = warm_up(model, prompt)?;
    for _ in 0..count {
        let scaled: Vec<f32> = logits.iter().map(|logit| logit / temperature).collect();
        let probabilities = crate::model::softmax(&scaled);
        let mut threshold = model.next_random();
        let mut next = probabilities.len() - 1;
        for (token, probability) in probabilities.iter().enumerate() {
            threshold -= probability;
            if threshold <= 0.0 {
                next = token;
                break;
            }
        }
        tokens.push(next);
        logits = model.forward(next)?.logits;
    }
    Ok(tokens)
}

/// Feeds the prompt through the model and returns the scores after it.
fn warm_up(model: &mut TokenModel, prompt: &[usize]) -> TokenResult<Vec<f32>> {
    let (first, rest) = prompt
        .split_first()
        .ok_or("generation needs at least one prompt token")?;
    model.reset_state()?;
    let mut logits = model.forward(*first)?.logits;
    for token in rest {
        logits = model.forward(*token)?.logits;
    }
    Ok(logits)
}

/// Index of the largest score; ties go to the lowest index.
fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate().skip(1) {
        if *value > logits[best] {
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::argmax;

    #[test]
    fn ties_go_to_the_lowest_index() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-1.0]), 0);
    }
}
