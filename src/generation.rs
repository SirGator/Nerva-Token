//! Autoregressive generation over a trained model.

use crate::{model::TokenModel, TokenResult};

/// Continues `prompt` with the highest-scoring token, `count` times.
///
/// The backbone state is reset first and then warmed up with the prompt, so
/// the first generated token already sees the whole prompt.
pub fn greedy(model: &mut TokenModel, prompt: &[usize], count: usize) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    model.reset_state()?;
    greedy_from_prompt(prompt, count, |token| model.forward(token))
}

/// Greedy generation with a session-local causal attention window.
pub fn greedy_with_attention(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::AttentionReadout,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.attention_session(options)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

/// Greedy generation with Top-k selection in the causal attention window.
pub fn greedy_with_top_k_attention(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::AttentionReadout,
    keys: std::num::NonZeroUsize,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.top_k_attention_session(options, keys)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

/// Greedy generation with a causal, query-dependent key budget.
pub fn greedy_with_mass_attention(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::AttentionReadout,
    budget: crate::DiscardedMassBudget,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.mass_attention_session(options, budget)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

/// Greedy generation with a session-local multiscale readout.
pub fn greedy_with_memory(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::MultiScaleReadout,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.memory_session(options)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

/// Greedy generation with a session-local associative readout.
pub fn greedy_with_associative_memory(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::AssociativeReadout,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.associative_memory_session(options)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

/// Greedy generation with projected keys and an associative context.
pub fn greedy_with_projected_associative_memory(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: crate::AssociativeReadout,
    key_projection: impl Into<crate::AssociativeKeyProjection>,
) -> TokenResult<Vec<usize>> {
    if prompt.is_empty() {
        return Err("generation needs at least one prompt token".into());
    }
    let mut session = model.projected_associative_memory_session(options, key_projection)?;
    greedy_from_prompt(prompt, count, |token| session.forward(token))
}

fn greedy_from_prompt(
    prompt: &[usize],
    count: usize,
    mut forward: impl FnMut(usize) -> TokenResult<crate::TokenStep>,
) -> TokenResult<Vec<usize>> {
    greedy_from_logits(prompt, count, |token| Ok(forward(token)?.logits))
}

pub(crate) fn greedy_from_logits(
    prompt: &[usize],
    count: usize,
    mut forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<Vec<usize>> {
    let (&last, prefix) = prompt.split_last().ok_or("generation needs at least one prompt token")?;
    for &token in prefix {
        forward(token)?;
    }
    let mut tokens = prompt.to_vec();
    let logits = forward(last)?;
    extend_greedy(&mut tokens, logits, count, forward)?;
    Ok(tokens)
}

pub(crate) fn extend_greedy(
    tokens: &mut Vec<usize>,
    mut logits: Vec<f32>,
    count: usize,
    mut forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<()> {
    for _ in 0..count {
        let next = argmax(&logits);
        tokens.push(next);
        logits = forward(next)?;
    }
    Ok(())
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
pub(crate) fn argmax(logits: &[f32]) -> usize {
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
