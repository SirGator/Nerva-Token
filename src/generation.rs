//! Autoregressive generation over a trained model.

use crate::{TokenResult, model::TokenModel};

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

impl TokenModel {
    /// Greedy generation with a vocabulary-indexed mask for one-step exits.
    /// Returns the prompt and continuation with the executed backbone steps.
    pub fn greedy_with_token_halting(
        &mut self,
        prompt: &[usize],
        count: usize,
        early: &[bool],
    ) -> TokenResult<(Vec<usize>, u64)> {
        use nerva::runtime::iterative::HaltingConfig;
        let limit = self.config().steps;
        if prompt.is_empty() || early.len() != self.vocab_size() || limit < 2 {
            return Err("token halting needs a prompt, one mask bit per token and at least two steps".into());
        }
        let previous = self.execution().config().halting;
        let full = HaltingConfig::fixed(limit);
        let short = HaltingConfig::budget(1, limit, 0);
        self.reset_state()?;
        let mut steps = 0_u64;
        let tokens = greedy_from_prompt(prompt, count, |token| {
            let halt = *early.get(token).ok_or("halt token ID exceeds vocabulary")?;
            self.use_halting(if halt { short } else { full })?;
            let result = self.forward(token)?;
            steps = steps.checked_add(u64::from(result.steps)).ok_or("generation step count overflow")?;
            Ok(result)
        });
        self.use_halting(previous)?;
        Ok((tokens?, steps))
    }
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
    forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<Vec<usize>> {
    greedy_from_logits_until(prompt, count, None, forward)
}

pub(crate) fn greedy_from_logits_until(
    prompt: &[usize],
    count: usize,
    stop: Option<usize>,
    mut forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<Vec<usize>> {
    let (&last, prefix) = prompt
        .split_last()
        .ok_or("generation needs at least one prompt token")?;
    for &token in prefix {
        forward(token)?;
    }
    let mut tokens = prompt.to_vec();
    let logits = forward(last)?;
    extend_greedy_until(&mut tokens, logits, count, stop, forward)?;
    Ok(tokens)
}

pub(crate) fn extend_greedy(
    tokens: &mut Vec<usize>,
    logits: Vec<f32>,
    count: usize,
    forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<()> {
    extend_greedy_until(tokens, logits, count, None, forward)
}

fn extend_greedy_until(
    tokens: &mut Vec<usize>,
    mut logits: Vec<f32>,
    count: usize,
    stop: Option<usize>,
    mut forward: impl FnMut(usize) -> TokenResult<Vec<f32>>,
) -> TokenResult<()> {
    for _ in 0..count {
        let next = argmax(&logits);
        tokens.push(next);
        logits = forward(next)?;
        if stop == Some(next) {
            break;
        }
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

/// Sample a text continuation while preserving one trailing ASCII space.
/// When subword tokens beginning with a space exist, the first draw may
/// consume the final prompt space as part of a longer token. Its remaining
/// text is returned as the beginning of the continuation. The draw counts
/// toward `count`. Other prompts use ordinary declarative sampling.
pub fn sample_space_boundary(
    model: &mut TokenModel,
    tokenizer: &crate::Tokenizer,
    prompt: &str,
    count: usize,
    readout: impl Into<crate::DeclarativeReadout>,
    options: SamplingOptions,
    rng: &mut crate::SplitMix64,
) -> TokenResult<String> {
    if tokenizer.vocab_size() != model.vocab_size() {
        return Err("model and tokenizer vocabulary sizes differ".into());
    }
    let encoded = tokenizer.encode(prompt)?;
    if count > 0
        && let Some(prefix) = prompt.strip_suffix(' ')
        && !prefix.is_empty()
    {
        let mask: Vec<_> = (0..tokenizer.vocab_size())
            .map(|token| tokenizer.leading_symbol(token) == Some(' '))
            .collect();
        if mask.iter().filter(|&&allowed| allowed).count() > 1 {
            let prefix = tokenizer.encode(prefix)?;
            let sampled = model.sample_declarative_inner(
                &prefix,
                count,
                readout.into(),
                options,
                rng,
                Some(&mask),
            )?;
            let text = tokenizer.decode(&sampled[prefix.len()..])?;
            return text
                .strip_prefix(' ')
                .map(str::to_owned)
                .ok_or_else(|| "sampled token did not preserve the prompt space".into());
        }
    }

    let sampled = model.sample_declarative(&encoded, count, readout, options, rng)?;
    tokenizer.decode(&sampled[encoded.len()..])
}

/// Controls for sampling from a fixed autoregressive model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    pub temperature: f32,
    /// Retain the smallest sorted prefix whose mass reaches this value.
    pub top_p: f32,
    /// Values above one reduce logits of tokens in the recent window.
    pub repetition_penalty: f32,
    pub repetition_window: usize,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 0,
        }
    }
}

impl SamplingOptions {
    /// Draw a token from finite logits using the same sampler as declarative generation.
    pub fn draw_from_logits(
        self,
        logits: &[f32],
        history: &[usize],
        rng: &mut crate::SplitMix64,
    ) -> TokenResult<usize> {
        self.validate()?;
        if logits.is_empty() || logits.iter().any(|score| !score.is_finite()) {
            return Err("sampling requires nonempty finite logits".into());
        }
        let recent = &history[history.len().saturating_sub(self.repetition_window)..];
        Ok(nucleus_draw(logits, recent, self, rng.next_f32()))
    }

    /// Checks the numeric limits shared by the runtime and command-line samplers.
    pub fn validate(self) -> TokenResult<()> {
        if !self.temperature.is_finite()
            || self.temperature <= 0.0
            || !self.top_p.is_finite()
            || self.top_p <= 0.0
            || self.top_p > 1.0
            || !self.repetition_penalty.is_finite()
            || self.repetition_penalty < 1.0
        {
            return Err("sampling requires positive temperature, top-p in (0, 1], and repetition penalty at least one".into());
        }
        Ok(())
    }
}

/// Sample using nucleus filtering and an optional recent-token penalty.
pub fn sample_with_options(
    model: &mut TokenModel,
    prompt: &[usize],
    count: usize,
    options: SamplingOptions,
) -> TokenResult<Vec<usize>> {
    options.validate()?;
    if prompt.iter().any(|&token| token >= model.vocab_size()) {
        return Err("sampling prompt contains a token outside the vocabulary".into());
    }
    let mut tokens = prompt.to_vec();
    let mut logits = warm_up(model, prompt)?;
    for _ in 0..count {
        let recent = &tokens[tokens.len().saturating_sub(options.repetition_window)..];
        let next = nucleus_draw(&logits, recent, options, model.next_random());
        tokens.push(next);
        logits = model.forward(next)?.logits;
    }
    Ok(tokens)
}

pub(crate) fn nucleus_draw(
    logits: &[f32],
    recent: &[usize],
    options: SamplingOptions,
    draw: f32,
) -> usize {
    let factor = f64::from(options.repetition_penalty);
    let mut ranked: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(index, &logit)| {
            let mut score = f64::from(logit);
            if recent.contains(&index) {
                score = if score < 0.0 {
                    score * factor
                } else {
                    score / factor
                };
            }
            (index, score)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max = ranked[0].1;
    let temperature = f64::from(options.temperature);
    for (_, score) in &mut ranked {
        *score = ((*score - max) / temperature).exp();
    }
    let target = f64::from(options.top_p) * ranked.iter().map(|(_, weight)| weight).sum::<f64>();
    let mut retained_mass = 0.0;
    let mut retained_count = 0;
    for (_, weight) in &ranked {
        retained_mass += weight;
        retained_count += 1;
        if retained_mass >= target {
            break;
        }
    }
    let mut threshold = f64::from(draw) * retained_mass;
    for &(token, weight) in &ranked[..retained_count] {
        threshold -= weight;
        if threshold <= 0.0 {
            return token;
        }
    }
    ranked[retained_count - 1].0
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
    use super::{SamplingOptions, argmax, greedy_from_logits_until, nucleus_draw};

    #[test]
    fn token_halting_generation_matches_fixed_controls() -> crate::TokenResult<()> {
        use nerva::runtime::iterative::HaltingConfig;
        let size = crate::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let mut model = crate::TokenModel::from_size_with_seed(size, 37)?.into_model();
        let short = HaltingConfig::budget(1, 2, 0);
        for (mask, policy, steps) in [(false, HaltingConfig::fixed(2), 10), (true, short, 5)] {
            model.use_halting(policy)?;
            let expected = super::greedy(&mut model, &[1, 2], 3)?;
            model.use_halting(HaltingConfig::fixed(2))?;
            let actual = model.greedy_with_token_halting(&[1, 2], 3, &[mask; 4])?;
            assert_eq!(actual, (expected, steps));
            assert_eq!(model.execution().config().halting, HaltingConfig::fixed(2));
        }
        Ok(())
    }

    #[test]
    fn greedy_stop_is_consumed_and_the_limit_bounds_an_unfinished_sequence() {
        let mut consumed = Vec::new();
        let generated = greedy_from_logits_until(&[0], 5, Some(2), |token| {
            consumed.push(token);
            Ok(if token == 0 {
                vec![0.0, 1.0, 0.0]
            } else {
                vec![0.0, 0.0, 1.0]
            })
        })
        .unwrap();
        assert_eq!(generated, [0, 1, 2]);
        assert_eq!(consumed, generated);
        let limited = greedy_from_logits_until(&[0], 2, Some(1), |_| Ok(vec![1.0, 0.0])).unwrap();
        assert_eq!(limited, [0, 0, 0]);
    }

    #[test]
    fn ties_go_to_the_lowest_index() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-1.0]), 0);
    }

    #[test]
    fn nucleus_sampling_respects_cutoff_penalty_and_temperature() {
        let options = SamplingOptions {
            top_p: 0.5,
            ..SamplingOptions::default()
        };
        assert_eq!(nucleus_draw(&[3.0, 1.0, -1.0], &[], options, 0.99), 0);
        let penalty = SamplingOptions {
            repetition_penalty: 3.0,
            ..options
        };
        assert_eq!(nucleus_draw(&[3.0, 2.0], &[0], penalty, 0.99), 1);
        let cold = SamplingOptions {
            temperature: f32::MIN_POSITIVE,
            ..options
        };
        assert_eq!(nucleus_draw(&[f32::MAX, -f32::MAX], &[], cold, 0.99), 0);
        assert_eq!(nucleus_draw(&[0.0, 0.0], &[], options, 0.99), 0);
    }
}
