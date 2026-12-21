//! Causal, fixed-size context for the Token readout.

use crate::{
    SequenceReport, TokenModel, TokenResult, TokenStep, generation::argmax, model::cross_entropy,
};
use nerva::framework::mechanism::{
    AssociativeInput, AssociativeState, KeyValueRow, LinearAssociativeMemory, Mechanism,
    MemoryState, MultiScaleMemory,
};

pub use nerva::framework::mechanism::AssociativeWriteRule;
use std::num::NonZeroUsize;

/// Fixed configuration for the diagonal state-space readout.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiScaleReadout {
    /// One retention in [0, 1] per context scale.
    pub retentions: Vec<f32>,
    /// Interpolation weight of the mean of the updated scales.
    pub mix: f32,
}

impl MultiScaleReadout {
    pub(crate) fn build(&self, width: usize) -> TokenResult<MultiScaleMemory> {
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("memory readout mix must be finite and in [0, 1]".into());
        }
        let width =
            NonZeroUsize::new(width).ok_or("memory readout requires a nonzero feature width")?;
        Ok(MultiScaleMemory::new(width, self.retentions.clone())?)
    }
}

/// Configuration for causal associative context over Token readout features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssociativeReadout {
    /// Multiplicative retention of the previous matrix, in [0, 1].
    pub retention: f32,
    /// Interpolation weight of the associative readout, in [0, 1].
    pub mix: f32,
    /// Framework rule that writes the normalized key and original value.
    pub write_rule: AssociativeWriteRule,
}

impl AssociativeReadout {
    fn build(self, width: usize) -> TokenResult<LinearAssociativeMemory> {
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("memory readout mix must be finite and in [0, 1]".into());
        }
        let width =
            NonZeroUsize::new(width).ok_or("memory readout requires a nonzero feature width")?;
        Ok(LinearAssociativeMemory::new(width, width, self.retention)?
            .with_write_rule(self.write_rule))
    }
}

pub(crate) fn mix_features(features: &mut [f32], bank: &MemoryState, mix: f32, scales: usize) {
    let width = features.len();
    let mix = f64::from(mix);
    for (index, feature) in features.iter_mut().enumerate() {
        let context = bank
            .as_ref()
            .chunks_exact(width)
            .map(|row| f64::from(row[index]))
            .sum::<f64>()
            / scales as f64;
        *feature = ((1.0 - mix) * f64::from(*feature) + mix * context) as f32;
    }
}

enum MemoryContext {
    MultiScale(MultiScaleMemory, MemoryState),
    Associative(LinearAssociativeMemory, AssociativeState),
}

/// A causal Token session with a fixed-size context state. It borrows the
/// model exclusively, so its training configuration cannot change mid-run.
pub struct TokenMemorySession<'a> {
    model: &'a mut TokenModel,
    context: Option<MemoryContext>,
    mix: f32,
}

impl TokenModel {
    /// Resets the backbone and starts a fresh multiscale context.
    pub fn memory_session(
        &mut self,
        options: MultiScaleReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let memory = options.build(self.config().readout_width)?;
        let context = if options.mix == 0.0 {
            None
        } else {
            let state = memory.initial_state()?;
            Some(MemoryContext::MultiScale(memory, state))
        };
        self.reset_state()?;
        Ok(TokenMemorySession {
            model: self,
            context,
            mix: options.mix,
        })
    }

    /// Resets the backbone and starts a fresh associative context. Each
    /// token writes its current feature vector before reading by content.
    pub fn associative_memory_session(
        &mut self,
        options: AssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let memory = options.build(self.config().readout_width)?;
        let context = if options.mix == 0.0 {
            None
        } else {
            let state = memory.initial_state()?;
            Some(MemoryContext::Associative(memory, state))
        };
        self.reset_state()?;
        Ok(TokenMemorySession {
            model: self,
            context,
            mix: options.mix,
        })
    }

    /// Mean next-token loss using a fresh memory and backbone for this sequence.
    pub fn evaluate_with_memory(
        &mut self,
        tokens: &[usize],
        options: MultiScaleReadout,
    ) -> TokenResult<SequenceReport> {
        Ok(self.evaluate_memory_suffix(tokens, options, 0)?.0)
    }

    /// Score the specified suffix after warming up the backbone and context.
    /// Returns the loss report and the number of correct greedy predictions.
    pub fn evaluate_memory_suffix(
        &mut self,
        tokens: &[usize],
        options: MultiScaleReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_memory_suffix(tokens, first_supervised_prediction)?;
        self.memory_session(options)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    /// Score a target suffix using fresh associative and backbone state.
    pub fn evaluate_associative_memory_suffix(
        &mut self,
        tokens: &[usize],
        options: AssociativeReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_memory_suffix(tokens, first_supervised_prediction)?;
        self.associative_memory_session(options)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    fn validate_memory_suffix(
        &self,
        tokens: &[usize],
        first_supervised_prediction: usize,
    ) -> TokenResult<()> {
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.vocab_size()) {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        if first_supervised_prediction >= tokens.len() - 1 {
            return Err("the sequence must contain a supervised prediction".into());
        }
        Ok(())
    }
}

impl TokenMemorySession<'_> {
    fn score_suffix(
        &mut self,
        tokens: &[usize],
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        let mut loss = 0.0;
        let mut spikes = 0;
        let mut correct = 0;
        for (index, pair) in tokens.windows(2).enumerate() {
            let step = self.forward(pair[0])?;
            spikes += step.spikes;
            if index >= first_supervised_prediction {
                loss += cross_entropy(&step.logits, pair[1]);
                correct += usize::from(argmax(&step.logits) == pair[1]);
            }
        }
        let predictions = tokens.len() - 1 - first_supervised_prediction;
        Ok((
            SequenceReport {
                tokens: predictions,
                loss: loss / predictions as f32,
                spikes,
            },
            correct,
        ))
    }

    /// Process one token, then interpolate its features with the updated
    /// context and pass them through the existing vocabulary projection.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        let mut step = self.model.forward(token)?;
        match &mut self.context {
            None => return Ok(step),
            Some(MemoryContext::MultiScale(memory, state)) => {
                let (output, next) = memory.transition(&step.features, state)?;
                mix_features(
                    &mut step.features,
                    &output,
                    self.mix,
                    memory.retentions().len(),
                );
                step.logits = self.model.project_readout_features(&step.features)?;
                *state = next;
            }
            Some(MemoryContext::Associative(memory, state)) => {
                let norm = step
                    .features
                    .iter()
                    .map(|&feature| f64::from(feature).powi(2))
                    .sum::<f64>()
                    .sqrt();
                // Unit keys bound the overlap. Zero features write a zero
                // key, so only the mechanism's retention step applies.
                let key: Vec<_> = if norm == 0.0 {
                    step.features.clone()
                } else {
                    step.features
                        .iter()
                        .map(|&x| (f64::from(x) / norm) as f32)
                        .collect()
                };
                let input = AssociativeInput {
                    query: key.clone(),
                    write: Some(KeyValueRow {
                        key,
                        value: step.features.clone(),
                    }),
                };
                let (context, next) = memory.transition(&input, state)?;
                let mix = f64::from(self.mix);
                for (feature, context) in step.features.iter_mut().zip(context) {
                    *feature =
                        ((1.0 - mix) * f64::from(*feature) + mix * f64::from(context)) as f32;
                }
                step.logits = self.model.project_readout_features(&step.features)?;
                *state = next;
            }
        }
        Ok(step)
    }

    /// Return the backbone and context to their initial dynamical values.
    pub fn reset(&mut self) -> TokenResult<()> {
        self.model.reset_state()?;
        match &mut self.context {
            Some(MemoryContext::MultiScale(memory, state)) => *state = memory.initial_state()?,
            Some(MemoryContext::Associative(memory, state)) => *state = memory.initial_state()?,
            None => {}
        }
        Ok(())
    }

    /// Scalar values in the session's context, independent of sequence length.
    pub fn stored_values(&self) -> usize {
        match &self.context {
            Some(MemoryContext::MultiScale(_, state)) => state.as_ref().len(),
            Some(MemoryContext::Associative(_, state)) => state.as_ref().len(),
            None => 0,
        }
    }
}
