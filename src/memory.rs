//! Causal multiscale context for the Token readout.

use crate::{
    SequenceReport, TokenModel, TokenResult, TokenStep, generation::argmax, model::cross_entropy,
};
use nerva::framework::mechanism::{Mechanism, MemoryState, MultiScaleMemory};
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

/// A causal Token session with a fixed-size context state. It borrows the
/// model exclusively, so its training configuration cannot change mid-run.
pub struct TokenMemorySession<'a> {
    model: &'a mut TokenModel,
    context: Option<(MultiScaleMemory, MemoryState)>,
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
            Some((memory, state))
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
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.vocab_size()) {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        if first_supervised_prediction >= tokens.len() - 1 {
            return Err("the sequence must contain a supervised prediction".into());
        }
        let mut session = self.memory_session(options)?;
        let mut loss = 0.0;
        let mut spikes = 0;
        let mut correct = 0;
        for (index, pair) in tokens.windows(2).enumerate() {
            let step = session.forward(pair[0])?;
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
}

impl TokenMemorySession<'_> {
    /// Process one token, then interpolate its features with the updated
    /// context and pass them through the existing vocabulary projection.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        let mut step = self.model.forward(token)?;
        let Some((memory, state)) = &mut self.context else {
            return Ok(step);
        };

        let (output, next) = memory.transition(&step.features, state)?;
        mix_features(
            &mut step.features,
            &output,
            self.mix,
            memory.retentions().len(),
        );
        step.logits = self.model.project_readout_features(&step.features)?;
        *state = next;
        Ok(step)
    }

    /// Return the backbone and context to their initial dynamical values.
    pub fn reset(&mut self) -> TokenResult<()> {
        self.model.reset_state()?;
        if let Some((memory, state)) = &mut self.context {
            *state = memory.initial_state()?;
        }
        Ok(())
    }

    /// Scalar values in the session's context, independent of sequence length.
    pub fn stored_values(&self) -> usize {
        self.context
            .as_ref()
            .map_or(0, |(_, state)| state.as_ref().len())
    }
}
