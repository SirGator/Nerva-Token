//! Causal multiscale context for the Token readout.

use crate::{SequenceReport, TokenModel, TokenResult, TokenStep, model::cross_entropy};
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
    memory: MultiScaleMemory,
    state: MemoryState,
    mix: f32,
}

impl TokenModel {
    /// Resets the backbone and starts a fresh multiscale context.
    pub fn memory_session(
        &mut self,
        options: MultiScaleReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let memory = options.build(self.config().readout_width)?;
        let state = memory.initial_state()?;
        self.reset_state()?;
        Ok(TokenMemorySession {
            model: self,
            memory,
            state,
            mix: options.mix,
        })
    }

    /// Mean next-token loss using a fresh memory and backbone for this sequence.
    pub fn evaluate_with_memory(
        &mut self,
        tokens: &[usize],
        options: MultiScaleReadout,
    ) -> TokenResult<SequenceReport> {
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.vocab_size()) {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        let mut session = self.memory_session(options)?;
        let mut loss = 0.0;
        let mut spikes = 0;
        for pair in tokens.windows(2) {
            let step = session.forward(pair[0])?;
            loss += cross_entropy(&step.logits, pair[1]);
            spikes += step.spikes;
        }
        let predictions = tokens.len() - 1;
        Ok(SequenceReport {
            tokens: predictions,
            loss: loss / predictions as f32,
            spikes,
        })
    }
}

impl TokenMemorySession<'_> {
    /// Process one token, then interpolate its features with the updated
    /// context and pass them through the existing vocabulary projection.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        let mut step = self.model.forward(token)?;
        if self.mix == 0.0 {
            return Ok(step);
        }

        let (output, next) = self.memory.transition(&step.features, &self.state)?;
        mix_features(
            &mut step.features,
            &output,
            self.mix,
            self.memory.retentions().len(),
        );
        step.logits = self.model.project_readout_features(&step.features)?;
        self.state = next;
        Ok(step)
    }

    /// Return the backbone and context to their initial dynamical values.
    pub fn reset(&mut self) -> TokenResult<()> {
        self.model.reset_state()?;
        self.state = self.memory.initial_state()?;
        Ok(())
    }

    /// Scalar values in the session's context, independent of sequence length.
    pub fn stored_values(&self) -> usize {
        self.state.as_ref().len()
    }
}
