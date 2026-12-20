//! Optional causal attention over readout features in an inference session.

use std::num::NonZeroUsize;

use nerva::compute::tensor::{
    attention::{Attention, AttentionGradients, AttentionMask, AttentionRow},
    positions::Rotary,
};

use crate::{TokenModel, TokenResult, TokenStep};

/// Settings for a causal attention residual on the readout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionReadout {
    /// Maximum number of readout rows visible to the current token.
    pub window: NonZeroUsize,
    /// Interpolation weight of the attention result, in [0, 1].
    pub mix: f32,
    /// Optional RoPE frequency base for query and key rows.
    pub rotary_base: Option<f64>,
}

impl AttentionReadout {
    pub(crate) fn validate(self, width: usize) -> TokenResult<()> {
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("attention mix must be finite and in [0, 1]".into());
        }
        self.window
            .get()
            .checked_mul(width)
            .ok_or("attention window size overflows")?;
        if self
            .rotary_base
            .is_some_and(|base| !base.is_finite() || base <= 1.0 || width % 2 != 0)
        {
            return Err(
                "rotary attention requires an even readout width and a finite base above one"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Learned diagonal query, key and value projections, in that order.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct AttentionScales(pub(crate) [Vec<f32>; 3]);

impl AttentionScales {
    pub(crate) fn filled(width: usize, value: f32) -> Self {
        Self(std::array::from_fn(|_| vec![value; width]))
    }

    pub(crate) fn validate(&self, width: usize) -> TokenResult<()> {
        if self.0.iter().any(|row| row.len() != width || row.iter().any(|x| !x.is_finite())) {
            return Err("invalid attention projection scales".into());
        }
        Ok(())
    }
}

pub(crate) fn project(
    input: &[f32],
    scales: Option<&AttentionScales>,
    channel: usize,
) -> Vec<f32> {
    match scales {
        Some(scales) => input.iter().zip(scales.0[channel].iter().cycle())
            .map(|(value, scale)| value * scale).collect(),
        None => input.to_vec(),
    }
}

/// Incremental inference state for an attention-augmented readout. The
/// backbone carries its recurrent state across steps. The attention cache
/// contains only the newest rows of this session.
pub struct TokenAttentionSession<'a> {
    model: &'a mut TokenModel,
    options: AttentionReadout,
    keys: Vec<f32>,
    values: Vec<f32>,
    row: AttentionRow,
    #[cfg(feature = "cuda")]
    device_window: Option<nerva::compute::cuda::CudaAttentionWindow>,
    position: usize,
    rotary: Option<Rotary>,
}

impl TokenModel {
    /// Resets the backbone and starts a fresh causal attention session.
    pub fn attention_session(
        &mut self,
        options: AttentionReadout,
    ) -> TokenResult<TokenAttentionSession<'_>> {
        let width = self.config().readout_width;
        options.validate(width)?;
        let rotary = if options.mix != 0.0 && options.window.get() > 1 {
            options.rotary_base.map(|base| Rotary::new(width, base)).transpose()?
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let device_window = if options.mix != 0.0 && options.window.get() > 1 {
            self.cuda_backend().map(|cuda| cuda.attention_window(
                options.window.get(), width, width, &self.attention_relative_bias,
            )).transpose()?
        } else {
            None
        };
        self.reset_state()?;
        Ok(TokenAttentionSession {
            model: self,
            options,
            keys: Vec::new(),
            values: Vec::new(),
            row: AttentionRow::default(),
            #[cfg(feature = "cuda")]
            device_window,
            position: 0,
            rotary,
        })
    }
}

impl TokenAttentionSession<'_> {
    /// Processes a token and projects the contextualized readout to logits.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        let next = self
            .position
            .checked_add(1)
            .ok_or("attention position overflows")?;
        let mut step = self.model.forward(token)?;
        let width = step.features.len();
        if self.options.mix == 0.0 || self.options.window.get() == 1 {
            self.position = next;
            return Ok(step);
        }

        let scales = self.model.attention_scales.as_ref();
        let mut key = project(&step.features, scales, 1);
        let value = project(&step.features, scales, 2);
        if let Some(rotary) = &self.rotary {
            key = rotary.forward(&key, self.position)?;
        }

        let window = self.options.window.get();
        let slot = (self.position % window) * width;
        let mix = self.options.mix;
        let query = if self.position != 0 && scales.is_some() {
            let query = project(&step.features, scales, 0);
            Some(if let Some(rotary) = &self.rotary {
                rotary.forward(&query, self.position)?
            } else {
                query
            })
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let on_device = if let Some(device) = &mut self.device_window {
            device.push(&key, &value)?;
            true
        } else {
            false
        };
        #[cfg(not(feature = "cuda"))]
        let on_device = false;
        if !on_device {
            if self.position < window {
                self.keys.extend_from_slice(&key);
                self.values.extend_from_slice(&value);
            } else {
                self.keys[slot..slot + width].copy_from_slice(&key);
                self.values[slot..slot + width].copy_from_slice(&value);
            }
        }
        let first = self.position == 0;
        self.position = next;
        if first {
            if scales.is_none() {
                return Ok(step);
            }
            // The sole visible value has softmax weight one.
            for (feature, context) in step.features.iter_mut().zip(value) {
                *feature = (1.0 - mix) * *feature + mix * context;
            }
        } else {
            let query = query.as_deref().unwrap_or(&key);
            #[cfg(feature = "cuda")]
            let device_output = self.device_window.as_mut()
                .map(|device| device.attend(query)).transpose()?;
            #[cfg(not(feature = "cuda"))]
            let device_output: Option<Vec<f32>> = None;
            let context = if let Some(output) = &device_output {
                output
            } else {
                let split = if next >= window { (next % window) * width } else { 0 };
                let (newest, oldest) = self.keys.split_at(split);
                let keys = [oldest, newest];
                let (newest, oldest) = self.values.split_at(split);
                let values = [oldest, newest];
                self.row.forward(query, keys, values, width, &self.model.attention_relative_bias)?
            };
            for (feature, &context) in step.features.iter_mut().zip(context) {
                *feature = (1.0 - mix) * *feature + mix * context;
            }
        }
        step.logits = self.model.project_readout_features(&step.features)?;
        Ok(step)
    }

    /// Number of processed token positions in the configured window.
    pub fn cached_tokens(&self) -> usize {
        self.position.min(self.options.window.get())
    }
}

pub(crate) enum ReadoutAttention<'a> {
    Cpu(Attention<'a>),
    #[cfg(feature = "cuda")]
    Cuda(nerva::compute::cuda::CudaAttention),
}

impl<'a> ReadoutAttention<'a> {
    pub(crate) fn forward(
        query: &'a [f32],
        keys: &'a [f32],
        values: &'a [f32],
        width: usize,
        mask: AttentionMask,
        relative_bias: &[f32],
        #[cfg(feature = "cuda")] cuda: Option<&nerva::compute::CudaCompute>,
    ) -> TokenResult<Self> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = cuda {
            return Ok(Self::Cuda(cuda.attention_with_score_bias(
                query, keys, values, width, width, mask, relative_bias,
            )?));
        }
        Ok(Self::Cpu(Attention::forward_with_score_bias(
            query, keys, values, width, width, mask, relative_bias,
        )?))
    }

    pub(crate) fn output(&self) -> &[f32] {
        match self {
            Self::Cpu(tape) => tape.output(),
            #[cfg(feature = "cuda")]
            Self::Cuda(tape) => tape.output(),
        }
    }

    pub(crate) fn backward(&self, seed: &[f32]) -> TokenResult<(AttentionGradients, Vec<f32>)> {
        Ok(match self {
            Self::Cpu(tape) => tape.backward_with_relative_bias(seed)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(tape) => tape.backward_with_relative_bias(seed)?,
        })
    }
}
