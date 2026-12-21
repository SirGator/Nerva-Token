//! Optional causal attention over readout features in an inference session.

use std::num::NonZeroUsize;

use nerva::compute::tensor::{
    attention::{
        Attention, AttentionGradients, AttentionMask, AttentionRow, AttentionScoreMargin, KeyValueWindow, MassAttention,
        TopKAttention,
    },
    positions::Rotary,
};

use crate::{TokenModel, TokenResult, TokenStep};

pub use nerva::compute::tensor::attention::DiscardedMassBudget;

#[derive(Clone, Copy)]
pub(crate) enum AttentionSelection {
    Dense,
    Count(NonZeroUsize),
    Mass(DiscardedMassBudget),
}

impl AttentionSelection {
    pub(crate) fn count(keys: NonZeroUsize, window: NonZeroUsize) -> Self {
        if keys < window {
            Self::Count(keys)
        } else {
            Self::Dense
        }
    }
}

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
    window: KeyValueWindow,
    row: AttentionRow,
    selection: AttentionSelection,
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
        self.attention_session_selected(options, AttentionSelection::Dense)
    }

    /// Starts a causal Top-k session. Small selections can use a CUDA KV window.
    pub fn top_k_attention_session(
        &mut self,
        options: AttentionReadout,
        keys: NonZeroUsize,
    ) -> TokenResult<TokenAttentionSession<'_>> {
        self.attention_session_selected(options, AttentionSelection::count(keys, options.window))
    }

    /// Starts a fresh causal session with a discarded softmax mass budget.
    /// CUDA can keep bounded windows on the device. Larger windows
    /// use the host KV cache.
    pub fn mass_attention_session(
        &mut self,
        options: AttentionReadout,
        budget: DiscardedMassBudget,
    ) -> TokenResult<TokenAttentionSession<'_>> {
        self.attention_session_selected(options, AttentionSelection::Mass(budget))
    }

    fn attention_session_selected(
        &mut self,
        options: AttentionReadout,
        selection: AttentionSelection,
    ) -> TokenResult<TokenAttentionSession<'_>> {
        let width = self.config().readout_width;
        options.validate(width)?;
        let rotary = if options.mix != 0.0 && options.window.get() > 1 {
            options.rotary_base.map(|base| Rotary::new(width, base)).transpose()?
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let device_window = if options.mix != 0.0
            && options.window.get() > 1
            && match selection {
                AttentionSelection::Dense => true,
                AttentionSelection::Count(keys) => {
                    keys.get() <= nerva::compute::cuda::CudaAttentionWindow::MAX_TOP_K
                }
                AttentionSelection::Mass(_) => {
                    options.window.get() <= nerva::compute::cuda::CudaAttentionWindow::MAX_MASS_WINDOW
                }
            }
        {
            self.cuda_backend()
                .map(|cuda| {
                    cuda.attention_window(
                        options.window.get(),
                        width,
                        width,
                        &self.attention_relative_bias,
                    )
                })
                .transpose()?
        } else {
            None
        };
        let window = KeyValueWindow::new(options.window, width, width)?;
        self.reset_state()?;
        Ok(TokenAttentionSession {
            model: self,
            options,
            window,
            row: AttentionRow::default(),
            selection,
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
        self.forward_inner(token, None)
    }

    /// Process a token and diagnose the specified distance in the host window.
    /// No margin is returned when the key is absent or has no visible rival.
    pub fn forward_with_host_attention_margin(
        &mut self,
        token: usize,
        distance: usize,
    ) -> TokenResult<(TokenStep, Option<AttentionScoreMargin>)> {
        #[cfg(feature = "cuda")]
        if self.device_window.is_some() {
            return Err("score margins require a host attention window".into());
        }
        let mut margin = None;
        let step = self.forward_inner(token, Some((distance, &mut margin)))?;
        Ok((step, margin))
    }

    fn forward_inner(
        &mut self,
        token: usize,
        diagnostic: Option<(usize, &mut Option<AttentionScoreMargin>)>,
    ) -> TokenResult<TokenStep> {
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
            self.window.push(&key, &value)?;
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
            let device_output = self
                .device_window
                .as_mut()
                .map(|device| match self.selection {
                    AttentionSelection::Count(keys) => device.attend_top_k(query, keys),
                    AttentionSelection::Mass(budget) => device.attend_with_mass_budget(query, budget),
                    AttentionSelection::Dense => device.attend(query),
                })
                .transpose()?;
            #[cfg(not(feature = "cuda"))]
            let device_output: Option<Vec<f32>> = None;
            let context = if let Some(output) = &device_output {
                output
            } else {
                let segments = self.window.segments();
                let bias = &self.model.attention_relative_bias;
                if let Some((distance, margin)) = diagnostic {
                    *margin = AttentionRow::score_margin(query, segments.keys, bias, distance)?;
                }
                match self.selection {
                    AttentionSelection::Dense => {
                        self.row.forward(query, segments.keys, segments.values, width, bias)?
                    }
                    AttentionSelection::Count(keys) => self.row.forward_top_k(
                        query, segments.keys, segments.values, width, bias, keys,
                    )?,
                    AttentionSelection::Mass(budget) => self.row.forward_with_mass_budget(
                        query, segments.keys, segments.values, width, bias, budget,
                    )?,
                }
            };
            for (feature, &context) in step.features.iter_mut().zip(context) {
                *feature = (1.0 - mix) * *feature + mix * context;
            }
        }
        step.logits = self.model.project_readout_features(&step.features)?;
        Ok(step)
    }

    /// Number of keys contributing to the last host attention readout.
    /// Returns `None` before the first active step or for a device KV window.
    pub fn last_host_attention_keys(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if self.device_window.is_some() {
            return None;
        }
        match self.position {
            0 => None,
            _ if self.options.mix == 0.0 || self.options.window.get() == 1 => None,
            1 => Some(1),
            _ => Some(self.row.selected_key_count()),
        }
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
        (mask, relative_bias): (AttentionMask, &[f32]),
        selection: AttentionSelection,
        #[cfg(feature = "cuda")] cuda: Option<&nerva::compute::CudaCompute>,
    ) -> TokenResult<Self> {
        match selection {
            AttentionSelection::Count(keys_limit) => {
                return Ok(Self::Cpu(Attention::forward_top_k(
                    query, keys, values, width, width,
                    TopKAttention { mask, relative_bias, keys: keys_limit },
                )?));
            }
            AttentionSelection::Mass(budget) => {
                return Ok(Self::Cpu(Attention::forward_with_mass_budget(
                    query, keys, values, width, width,
                    MassAttention { mask, relative_bias, budget },
                )?));
            }
            AttentionSelection::Dense => {}
        }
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
