//! Optional adaptive training of cell parameters. The shared graph
//! optimizer and the serialized inference representation stay unchanged.
use super::*;
use nerva::training::CellAdam;

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct CellTraining {
    bias: Option<(f32, CellAdam)>,
    memory: Option<(f32, CellAdam)>,
}

type Coefficients = BTreeMap<NeuronId, f32>;
type History = Option<(f32, CellAdam)>;

pub(super) struct CellUpdate {
    pub biases: Coefficients,
    pub memories: Coefficients,
    pub history: Option<Box<CellTraining>>,
}

impl CellTraining {
    fn valid(&self, step: u64, base: f32, bias: &Coefficients, memory: &Coefficients) -> bool {
        let valid = |state: &History, values: &Coefficients| {
            state.as_ref().is_none_or(|(ratio, h)| {
                !values.is_empty() && optimizer(base * ratio).is_ok() && h.compatible(values, step)
            })
        };
        (self.bias.is_some() || self.memory.is_some())
            && valid(&self.bias, bias)
            && valid(&self.memory, memory)
    }

    pub(super) fn compatible(&self, c: &TokenTrainingCheckpoint) -> bool {
        !c.inference
            && self.valid(
                c.graph.step,
                c.config.backbone_learning_rate,
                &c.bias_offsets,
                &c.memory_offsets,
            )
    }

    pub(super) fn retain(&mut self, execution: &IterativeExecution) {
        if let Some((_, h)) = &mut self.bias {
            h.retain(|id| execution.continuous_bias_offsets().contains_key(&id));
        }
        if let Some((_, h)) = &mut self.memory {
            h.retain(|id| execution.continuous_memory_offsets().contains_key(&id));
        }
    }
}

impl NeuralTokenModel {
    /// Configured AdamW rate factors in (bias, memory) order, excluding moments.
    pub fn cell_adam_factors(&self) -> (Option<f32>, Option<f32>) {
        let Some(history) = &self.inner.cell_training else {
            return (None, None);
        };
        (
            history.bias.as_ref().map(|x| x.0),
            history.memory.as_ref().map(|x| x.0),
        )
    }

    /// Start a new training schedule from a training checkpoint, preserving
    /// learned parameters, graph, port order and cell optimizer choices.
    /// Both graph and cell moments start empty. The caller installs the
    /// new schedule. Use `from_checkpoint` for an exact continuation instead.
    pub fn for_relearning(checkpoint: &NeuralTokenCheckpoint) -> TokenResult<Self> {
        let mut model = Self::from_checkpoint(checkpoint)?;
        model.inner.graph_optimizer = optimizer(model.inner.config.backbone_learning_rate)?;
        model.inner.phase = None;
        if model.inner.cell_training.is_some() {
            let (bias, memory) = model.cell_adam_factors();
            model.use_cell_adam(bias, memory)?;
        }
        Ok(model)
    }

    /// Select AdamW independently for trainable intrinsic bias and memory
    /// offsets. Each factor multiplies the current phase's graph rate.
    /// None keeps plain SGD for the corresponding property. Configure after
    /// creating the desired offsets and before the first graph update.
    pub fn use_cell_adam(&mut self, bias: Option<f32>, memory: Option<f32>) -> TokenResult<()> {
        let m = &mut self.inner;
        if m.inference || m.graph_optimizer.steps() != 0 {
            return Err("select the cell optimizer before training".into());
        }
        let history = CellTraining {
            bias: bias.map(|rate| (rate, CellAdam::default())),
            memory: memory.map(|rate| (rate, CellAdam::default())),
        };
        if !history.valid(
            0,
            m.config.backbone_learning_rate,
            m.execution.continuous_bias_offsets(),
            m.execution.continuous_memory_offsets(),
        ) {
            return Err("expected positive AdamW factors for enabled cell parameters".into());
        }
        m.cell_training = Some(Box::new(history));
        Ok(())
    }

    /// Count of learned cell coefficients with optimizer state and payload
    /// of their moment arrays. Frozen inference exports omit both arrays.
    pub fn cell_optimizer_storage(&self) -> (usize, usize) {
        let Some(h) = &self.inner.cell_training else {
            return (0, 0);
        };
        [&h.bias, &h.memory]
            .into_iter()
            .flatten()
            .fold((0, 0), |(n, b), (_, s)| (n + s.len(), b + s.bytes()))
    }
}

impl TokenModel {
    pub(super) fn updated_cells(&self, batch: &Batch, rate: f32) -> TokenResult<CellUpdate> {
        let rows = self.execution.neuron_ids();
        let clip = self.config.gradient_clip;
        let update = |values: &Coefficients,
                      gradients: &[f32],
                      history: Option<&(f32, CellAdam)>|
         -> TokenResult<(Coefficients, History)> {
            if let Some((factor, state)) = history {
                let (values, next) =
                    state.propose(&optimizer(rate * factor)?, rows, values, gradients, clip)?;
                Ok((values, Some((*factor, next))))
            } else {
                Ok((updated_offsets(values, rows, gradients, rate, clip), None))
            }
        };
        let old = self.cell_training.as_deref();
        let (biases, bias) = update(
            self.execution.continuous_bias_offsets(),
            &batch.bias_rows,
            old.and_then(|h| h.bias.as_ref()),
        )?;
        let (memories, memory) = update(
            self.execution.continuous_memory_offsets(),
            &batch.memory_rows,
            old.and_then(|h| h.memory.as_ref()),
        )?;
        Ok(CellUpdate {
            biases,
            memories,
            history: old.map(|_| Box::new(CellTraining { bias, memory })),
        })
    }
}
