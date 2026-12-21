use super::{ContextBuilder, DeclarativeReadout, Scores, SequenceModel, TokenModel};
use crate::{SequenceReport, TokenResult, generation::argmax, model::cross_entropy};
use nerva::{
    compute::{ComputeBackend, CpuCompute},
    framework::mechanism::{ExecutionMode, PlanBudget, PlanSpec, PortRegistry},
    runtime::iterative::{HaltingMode, IterativeExecution},
};
use std::error::Error;

impl TokenModel {
    /// Evaluate sequences using packed backbone steps and independent declarative
    /// context sessions. Each lane uses the same seed as serial declarative scoring.
    pub fn evaluate_declarative_batch_packed(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<(SequenceReport, usize)>> {
        for sequence in sequences {
            self.validate_prediction_suffix(sequence, first_supervised_prediction)?;
        }
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        if self.execution.config().halting.mode == HaltingMode::Learned {
            return Err("packed declarative inference requires built-in halting".into());
        }
        let noise_seed = self.execution.noise_stream_state();
        let (lanes, mut backend) =
            self.packed_lanes(std::iter::repeat_n(noise_seed, sequences.len()))?;
        let (model, _) = self.sequence_parts();
        let mut registry: PortRegistry<'_, Box<dyn Error>> = PortRegistry::default();
        let mut chain = Vec::new();
        let mut context = ContextBuilder {
            model: &model,
            registry: &mut registry,
            budget: PlanBudget {
                calls: 0,
                node_visits: 1,
            },
            next_stage: 0,
        };
        context.append(readout.into(), &mut chain, 1)?;
        let budget = context.budget;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        let mut sessions = (0..sequences.len())
            .map(|_| plan.session().map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut reports: Vec<Scores> = vec![
            (
                SequenceReport {
                    tokens: 0,
                    loss: 0.0,
                    spikes: 0
                },
                0
            );
            sequences.len()
        ];
        model.visit_packed_features(
            sequences,
            lanes,
            backend.as_mut(),
            |index, position, features, spikes| {
                let mixed = sessions[index]
                    .run(features.to_vec())
                    .map_err(|error| error.to_string())?;
                let (report, hits) = &mut reports[index];
                report.spikes += spikes;
                if position >= first_supervised_prediction {
                    let logits = model.readout_logits(&mixed)?;
                    let target = sequences[index][position + 1];
                    report.loss += cross_entropy(&logits, target);
                    report.tokens += 1;
                    *hits += usize::from(argmax(&logits) == target);
                }
                Ok(())
            },
        )?;
        for (report, _) in &mut reports {
            report.loss /= report.tokens as f32;
        }
        Ok(reports)
    }

    pub(in crate::model) fn packed_lanes(
        &self,
        seeds: impl IntoIterator<Item = u64>,
    ) -> TokenResult<(Vec<IterativeExecution>, Box<dyn ComputeBackend>)> {
        let template = self.execution.continuous_template()?;
        let lanes = seeds
            .into_iter()
            .map(|seed| template.spawn(seed))
            .collect::<Result<_, _>>()?;
        let backend: Box<dyn ComputeBackend> = Box::new(CpuCompute);
        #[cfg(feature = "cuda")]
        let backend = match &self.cuda {
            Some(cuda) => Box::new(cuda.clone()),
            None => backend,
        };
        Ok((lanes, backend))
    }
}

impl SequenceModel<'_> {
    /// Visit token features in waves, retaining each active lane's original
    /// sequence index even when a shorter lane finishes.
    pub(in crate::model) fn visit_packed_features(
        &self,
        sequences: &[Vec<usize>],
        mut lanes: Vec<IterativeExecution>,
        backend: &mut dyn ComputeBackend,
        mut visit: impl FnMut(usize, usize, &[f32], usize) -> TokenResult<()>,
    ) -> TokenResult<()> {
        let mut active: Vec<usize> = (0..sequences.len()).collect();
        let mut position = 0;
        while !active.is_empty() {
            let inputs = active
                .iter()
                .map(|&index| self.token_input(sequences[index][position]))
                .collect::<TokenResult<Vec<_>>>()?;
            let steps = IterativeExecution::run_inference_batch(&mut lanes, &inputs, backend)?;
            let raw = self.gather_readout(lanes.iter().map(IterativeExecution::outputs));
            let features = self.normalize_readout_rows(&raw)?;
            for ((&index, step), features) in active
                .iter()
                .zip(steps)
                .zip(features.chunks_exact(self.width))
            {
                visit(index, position, features, step.spikes)?;
            }
            position += 1;
            for lane in (0..active.len()).rev() {
                if position + 1 == sequences[active[lane]].len() {
                    active.swap_remove(lane);
                    lanes.swap_remove(lane);
                }
            }
        }
        Ok(())
    }
}
