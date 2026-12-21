use super::{ContextBuilder, DeclarativeReadout, Scores, SequenceModel, TokenModel};
use crate::{SequenceReport, TokenResult, generation::argmax, model::cross_entropy};
use nerva::{
    compute::{ComputeBackend, CpuCompute},
    framework::mechanism::{ExecutionMode, PlanBudget, PlanSpec, PortRegistry},
    runtime::iterative::{HaltingMode, IterativeExecution},
};
use std::{collections::BTreeMap, error::Error};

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
        let (spec, budget) = packed_context(&model, &mut registry, readout.into())?;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &spec,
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

    /// Reuse a common prefix and execute equal-length suffixes in packed waves.
    /// Each continuation inherits the prefix graph, noise and context state.
    /// Results are returned in suffix order.
    pub fn greedy_declarative_branches_packed(
        &mut self,
        prefix: &[usize],
        suffixes: &[Vec<usize>],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<Vec<usize>>> {
        let (&last, leading) = prefix.split_last().ok_or("generation needs a prefix")?;
        if prefix
            .iter()
            .chain(suffixes.iter().flatten())
            .any(|&token| token >= self.vocab_size())
        {
            return Err("generation requires vocabulary tokens".into());
        }
        if self.execution.config().halting.mode == HaltingMode::Learned {
            return Err("packed declarative inference requires built-in halting".into());
        }
        let template = self.execution.continuous_template()?;
        let (mut prefix_lane, mut backend) =
            self.packed_lanes([self.execution.noise_stream_state()])?;
        let (model, _) = self.sequence_parts();
        let mut registry = PortRegistry::default();
        let (spec, budget) = packed_context(&model, &mut registry, readout.into())?;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &spec,
            ExecutionMode::TokenInference,
            budget,
        )?;
        let mut prefix_session = plan.session().map_err(|error| error.to_string())?;
        for &token in leading {
            let features = model.packed_wave(&mut prefix_lane, [token], backend.as_mut())?;
            prefix_session
                .run(features)
                .map_err(|error| error.to_string())?;
        }
        let features = model.packed_wave(&mut prefix_lane, [last], backend.as_mut())?;
        let prefix_readout = prefix_session
            .run(features)
            .map_err(|error| error.to_string())?;
        let prefix_logits = model.readout_logits(&prefix_readout)?;
        let replay = prefix_lane[0].continuous_replay_point()?;

        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (index, suffix) in suffixes.iter().enumerate() {
            groups.entry(suffix.len()).or_default().push(index);
        }
        let mut results = vec![Vec::new(); suffixes.len()];
        for (length, indices) in groups {
            let mut lanes = indices
                .iter()
                .map(|_| template.spawn_from_replay(&replay))
                .collect::<Result<Vec<_>, _>>()?;
            let mut sessions: Vec<_> = indices.iter().map(|_| prefix_session.fork()).collect();
            let mut logits = vec![prefix_logits.clone(); indices.len()];
            for &index in &indices {
                results[index] = [prefix, suffixes[index].as_slice()].concat();
            }
            let waves = (0..length)
                .map(Some)
                .chain(std::iter::repeat_n(None, count));
            for suffix_position in waves {
                let tokens: Vec<_> = if let Some(position) = suffix_position {
                    indices
                        .iter()
                        .map(|&index| suffixes[index][position])
                        .collect()
                } else {
                    indices
                        .iter()
                        .zip(&logits)
                        .map(|(&index, row)| {
                            let token = argmax(row);
                            results[index].push(token);
                            token
                        })
                        .collect()
                };
                let features = model.packed_wave(&mut lanes, tokens, backend.as_mut())?;
                for ((session, logits), row) in sessions
                    .iter_mut()
                    .zip(&mut logits)
                    .zip(features.chunks_exact(model.width))
                {
                    let mixed = session
                        .run(row.to_vec())
                        .map_err(|error| error.to_string())?;
                    *logits = model.readout_logits(&mixed)?;
                }
            }
        }
        Ok(results)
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

fn packed_context<'a>(
    model: &SequenceModel<'a>,
    registry: &mut PortRegistry<'a, Box<dyn Error>>,
    readout: DeclarativeReadout,
) -> TokenResult<(PlanSpec, PlanBudget)> {
    let mut chain = Vec::new();
    let mut context = ContextBuilder {
        model,
        registry,
        budget: PlanBudget {
            calls: 0,
            node_visits: 1,
        },
        next_stage: 0,
    };
    context.append(readout, &mut chain, 1)?;
    Ok((PlanSpec::Sequence(chain), context.budget))
}

impl SequenceModel<'_> {
    fn packed_wave(
        &self,
        lanes: &mut [IterativeExecution],
        tokens: impl IntoIterator<Item = usize>,
        backend: &mut dyn ComputeBackend,
    ) -> TokenResult<Vec<f32>> {
        let inputs = tokens
            .into_iter()
            .map(|token| self.token_input(token))
            .collect::<TokenResult<Vec<_>>>()?;
        IterativeExecution::run_inference_batch(lanes, &inputs, backend)?;
        let raw = self.gather_readout(lanes.iter().map(IterativeExecution::outputs));
        self.normalize_readout_rows(&raw)
    }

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
