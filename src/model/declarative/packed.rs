use super::{ContextBuilder, DeclarativeReadout, Scores, SequenceModel, TokenModel};
use crate::{SequenceReport, TokenResult, generation::argmax, model::cross_entropy};
use nerva::{
    compute::{ComputeBackend, CpuCompute},
    framework::mechanism::{ExecutionMode, PlanBudget, PlanSpec, PortRegistry},
    runtime::iterative::{HaltingMode, InferenceReport, IterativeExecution},
};
use std::{error::Error, time::{Duration, Instant}};

/// Work observed during packed generation, including the shared prefix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedGenerationProfile {
    /// Number of packed token waves submitted to the backbone.
    pub token_waves: usize,
    /// Number of actual token transitions summed across active lanes.
    pub token_transitions: usize,
    /// Number of internal iterations summed across lanes.
    pub lane_iterations: u64,
    /// Sum of the maximum lane iteration count in each wave.
    pub packed_iterations: u64,
    /// Largest number of active lanes submitted in a single wave.
    pub peak_active_lanes: usize,
    /// Elapsed time in packed backbone transitions and feature preparation.
    pub backbone_time: Duration,
    /// Elapsed time computing vocabulary logits on the host.
    pub output_projection_time: Duration,
    /// Number of vocabulary projections evaluated.
    pub output_projections: usize,
}

impl PackedGenerationProfile {
    fn record(&mut self, reports: &[InferenceReport]) {
        self.token_waves += 1;
        self.token_transitions += reports.len();
        self.peak_active_lanes = self.peak_active_lanes.max(reports.len());
        let mut longest = 0;
        for report in reports {
            longest = longest.max(report.steps);
            self.lane_iterations += u64::from(report.steps);
        }
        self.packed_iterations += u64::from(longest);
    }
}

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

    /// Reuse a common prefix and execute active continuations in packed waves.
    /// Each continuation inherits the prefix graph, noise and context state.
    /// Results are returned in suffix order.
    pub fn greedy_declarative_branches_packed(
        &mut self,
        prefix: &[usize],
        suffixes: &[Vec<usize>],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<Vec<usize>>> {
        self.greedy_declarative_branches_packed_inner(prefix, suffixes, count, readout.into(), None)
    }

    /// Generate packed continuations and report observed token and graph work.
    pub fn greedy_declarative_branches_packed_profiled(
        &mut self,
        prefix: &[usize],
        suffixes: &[Vec<usize>],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<(Vec<Vec<usize>>, PackedGenerationProfile)> {
        let mut profile = PackedGenerationProfile::default();
        let results = self.greedy_declarative_branches_packed_inner(
            prefix,
            suffixes,
            count,
            readout.into(),
            Some(&mut profile),
        )?;
        Ok((results, profile))
    }

    fn greedy_declarative_branches_packed_inner(
        &mut self,
        prefix: &[usize],
        suffixes: &[Vec<usize>],
        count: usize,
        readout: DeclarativeReadout,
        mut profile: Option<&mut PackedGenerationProfile>,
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
        let (spec, budget) = packed_context(&model, &mut registry, readout)?;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &spec,
            ExecutionMode::TokenInference,
            budget,
        )?;
        let mut prefix_session = plan.session().map_err(|error| error.to_string())?;
        for &token in leading {
            let features = model.packed_wave(
                &mut prefix_lane,
                [token],
                backend.as_mut(),
                profile.as_deref_mut(),
            )?;
            prefix_session
                .run(features)
                .map_err(|error| error.to_string())?;
        }
        let features = model.packed_wave(
            &mut prefix_lane,
            [last],
            backend.as_mut(),
            profile.as_deref_mut(),
        )?;
        let prefix_readout = prefix_session
            .run(features)
            .map_err(|error| error.to_string())?;
        let prefix_logits = if count > 0 && suffixes.iter().any(Vec::is_empty) {
            model.profiled_readout_logits(&prefix_readout, profile.as_deref_mut())?
        } else {
            Vec::new()
        };
        let replay = prefix_lane[0].continuous_replay_point()?;

        let mut results: Vec<_> = suffixes
            .iter()
            .map(|suffix| [prefix, suffix.as_slice()].concat())
            .collect();
        let mut lanes = Vec::new();
        let mut active = Vec::new();
        for (index, suffix) in suffixes.iter().enumerate() {
            let steps = suffix
                .len()
                .checked_add(count)
                .ok_or("generation length overflows")?;
            if steps > 0 {
                lanes.push(template.spawn_from_replay(&replay)?);
                active.push((index, steps, prefix_session.fork(), prefix_logits.clone()));
            }
        }
        let mut position = 0;
        while !active.is_empty() {
            let tokens = active.iter().map(|(index, _, _, logits)| {
                if let Some(&token) = suffixes[*index].get(position) {
                    token
                } else {
                    let token = argmax(logits);
                    results[*index].push(token);
                    token
                }
            });
            let features =
                model.packed_wave(&mut lanes, tokens, backend.as_mut(), profile.as_deref_mut())?;
            position += 1;
            for (lane, row) in features.chunks_exact(model.width).enumerate().rev() {
                let (index, steps, session, logits) = &mut active[lane];
                let mixed = session
                    .run(row.to_vec())
                    .map_err(|error| error.to_string())?;
                if *steps == position {
                    active.swap_remove(lane);
                    lanes.swap_remove(lane);
                } else if position >= suffixes[*index].len() {
                    // The next token is generated. Forced prompt tokens need only recurrent state.
                    *logits = model.profiled_readout_logits(&mixed, profile.as_deref_mut())?;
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
    fn profiled_readout_logits(
        &self,
        features: &[f32],
        profile: Option<&mut PackedGenerationProfile>,
    ) -> TokenResult<Vec<f32>> {
        let Some(profile) = profile else {
            return self.readout_logits(features);
        };
        let start = Instant::now();
        let logits = self.readout_logits(features)?;
        profile.output_projections += 1;
        profile.output_projection_time += start.elapsed();
        Ok(logits)
    }

    fn packed_wave(
        &self,
        lanes: &mut [IterativeExecution],
        tokens: impl IntoIterator<Item = usize>,
        backend: &mut dyn ComputeBackend,
        profile: Option<&mut PackedGenerationProfile>,
    ) -> TokenResult<Vec<f32>> {
        let started = profile.as_ref().map(|_| Instant::now());
        let inputs = tokens
            .into_iter()
            .map(|token| self.token_input(token))
            .collect::<TokenResult<Vec<_>>>()?;
        let reports = IterativeExecution::run_inference_batch(lanes, &inputs, backend)?;
        let raw = self.gather_readout(lanes.iter().map(IterativeExecution::outputs));
        let features = self.normalize_readout_rows(&raw)?;
        if let (Some(profile), Some(started)) = (profile, started) {
            profile.backbone_time += started.elapsed();
            profile.record(&reports);
        }
        Ok(features)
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

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::runtime::iterative::HaltReason;

    #[test]
    fn generation_profile_counts_mixed_halting_depths() {
        let report = |steps| InferenceReport {
            steps,
            halt: HaltReason::Converged,
            spikes: 0,
            updates: 0,
        };
        let mut profile = PackedGenerationProfile::default();
        profile.record(&[report(1), report(4), report(2)]);
        profile.record(&[report(3)]);
        assert_eq!(
            profile,
            PackedGenerationProfile {
                token_waves: 2,
                token_transitions: 4,
                lane_iterations: 10,
                packed_iterations: 7,
                peak_active_lanes: 3,
                ..PackedGenerationProfile::default()
            }
        );
    }
}
