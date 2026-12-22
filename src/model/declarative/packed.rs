use super::{ContextBuilder, DeclarativeReadout, Scores, SequenceModel, TokenModel};
use crate::{SequenceReport, TokenResult, generation::argmax, model::cross_entropy};
use nerva::{
    compute::{ComputeBackend, CpuCompute},
    framework::mechanism::{ExecutionMode, PlanBudget, PlanSpec, PortRegistry},
    runtime::iterative::{HaltingMode, InferenceReport, IterativeExecution},
};
use std::{
    error::Error,
    rc::Rc,
    time::{Duration, Instant},
};
#[cfg(feature = "cuda")]
use {nerva::compute::cuda::CudaInferenceProjection, std::num::NonZeroUsize};

fn score_readout((report, hits): &mut Scores, logits: &[f32], target: usize) {
    report.loss += cross_entropy(logits, target);
    report.tokens += 1;
    *hits += usize::from(argmax(logits) == target);
}

#[cfg(feature = "cuda")]
fn score_projected_rows(
    projection: &mut CudaInferenceProjection,
    width: usize,
    features: &mut Vec<f32>,
    targets: &mut Vec<(usize, usize)>,
    reports: &mut [Scores],
) -> TokenResult<()> {
    if !targets.is_empty() {
        let logits = projection.project(features)?;
        for ((index, target), row) in targets.drain(..).zip(logits.chunks_exact(width)) {
            score_readout(&mut reports[index], row, target);
        }
        features.clear();
    }
    Ok(())
}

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
        self.evaluate_declarative_batch_packed_inner(sequences, first_supervised_prediction, readout.into(), None)
    }

    /// Evaluate packed sequences and measure work from the actual backend reports.
    pub fn evaluate_declarative_batch_packed_profiled(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<(Vec<(SequenceReport, usize)>, PackedGenerationProfile)> {
        let mut profile = PackedGenerationProfile::default();
        let scores = self.evaluate_declarative_batch_packed_inner(
            sequences, first_supervised_prediction, readout.into(), Some(&mut profile),
        )?;
        Ok((scores, profile))
    }

    fn evaluate_declarative_batch_packed_inner(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: DeclarativeReadout,
        mut profile: Option<&mut PackedGenerationProfile>,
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
        #[cfg(feature = "cuda")]
        let capacity = NonZeroUsize::new(32).unwrap();
        #[cfg(feature = "cuda")]
        let mut projection = model.packed_inference_projection(
            capacity,
            sequences.iter().map(|sequence| sequence.len() - 1 - first_supervised_prediction).sum(),
        )?;
        #[cfg(feature = "cuda")]
        let (mut pending_features, mut pending_targets) = (Vec::new(), Vec::new());
        let mut registry: PortRegistry<'_, Box<dyn Error>> = PortRegistry::default();
        let (spec, budget) = packed_context(&model, &mut registry, readout)?;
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
        let mut projection_time = Duration::ZERO;
        let measure = profile.is_some();
        model.visit_packed_features_with_profile(
            sequences,
            lanes,
            backend.as_mut(),
            profile.as_deref_mut(),
            |index, position, features, spikes| {
                let mixed = sessions[index]
                    .run(features.to_vec())
                    .map_err(|error| error.to_string())?;
                reports[index].0.spikes += spikes;
                if position >= first_supervised_prediction {
                    let target = sequences[index][position + 1];
                    #[cfg(feature = "cuda")]
                    if let Some(projection) = &mut projection {
                        pending_features.extend_from_slice(&mixed);
                        pending_targets.push((index, target));
                        if pending_targets.len() == capacity.get() {
                            let start = measure.then(Instant::now);
                            score_projected_rows(projection, model.vocab_size, &mut pending_features,
                                                 &mut pending_targets, &mut reports)?;
                            if let Some(start) = start {
                                projection_time += start.elapsed();
                            }
                        }
                        return Ok(());
                    }
                    let start = measure.then(Instant::now);
                    let logits = model.readout_logits(&mixed)?;
                    if let Some(start) = start {
                        projection_time += start.elapsed();
                    }
                    score_readout(&mut reports[index], &logits, target);
                }
                Ok(())
            },
        )?;
        #[cfg(feature = "cuda")]
        if let Some(projection) = &mut projection {
            let start = measure.then(Instant::now);
            score_projected_rows(projection, model.vocab_size, &mut pending_features,
                                 &mut pending_targets, &mut reports)?;
            if let Some(start) = start {
                projection_time += start.elapsed();
            }
        }
        if let Some(profile) = profile {
            profile.output_projection_time = projection_time;
            profile.output_projections = reports.iter().map(|(report, _)| report.tokens).sum();
        }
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
        #[cfg(feature = "cuda")]
        let mut projection = match NonZeroUsize::new(suffixes.len()) {
            Some(capacity) => model.packed_inference_projection(
                capacity, suffixes.len().saturating_mul(count),
            )?,
            None => None,
        };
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
        let prefix_token = if count > 0 && suffixes.iter().any(Vec::is_empty) {
            model.profiled_readout_tokens(
                &[prefix_readout],
                #[cfg(feature = "cuda")]
                projection.as_mut(),
                profile.as_deref_mut(),
            )?[0]
        } else {
            0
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
                active.push((index, steps, prefix_session.fork(), prefix_token));
            }
        }
        let mut position = 0;
        while !active.is_empty() {
            let tokens = active.iter().map(|(index, _, _, next)| {
                if let Some(&token) = suffixes[*index].get(position) {
                    token
                } else {
                    results[*index].push(*next);
                    *next
                }
            });
            let features =
                model.packed_wave(&mut lanes, tokens, backend.as_mut(), profile.as_deref_mut())?;
            position += 1;
            let mut candidates = Vec::new();
            let mut readouts = Vec::new();
            for (lane, row) in features.chunks_exact(model.width).enumerate() {
                let (index, steps, session, _) = &mut active[lane];
                let mixed = session
                    .run(row.to_vec())
                    .map_err(|error| error.to_string())?;
                if *steps != position && position >= suffixes[*index].len() {
                    candidates.push(lane);
                    readouts.push(mixed);
                }
            }
            let tokens = model.profiled_readout_tokens(
                &readouts,
                #[cfg(feature = "cuda")]
                projection.as_mut(),
                profile.as_deref_mut(),
            )?;
            for (lane, token) in candidates.into_iter().zip(tokens) {
                active[lane].3 = token;
            }
            for lane in (0..active.len()).rev() {
                if active[lane].1 == position {
                    active.swap_remove(lane);
                    lanes.swap_remove(lane);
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
    #[cfg(feature = "cuda")]
    fn packed_inference_projection(
        &self,
        capacity: NonZeroUsize,
        predictions: usize,
    ) -> TokenResult<Option<CudaInferenceProjection>> {
        if let Some(cuda) = self.cuda
            && self.quantized.is_none()
            && self.head.len() >= 4_000_000
            && predictions >= 128
        {
            return Ok(Some(cuda.prepare_inference_projection(
                self.head, self.head_bias, NonZeroUsize::new(self.width).unwrap(), capacity,
            )?));
        }
        Ok(None)
    }

    fn profiled_readout_tokens(
        &self,
        rows: &[Rc<Vec<f32>>],
        #[cfg(feature = "cuda")] projection: Option<&mut CudaInferenceProjection>,
        profile: Option<&mut PackedGenerationProfile>,
    ) -> TokenResult<Vec<usize>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let start = profile.as_ref().map(|_| Instant::now());
        let cpu = || -> TokenResult<Vec<usize>> {
            Ok(if self.quantized.is_some() || rows.len() == 1 {
                rows.iter()
                    .map(|row| self.readout_logits(row).map(|logits| argmax(&logits)))
                    .collect::<TokenResult<_>>()?
            } else {
                let features: Vec<&[f32]> = rows.iter().map(|row| row.as_slice()).collect();
                let head = self.head;
                let bias = self.head_bias;
                let width = self.width;
                let workers = if head.len() >= 4_000_000 && rows.len() >= 4 {
                    std::thread::available_parallelism().map_or(1, |count| count.get().min(4))
                } else {
                    1
                };
                if workers == 1 {
                    greedy_head_rows(head, bias, width, &features)
                } else {
                    std::thread::scope(|scope| {
                        let lanes_per_worker = features.len().div_ceil(workers);
                        let jobs: Vec<_> = features
                            .chunks(lanes_per_worker)
                            .map(|lanes| {
                                scope.spawn(move || greedy_head_rows(head, bias, width, lanes))
                            })
                            .collect();
                        let mut tokens = Vec::with_capacity(features.len());
                        for job in jobs {
                            tokens.extend(
                                job.join()
                                    .map_err(|_| "vocabulary projection worker panicked")?,
                            );
                        }
                        Ok::<_, Box<dyn Error>>(tokens)
                    })?
                }
            })
        };
        #[cfg(feature = "cuda")]
        let tokens = if let Some(projection) = projection {
            let features: Vec<_> = rows.iter().flat_map(|row| row.iter().copied()).collect();
            projection
                .project(&features)?
                .chunks_exact(self.vocab_size)
                .map(argmax)
                .collect()
        } else {
            cpu()?
        };
        #[cfg(not(feature = "cuda"))]
        let tokens = cpu()?;
        if let (Some(profile), Some(start)) = (profile, start) {
            profile.output_projections += rows.len();
            profile.output_projection_time += start.elapsed();
        }
        Ok(tokens)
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
        lanes: Vec<IterativeExecution>,
        backend: &mut dyn ComputeBackend,
        visit: impl FnMut(usize, usize, &[f32], usize) -> TokenResult<()>,
    ) -> TokenResult<()> {
        self.visit_packed_features_with_profile(sequences, lanes, backend, None, visit)
    }

    fn visit_packed_features_with_profile(
        &self,
        sequences: &[Vec<usize>],
        mut lanes: Vec<IterativeExecution>,
        backend: &mut dyn ComputeBackend,
        mut profile: Option<&mut PackedGenerationProfile>,
        mut visit: impl FnMut(usize, usize, &[f32], usize) -> TokenResult<()>,
    ) -> TokenResult<()> {
        let mut active: Vec<usize> = (0..sequences.len()).collect();
        let mut position = 0;
        while !active.is_empty() {
            let start = profile.is_some().then(Instant::now);
            let inputs = active
                .iter()
                .map(|&index| self.token_input(sequences[index][position]))
                .collect::<TokenResult<Vec<_>>>()?;
            let steps = IterativeExecution::run_inference_batch(&mut lanes, &inputs, backend)?;
            let raw = self.gather_readout(lanes.iter().map(IterativeExecution::outputs));
            let features = self.normalize_readout_rows(&raw)?;
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), start) {
                profile.record(&steps);
                profile.backbone_time += start.elapsed();
            }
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

/// Visit each vocabulary row once per lane group, keeping the scalar
/// dot-product order and first-token tie rule for every continuation.
fn greedy_head_rows(head: &[f32], bias: &[f32], width: usize, rows: &[&[f32]]) -> Vec<usize> {
    let mut best = vec![(0, 0.0); rows.len()];
    for (token, (weights, &bias)) in head.chunks_exact(width).zip(bias).enumerate() {
        for (features, winner) in rows.iter().zip(&mut best) {
            let score = bias + weights.iter().zip(features.iter())
                .map(|(weight, feature)| weight * feature)
                .sum::<f32>();
            if token == 0 || score > winner.1 {
                *winner = (token, score);
            }
        }
    }
    best.into_iter().map(|(token, _)| token).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::runtime::iterative::HaltReason;

    #[test]
    fn batched_head_matches_scalar_argmax_for_ties_and_nonfinite_scores() {
        let head = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let bias = [0.0, 0.0, 0.0];
        let rows: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 1.0], &[f32::NAN, 1.0]];
        let expected: Vec<_> = rows.iter().map(|features| {
            let logits: Vec<_> = head.chunks_exact(2).zip(&bias).map(|(weights, &bias)| {
                bias + weights.iter().zip(features.iter()).map(|(w, x)| w * x).sum::<f32>()
            }).collect();
            argmax(&logits)
        }).collect();
        assert_eq!(greedy_head_rows(&head, &bias, 2, rows), expected);
        assert_eq!(expected, [0, 2, 0]);
    }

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
