//! Sparse direct batches using the shared CUDA activity recorder. The objective,
//! phase scheduler, parameter bounds and optimizer are the normal language path.
use super::*;
use nerva::compute::cuda::CudaActivityInput;

impl NeuralTokenModel {
    /// Evaluate independent sequences from rest without changing the model
    /// or retaining a backward tape. The batch limit bounds the number of
    /// simultaneous network states and input/output tables. Observations
    /// arrive in sequence order at the same positions as on the CPU.
    pub fn evaluate_activity_language_cuda_observed(
        &self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        max_batch: usize,
        mut observe: impl FnMut(usize, usize, &TokenStep),
    ) -> TokenResult<SequenceReport> {
        self.inner.validate_language_sequences(sequences)?;
        if max_batch == 0 {
            return Err("CUDA evaluation needs a positive batch limit".into());
        }
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        for batch in sequences
            .chunk_by(|x, y| x.len() == y.len())
            .flat_map(|group| group.chunks(max_batch))
        {
            let periods = batch[0].len() - 1;
            let drives = self.inner.cuda_drives(batch, periods);
            let spec = self.inner.cuda_input(rule, &drives, periods)?;
            let outputs = device.observe_activity(self.execution(), spec)?;
            for (i, features) in outputs.chunks_exact(self.vocab_size()).enumerate() {
                let position = i % periods + 1;
                let target = batch[i / periods][position];
                let step = TokenStep::direct_observation(features.to_vec(), self.temperature());
                report.loss += cross_entropy(&step.logits, target);
                report.tokens += 1;
                observe(position, target, &step);
            }
        }
        if !report.loss.is_finite() {
            return Err("non-finite CUDA language loss".into());
        }
        report.loss /= report.tokens as f32;
        Ok(report)
    }

    /// Train independent sequences with resident CUDA trajectories.
    /// This explicit batch operation leaves the inference backend unchanged.
    /// Fixed topology only. State transitions, releases, trace replay and
    /// derivatives run on the GPU. Softmax and optimizer steps run on the CPU.
    pub fn train_activity_language_cuda_batch(
        &mut self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_batch(
            rule,
            sequences,
            NeuralBatchConfig {
                device: Some(device),
                ..Default::default()
            },
        )
        .map(|(report, _)| report)
    }
}

// Preserve sample order, including repeated lengths after a short outlier.
// Comparing with the previous sample alone would allow an unbounded staircase.
fn groups(sequences: &[Vec<usize>], limit: usize) -> impl Iterator<Item = &[Vec<usize>]> {
    groups_by(sequences, limit, |_, seq| seq.len())
}

fn groups_by<'a>(
    sequences: &'a [Vec<usize>],
    limit: usize,
    size_at: impl Fn(usize, &[usize]) -> usize,
) -> impl Iterator<Item = &'a [Vec<usize>]> {
    grouped_recordings(sequences, limit, 1, size_at)
}

// Keep both members of a response contrast in the same recording. Their
// lengths may differ from one another and from the preceding pair.
fn grouped_recordings<'a>(
    mut sequences: &'a [Vec<usize>],
    limit: usize,
    unit: usize,
    size_at: impl Fn(usize, &[usize]) -> usize,
) -> impl Iterator<Item = &'a [Vec<usize>]> {
    let mut offset = 0;
    std::iter::from_fn(move || {
        sequences.first()?;
        let (mut lo, mut hi) = (usize::MAX, 0);
        let mut size = 0;
        for chunk in sequences.chunks(unit) {
            for (j, seq) in chunk.iter().enumerate() {
                let len = size_at(offset + size + j, seq);
                lo = lo.min(len);
                hi = hi.max(len);
            }
            if size > 0 && hi - lo > limit {
                break;
            }
            size += chunk.len();
        }
        let (batch, rest) = sequences.split_at(size);
        sequences = rest;
        offset += size;
        Some(batch)
    })
}

impl TokenModel {
    fn cuda_drives(&self, sequences: &[Vec<usize>], periods: usize) -> Vec<Option<NeuronId>> {
        sequences
            .iter()
            .flat_map(|seq| {
                seq[..seq.len() - 1]
                    .iter()
                    .map(|&token| Some(self.input_ids[token]))
                    .chain(std::iter::repeat_n(None, periods - (seq.len() - 1)))
            })
            .collect()
    }

    fn cuda_input<'a>(
        &'a self,
        rule: ActivityTrace,
        drives: &'a [Option<NeuronId>],
        periods: usize,
    ) -> TokenResult<CudaActivityInput<'a>> {
        Ok(CudaActivityInput {
            periods,
            ticks_per_period: self.fast_drive().period,
            drives,
            amplitude: self.embedding_scale,
            observe: &self.readout_ids,
            release: rule.validate()?,
            gate: rule.gate,
            write_scale: rule.scale,
        })
    }

    pub(super) fn accumulate_cuda_batch(
        &mut self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        batch: &mut Batch,
        report: &mut SequenceReport,
        paired: Option<PairObjective<'_>>,
        timing: Timing<'_>,
        mut signals: NeuralBatchConfig<'_>,
    ) -> TokenResult<()> {
        // Keep the original order of local evidence and a single update.
        // Every run sees the original weights. The caller normalizes and commits
        // just once, including when a short tail splits two full windows.
        if !self.is_direct() {
            return Err("resident CUDA needs direct ports".into());
        }
        // A long gap in one lane must not allocate that many ticks in
        // every other lane. Allow one drive period unless explicitly raised.
        let period = self.fast_drive().period;
        let limit = if timing.gaps.is_some() {
            period.saturating_mul(timing.padding.max(1))
        } else {
            timing.padding
        };
        // All members of a comparison block must share the same recording.
        // Never reorder trajectories or their local plasticity observations.
        let unit = match paired.map(|p| p.mode) {
            Some(PairMode::Responses { order, .. }) => order.len(),
            _ => 1,
        };
        let slots = |b, seq: &[usize]| timing.slots(b, seq.len() - 1, period);
        if unit > 1
            && sequences.chunks_exact(unit).enumerate().any(|(i, block)| {
                let (lo, hi) =
                    block
                        .iter()
                        .enumerate()
                        .fold((usize::MAX, 0), |(lo, hi), (j, seq)| {
                            let n = slots(unit * i + j, seq);
                            (lo.min(n), hi.max(n))
                        });
                hi - lo > limit
            })
        {
            return Err("paired responses exceed CUDA padding allowance".into());
        }
        let runs = || grouped_recordings(sequences, limit, unit, slots);
        if let Some(objective) = paired {
            for group in runs() {
                objective.validate(group)?;
            }
        }
        let mut offset = 0;
        for group in runs() {
            let end = offset + group.len();
            self.accumulate_cuda_group(
                device,
                rule,
                group,
                batch,
                report,
                paired,
                timing.subset(offset, end),
                NeuralBatchConfig {
                    weights: signals.weights.map(|w| &w[offset..end]),
                    local: signals.local,
                    formation: signals.formation.as_deref_mut(),
                    ..Default::default()
                },
            )?;
            offset = end;
        }
        Ok(())
    }

    fn accumulate_cuda_group(
        &mut self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        batch: &mut Batch,
        report: &mut SequenceReport,
        paired: Option<PairObjective<'_>>,
        timing: Timing<'_>,
        signals: NeuralBatchConfig<'_>,
    ) -> TokenResult<()> {
        let period = self.fast_drive().period;
        let lengths = sequences
            .iter()
            .enumerate()
            .map(|(b, seq)| timing.slots(b, seq.len() - 1, period))
            .collect::<Vec<_>>();
        let periods = *lengths.iter().max().ok_or("missing trajectory")?;
        let drives = if timing.gaps.is_some() {
            sequences
                .iter()
                .enumerate()
                .flat_map(|(b, seq)| {
                    timing
                        .drives(b, &seq[..seq.len() - 1], period)
                        .map(|pulse| pulse.map(|id| self.input_ids[id]))
                        .chain(std::iter::repeat_n(None, periods - lengths[b]))
                })
                .collect()
        } else {
            self.cuda_drives(sequences, periods)
        };
        let mut spec = self.cuda_input(rule, &drives, periods)?;
        if timing.gaps.is_some() {
            spec.ticks_per_period = 1;
        }
        let ticks_per_period = spec.ticks_per_period;
        let recording = if let Some(local) = signals.local {
            let (recording, updates) =
                device.record_activity_with_oja_prefixes(&self.execution, spec, local, &lengths)?;
            if let Some(pooled) = batch.local.as_mut() {
                pooled.merge(updates)?;
            } else {
                batch.local = Some(updates);
            }
            recording
        } else {
            device.record_activity(&self.execution, spec)?
        };
        if let Some(window) = signals.formation {
            let ticks = lengths
                .iter()
                .map(|p| p * ticks_per_period)
                .collect::<Vec<_>>();
            window.observe_batch_prefixes(&self.execution, &recording.states()?, &ticks)?;
        }
        let rows = self.execution.edges().rows();
        let vocab = self.vocab_size;
        let contrasts = paired
            .map(|p| {
                p.prepare(
                    self,
                    rule,
                    sequences,
                    batch,
                    Some(recording.observations()),
                    signals.weights,
                    timing,
                )
            })
            .transpose()?;
        if let Some(adj) = &contrasts {
            report.loss += adj.loss;
        }
        let readout = self.sequence_parts().0;
        let mut seeds = Vec::with_capacity(recording.observations().len());
        for (b, seq) in sequences.iter().enumerate() {
            let mut slot = b * periods;
            for (t, &target) in seq[1..].iter().enumerate() {
                let duration = timing.duration(b, t, period);
                slot += duration / ticks_per_period;
                let position = (slot - 1) * vocab;
                seeds.resize(position, 0.);
                let features = &recording.observations()[position..position + vocab];
                let weight = signals.weights.map_or(1, |w| w[b][t]) as f32;
                // A masked prompt still trains the graph via later adjoints
                // and local updates, but needs no host softmax at this step.
                if weight == 0. && paired.is_none_or(|p| p.mode.is_response()) {
                    batch.updates = batch
                        .updates
                        .saturating_add((duration as u64).saturating_mul(rows as u64));
                    report.tokens += 1;
                    seeds.resize(seeds.len() + vocab, 0.);
                    continue;
                }
                let logits = readout.readout_logits(features)?;
                let mut delta = readout.accumulate_weighted_head_bias_gradient(
                    batch,
                    report,
                    &logits,
                    target,
                    (duration, 0, rows),
                    weight,
                );
                if let Some(adj) = &contrasts {
                    adj.add_to(b, t + 1, &mut delta);
                }
                seeds.extend(readout.backward_readout_rows(&[], delta)?);
            }
            debug_assert_eq!(slot, b * periods + lengths[b]);
        }
        seeds.resize(recording.observations().len(), 0.);
        // Keep the FP32 grouping of the unpadded path. Even a small rounding
        // change can alter subsequent release decisions during long training.
        let spans = groups(sequences, 0).map(|g| g.len()).collect::<Vec<_>>();
        let results = recording.backward_groups(&seeds, &spans)?;
        let add = |sum: &mut [f32], part: &[f32]| {
            assert_eq!(sum.len(), part.len());
            for (s, x) in sum.iter_mut().zip(part) {
                *s += x;
            }
        };
        for result in results {
            add(batch.graph.edge_weights_mut(), &result.weights);
            add(&mut batch.gate, &result.update_gate);
            add(&mut batch.slow, &result.slow);
            if self.execution.continuous_memory_offsets().is_empty() {
                batch.memory += result.memories.iter().sum::<f32>();
            } else {
                add(&mut batch.memory_rows, &result.memories);
            }
            batch.bias += result.biases.iter().sum::<f32>();
            if !self.execution.continuous_bias_offsets().is_empty() {
                add(&mut batch.bias_rows, &result.biases);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_never_reorders_or_spans_more_than_the_limit() {
        let inputs = [2, 3, 4, 4, 5, 3, 2, 7].map(|n| vec![0; n]);
        let sizes = |limit| groups(&inputs, limit).map(|g| g.len()).collect::<Vec<_>>();
        assert_eq!(sizes(0), [1, 1, 2, 1, 1, 1, 1]);
        assert_eq!(sizes(1), [2, 3, 2, 1]);
        assert_eq!(sizes(2), [4, 2, 1, 1]);
        assert_eq!(sizes(usize::MAX), [8]);
        assert!(groups(&[], 2).next().is_none());
        let lengths = [12, 16, 17, 1000, 13, 16, 14, 12];
        assert_eq!(
            groups_by(&inputs, 4, |i, _| lengths[i])
                .map(|g| g.len())
                .collect::<Vec<_>>(),
            [2, 1, 1, 4]
        );
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn padded_language_keeps_real_local_samples_and_masked_gradients() -> TokenResult<()> {
        padded_update(None)
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn padded_slow_language_keeps_optimizer_and_formation_consistent() -> TokenResult<()> {
        padded_update(Some(nerva::core::continuous::SlowState {
            retention: 0.94,
            input_gain: 0.06,
            coupling: -0.75,
        }))
    }

    fn padded_update(slow: Option<nerva::core::continuous::SlowState>) -> TokenResult<()> {
        use nerva::{
            core::gated::UpdateGate, development::ActivityFormationConfig,
            training::TransitionConfig,
        };
        let device = CudaCompute::new(0)?.with_activity_index_reuse();
        let trace = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., -6., -12.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let mut origin = NeuralTokenModel::from_size(73, 8, 7, Default::default())?;
        origin.initialize_update_gate(UpdateGate {
            recurrent: -1.,
            input: 4.,
            bias: -0.5,
        })?;
        if let Some(params) = slow {
            origin.initialize_slow_state(params)?;
        }
        origin.enable_trainable_cell_biases()?;
        origin.set_trainable_cell_memory(|_| 0.65)?;
        origin.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
        let seq = [
            vec![2, 4, 1],
            vec![3, 4],
            vec![2, 4, 6, 0, 1],
            vec![4, 1, 2, 3],
            vec![1, 0],
        ];
        let weights = [
            vec![0, 1],
            vec![0],
            vec![0, 0, 2, 1],
            vec![0, 1, 3],
            vec![1],
        ];
        let window = ActivityFormation::from_candidates(
            origin.execution(),
            origin
                .output_ids()
                .iter()
                .flat_map(|&out| (16..73).map(move |src| (NeuronId(src), out))),
            ActivityFormationConfig {
                radius: 100.,
                candidates_per_target: 48,
                min_samples: 2,
                min_covariance: 1e-12,
                max_new_synapses: 4,
                initial_weight: Weight::new(0.04)?,
                delay_us: 1,
            },
        )?
        .centered_per_recording();
        let train = |d, pad| -> TokenResult<_> {
            let mut model = NeuralTokenModel::from_checkpoint(&origin.training_checkpoint()?)?;
            let mut obs = window.clone();
            let (r, _) = model.train_activity_language_padded(
                trace,
                &seq,
                NeuralBatchConfig {
                    device: d,
                    weights: Some(&weights),
                    formation: Some(&mut obs),
                    local: Some(LocalOja {
                        learning_rate: 0.03,
                    }),
                    ..Default::default()
                },
                pad,
            )?;
            assert_eq!(obs.samples(), model.ticks_per_token() as usize * 11);
            assert_eq!(r.tokens, 11);
            assert_eq!(model.inner.graph_optimizer.steps(), 1);
            let graph = model.execution();
            let g = graph.continuous_params().unwrap().gate.unwrap();
            let mut state = vec![r.loss, g.bias, g.input, g.recurrent];
            let after = graph.continuous_params().unwrap().slow;
            if let Some(before) = slow {
                let v = after.unwrap();
                assert_ne!(before.retention, v.retention);
                assert_ne!(before.input_gain, v.input_gain);
                assert_ne!(before.coupling, v.coupling);
                state.extend([v.retention, v.input_gain, v.coupling]);
            } else {
                assert_eq!(after, None);
            }
            state.extend(graph.edges().amplitudes());
            state.extend(graph.continuous_bias_offsets().values());
            state.extend(graph.continuous_memory_offsets().values());
            state.extend(model.inner.graph_optimizer.first_moments());
            state.extend(model.inner.graph_optimizer.second_moments());
            let formed = model.form_activity_synapses(&mut obs)?;
            assert!(formed > 0);
            Ok((formed, state))
        };
        assert!(train(None, 1).is_err());
        let (expected, baseline) = train(None, 0)?;
        let mut worst = 0f32;
        let exact = train(Some(&device), 0)?.1;
        for limit in [0, 1, 3] {
            let (formed, state) = train(Some(&device), limit)?;
            assert_eq!(formed, expected);
            assert_eq!(baseline.len(), state.len());
            assert!(
                exact == state,
                "padded reductions changed the one-step CUDA update"
            );
            for (&a, b) in baseline.iter().zip(state) {
                assert!(a.is_finite() && b.is_finite());
                worst = worst.max((a - b).abs());
            }
        }
        eprintln!("maximum CPU/CUDA padded batch difference {worst}");
        assert!(worst < 2e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn short_windows_use_one_optimizer_update_without_padding_or_local_phantom_steps()
    -> TokenResult<()> {
        let device = CudaCompute::new(0)?.with_activity_index_reuse();
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let seq = [
            vec![0, 3, 7, 2, 4],
            vec![0, 3, 6, 2, 4],
            vec![2, 7],
            vec![0, 5, 7, 2, 1],
            vec![4, 5, 3],
        ];
        let weights = [
            vec![1, 2, 3, 4],
            vec![0, 0, 0, 0],
            vec![7],
            vec![0, 1, 1, 8],
            vec![5, 3],
        ];
        let mut worst = 0f32;
        for per_cell in [false, true] {
            let mut cpu = NeuralTokenModel::from_size(73, 8, 7, Default::default())?;
            if per_cell {
                cpu.enable_trainable_cell_biases()?;
                cpu.set_trainable_cell_memory(|id| if id.get() % 2 == 0 { 0.4 } else { 0.3 })?;
            }
            let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            let state = |m: &NeuralTokenModel, loss: f32| {
                let mut v = vec![loss, m.execution().continuous_params().unwrap().memory];
                v.extend(m.execution().edges().amplitudes());
                v.extend(m.execution().continuous_bias_offsets().values());
                v.extend(m.execution().continuous_memory_offsets().values());
                v.extend(m.inner.graph_optimizer.first_moments());
                v.extend(m.inner.graph_optimizer.second_moments());
                v
            };
            for i in 1..=4 {
                let train = |m: &mut NeuralTokenModel, d| {
                    m.train_activity_language_batch(
                        rule,
                        &seq,
                        NeuralBatchConfig {
                            device: d,
                            weights: Some(&weights),
                            local: Some(LocalOja {
                                learning_rate: 0.03,
                            }),
                            ..Default::default()
                        },
                    )
                };
                let left = train(&mut cpu, None)?.0;
                let right = train(&mut gpu, Some(&device))?.0;
                assert_eq!((left.tokens, right.tokens), (15, 15));
                assert_eq!(gpu.inner.graph_optimizer.steps(), i);
                let a = state(&cpu, left.loss);
                let b = state(&gpu, right.loss);
                assert_eq!(a.len(), b.len());
                for (x, y) in a.into_iter().zip(b) {
                    assert!(x.is_finite() && y.is_finite());
                    worst = worst.max((x - y).abs());
                }
            }
        }
        eprintln!("maximum CPU/CUDA uneven batch difference {worst}");
        assert!(worst < 2e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_evaluation_preserves_live_state_and_batch_order() -> TokenResult<()> {
        let device = CudaCompute::new(0)?
            .with_activity_block_threads(128)?
            .with_activity_row_lanes(8)?
            .with_activity_index_reuse();
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let (graph, inputs, mut outputs) = NeuralTokenModel::seed_graph(73, 8, 11, 333)?;
        outputs.rotate_left(3);
        let mut model = NeuralTokenModel::from_network_with_period(
            graph,
            inputs,
            outputs,
            Default::default(),
            3,
        )?;
        let sequences: Vec<Vec<usize>> = (0..13)
            .map(|i| {
                (0..if i == 7 { 3 } else { 19 })
                    .map(|j| (i + j * j) % 8)
                    .collect()
            })
            .collect();
        model.enable_trainable_cell_biases()?;
        model.train_activity_language_cuda_batch(&device, rule, &sequences)?;
        let mut cpu = Vec::new();
        let report = model.evaluate_activity_language_observed(rule, &sequences, |i, t, s| {
            cpu.push((i, t, s.clone()))
        })?;
        let state = model.execution().state().clone();
        let mut reference = Vec::new();
        for n in [1, 4, 13, 16] {
            let mut observed = Vec::new();
            let scores = model.evaluate_activity_language_cuda_observed(
                &device,
                rule,
                &sequences,
                n,
                |i, t, s| observed.push((i, t, s.clone())),
            )?;
            assert_eq!(scores.tokens, 12 * 18 + 2);
            assert_eq!(report.tokens, scores.tokens);
            assert!((report.loss - scores.loss).abs() < 2e-5);
            if n == 1 {
                reference = observed;
            } else {
                assert_eq!(reference, observed);
            }
            assert_eq!(model.execution().state(), &state);
        }
        let mut worst = 0f32;
        for ((i, t, a), (j, u, b)) in reference.iter().zip(&cpu) {
            assert_eq!((i, t, a.steps, a.spikes), (j, u, b.steps, b.spikes));
            for (&x, &y) in a.logits.iter().zip(&b.logits) {
                worst = worst.max((x - y).abs());
            }
        }
        eprintln!("maximum evaluation logit error {worst}");
        assert!(worst < 2e-5);
        for (invalid, limit) in [
            (vec![], 3),
            (sequences.clone(), 0),
            (vec![vec![0, 1], vec![2]], 1),
            (vec![vec![0, 1], vec![1, 8]], 1),
        ] {
            assert!(
                model
                    .evaluate_activity_language_cuda_observed(
                        &device,
                        rule,
                        &invalid,
                        limit,
                        |_, _, _| panic!("observed invalid input")
                    )
                    .is_err()
            );
        }
        assert_eq!(device.activity_index_stats()?.unwrap().uploads, 1);
        assert_eq!(model.execution().state(), &state);
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn square_crossed_gradients_agree_on_device_and_cpu() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let (graph, inputs, mut outputs) = NeuralTokenModel::seed_graph(64, 8, 7, 31)?;
        outputs.reverse();
        let mut cpu = NeuralTokenModel::from_network_with_period(
            graph,
            inputs,
            outputs,
            Default::default(),
            3,
        )?;
        cpu.enable_trainable_cell_biases()?;
        let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
        let seq = [
            vec![0, 3, 7, 2, 4],
            vec![0, 3, 1, 2, 6],
            vec![0, 5, 7, 2, 6],
            vec![0, 5, 1, 2, 4],
        ];
        let weights = [
            vec![1, 2, 3, 8],
            vec![0, 1, 0, 8],
            vec![2, 1, 1, 8],
            vec![1, 2, 3, 8],
        ];
        let mut worst = 0f32;
        for (w, t) in [(32, 1.), (32, 0.1), (320, 0.1), (0, 0.5)] {
            let train = |m: &mut NeuralTokenModel, d| {
                m.train_activity_language_square(
                    rule,
                    &seq,
                    NeuralBatchConfig {
                        device: d,
                        weights: Some(&weights),
                        ..Default::default()
                    },
                    4,
                    w,
                    t,
                )
            };
            let a = train(&mut cpu, None)?.0;
            let b = train(&mut gpu, Some(&device))?.0;
            assert_eq!(a.tokens, 16);
            assert_eq!(a.tokens, b.tokens);
            let state = |m: &NeuralTokenModel, loss: f32| {
                let mut v = vec![loss, m.execution().continuous_params().unwrap().memory];
                v.extend(m.execution().edges().amplitudes());
                v.extend(m.execution().continuous_bias_offsets().values());
                v.extend(m.inner.graph_optimizer.first_moments());
                v.extend(m.inner.graph_optimizer.second_moments());
                v
            };
            for (x, y) in state(&cpu, a.loss).into_iter().zip(state(&gpu, b.loss)) {
                assert!(x.is_finite() && y.is_finite());
                worst = worst.max((x - y).abs());
            }
        }
        eprintln!("maximum CPU/CUDA crossed difference {worst}");
        assert!(worst < 2e-5, "{worst}");
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn resident_cuda_weighted_assignment_uses_observations_in_port_order() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let (graph, inputs, mut outputs) = NeuralTokenModel::seed_graph(64, 8, 8, 14701)?;
        outputs.rotate_left(3);
        let mut cpu = NeuralTokenModel::from_network(
            graph,
            inputs,
            outputs,
            NeuralTokenConfig {
                temperature: 0.31,
                ..Default::default()
            },
        )?;
        cpu.enable_trainable_cell_biases()?;
        let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
        let seq = [
            vec![0, 1, 2, 4, 3],
            vec![2, 6, 7, 4, 5],
            vec![0, 1, 5, 7, 3],
            vec![0, 2, 5, 1, 3],
        ];
        let weights = [
            vec![0, 1, 3, 2],
            vec![2, 8, 7, 1],
            vec![1, 4, 1, 2],
            vec![1, 8, 0, 3],
        ];
        let mut worst = 0f32;
        for pos in [3, 4, 2, 1] {
            let train = |m: &mut NeuralTokenModel, d| {
                m.train_activity_language_contrast(
                    rule,
                    &seq,
                    NeuralBatchConfig {
                        device: d,
                        weights: Some(&weights),
                        ..Default::default()
                    },
                    pos,
                    8,
                    0.5,
                )
            };
            let a = train(&mut cpu, None)?.0;
            let b = train(&mut gpu, Some(&device))?.0;
            assert_eq!(a.tokens, 16);
            assert_eq!(a.tokens, b.tokens);
            let state = |m: &NeuralTokenModel, loss| {
                let mut v = vec![loss, m.execution().continuous_params().unwrap().memory];
                v.extend(m.execution().edges().amplitudes());
                v.extend(m.execution().continuous_bias_offsets().values());
                v.extend(m.inner.graph_optimizer.first_moments());
                v.extend(m.inner.graph_optimizer.second_moments());
                v
            };
            for (x, y) in state(&cpu, a.loss).into_iter().zip(state(&gpu, b.loss)) {
                let delta = (x - y).abs();
                assert!(delta < 2e-5, "paired gradient mismatch {pos}: {x} vs {y}");
                worst = worst.max(delta);
            }
        }
        eprintln!("resident paired loss and update maximum error {worst}");
        Ok(())
    }

    // Fixed inputs and deterministic controls. Compare resulting model state,
    // including the optimizer that would be used when resuming the checkpoint.
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn resident_cuda_direct_updates_match_cpu_and_preserve_host_invariants() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let mut worst = 0f32;
        for individual in [false, true] {
            let mut cpu = NeuralTokenModel::from_size(1024, 135, 16, NeuralTokenConfig::default())?;
            if individual {
                cpu.enable_trainable_cell_biases()?;
                cpu.set_trainable_cell_memory(|id| if id.get() % 2 == 0 { 0.24 } else { 0.36 })?;
            }
            let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            let ports = (cpu.input_ids().to_vec(), cpu.output_ids().to_vec());
            for bad in [
                vec![],
                vec![vec![0, 1], vec![2]],
                vec![vec![0, 135]],
                vec![vec![0]],
            ] {
                assert!(
                    gpu.train_activity_language_cuda_batch(&device, rule, &bad)
                        .is_err()
                );
                assert_eq!(gpu.inner.graph_optimizer.steps(), 0);
            }
            for round in 0..5 {
                let seq: Vec<_> = (0..4)
                    .map(|row| {
                        (0..23)
                            .map(|i| (round * 13 + row * 23 + i * 11) % 135)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let a = cpu.train_activity_language(rule, &seq)?;
                let b = gpu.train_activity_language_cuda_batch(&device, rule, &seq)?;
                assert_eq!(a.tokens, 88);
                assert_eq!((a.tokens, a.spikes), (b.tokens, b.spikes));
                let collect = |model: &mut NeuralTokenModel, loss: f32| -> TokenResult<Vec<f32>> {
                    let lane = model.execution();
                    let p = lane.continuous_params().unwrap();
                    let mut values = vec![loss, p.bias, p.memory];
                    values.extend(lane.edges().amplitudes());
                    values.extend(lane.continuous_bias_offsets().values());
                    values.extend(lane.continuous_memory_offsets().values());
                    values.extend(model.inner.graph_optimizer.first_moments());
                    values.extend(model.inner.graph_optimizer.second_moments());
                    model.evaluate_activity_language_observed(rule, &seq[..1], |_, _, step| {
                        values.extend(&step.logits)
                    })?;
                    Ok(values)
                };
                let (left, right) = (collect(&mut cpu, a.loss)?, collect(&mut gpu, b.loss)?);
                assert_eq!(left.len(), right.len());
                for (i, (x, y)) in left.into_iter().zip(right).enumerate() {
                    let delta = (x - y).abs();
                    assert!(
                        delta <= 2e-5,
                        "individual={individual} round={round} index={i} delta={delta}"
                    );
                    worst = worst.max(delta);
                }
                assert_eq!(gpu.inner.host_optimizer.steps(), 0);
                assert_eq!(gpu.inner.host_parameters(), 0);
                assert_eq!(gpu.input_ids(), ports.0);
                assert_eq!(gpu.output_ids(), ports.1);
                assert_eq!(
                    gpu.inner.graph_optimizer.steps(),
                    cpu.inner.graph_optimizer.steps()
                );
                assert!(gpu.inner.cuda.is_none());
            }
        }
        println!("Maximum CPU/resident CUDA difference {worst:.9}");
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn resident_cuda_develops_and_stabilizes_direct_paths() -> TokenResult<()> {
        use nerva::development::ActivityFormationConfig;
        use nerva::training::TransitionConfig;
        let device = CudaCompute::new(0)?;
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let mut cpu = NeuralTokenModel::from_size(64, 8, 8, Default::default())?;
        cpu.enable_trainable_cell_biases()?;
        let ports = (cpu.input_ids().to_vec(), cpu.output_ids().to_vec());
        let seq = [vec![0, 3, 5, 6, 1], vec![2, 1, 5, 3, 2]];
        let weights = [vec![1, 0, 3, 1], vec![2, 1, 5, 0]];
        let growth = Some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: 66,
            initial_weight: Weight::new(0.02)?,
        });
        let pruning = GradientPruning {
            max_weight: Weight::new(0.07)?,
            max_importance: f32::MAX,
            max_removals: 4,
        };
        let local = Some(LocalOja {
            learning_rate: 0.04,
        });
        let candidates = ports
            .1
            .iter()
            .flat_map(|&out| (16..64).map(move |pre| (NeuronId(pre), out)));
        let mut left = ActivityFormation::from_candidates(
            cpu.execution(),
            candidates,
            ActivityFormationConfig {
                radius: 100.,
                candidates_per_target: 48,
                min_samples: 8,
                min_covariance: 1e-12,
                max_new_synapses: 3,
                initial_weight: Weight::new(0.04)?,
                delay_us: 1,
            },
        )?
        .centered_per_recording();
        assert!(
            cpu.train_activity_language_batch(
                rule,
                &seq,
                NeuralBatchConfig {
                    device: Some(&device),
                    growth,
                    ..Default::default()
                }
            )
            .is_err()
        );
        cpu.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            max_development_evaluations: 1,
            max_consolidation_evaluations: 1,
            ..Default::default()
        })?);
        let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
        let mut right = left.clone();
        // Reject after observing the trajectory. Neither the sample counter
        // nor the optimizer should advance on an invalid structural proposal.
        assert!(
            gpu.train_activity_language_batch(
                rule,
                &seq,
                NeuralBatchConfig {
                    device: Some(&device),
                    weights: Some(&weights),
                    local,
                    growth,
                    pruning: Some(GradientPruning {
                        max_importance: f32::NAN,
                        ..pruning
                    }),
                    formation: Some(&mut right),
                }
            )
            .is_err()
        );
        assert_eq!(right.samples(), 0);
        assert_eq!(gpu.inner.graph_optimizer.steps(), 0);
        let mut worst = 0f32;
        for phase in [
            TrainingPhase::Development,
            TrainingPhase::Consolidation,
            TrainingPhase::FineTuning,
        ] {
            let train = |m: &mut NeuralTokenModel, d, window: &mut ActivityFormation| {
                assert_eq!(m.phase_scheduler().unwrap().phase(), phase);
                m.train_activity_language_batch(
                    rule,
                    &seq,
                    NeuralBatchConfig {
                        device: d,
                        weights: Some(&weights),
                        growth,
                        local,
                        pruning: (phase != TrainingPhase::Development).then_some(pruning),
                        formation: Some(window),
                    },
                )
            };
            let (a, pa) = train(&mut cpu, None, &mut left)?;
            let (b, pb) = train(&mut gpu, Some(&device), &mut right)?;
            assert_eq!(a.tokens, b.tokens);
            assert!((a.loss - b.loss).abs() < 2e-5);
            assert_eq!(pa, pb);
            assert_eq!(left.samples(), 32);
            assert_eq!(right.samples(), 32);
            match phase {
                TrainingPhase::Development => {
                    assert_eq!((pb.neurons.len(), pb.synapses.len()), (1, 2));
                    let formed = gpu.form_activity_synapses(&mut right)?;
                    assert_eq!(formed, cpu.form_activity_synapses(&mut left)?);
                    assert!(formed > 0);
                }
                TrainingPhase::Consolidation => {
                    assert!(pb.neurons.is_empty());
                    assert_eq!(pb.removed_synapses.len(), 2);
                    assert_eq!(
                        gpu.form_activity_synapses(&mut right)?,
                        cpu.form_activity_synapses(&mut left)?
                    );
                    left.clear_window();
                    right.clear_window();
                }
                TrainingPhase::FineTuning => {
                    assert!(pb.is_empty());
                    assert!(gpu.form_activity_synapses(&mut right).is_err());
                }
            }
            let u = cpu.execution().edges();
            let v = gpu.execution().edges();
            assert_eq!(u.synapse_ids(), v.synapse_ids());
            assert_eq!(u.sources(), v.sources());
            assert_eq!(u.targets(), v.targets());
            for (&x, &y) in u.amplitudes().iter().zip(v.amplitudes()) {
                let err = (x - y).abs();
                assert!(err < 2e-5);
                worst = worst.max(err);
            }
            assert_eq!(gpu.input_ids(), ports.0);
            assert_eq!(gpu.output_ids(), ports.1);
            assert_eq!(gpu.inner.host_parameters(), 0);
            if phase != TrainingPhase::FineTuning {
                cpu.observe_training_quality(-a.loss, PhaseBudgets::default())?;
                gpu.observe_training_quality(-b.loss, PhaseBudgets::default())?;
                gpu = NeuralTokenModel::from_checkpoint(&gpu.training_checkpoint()?)?;
            }
        }
        println!("Maximum CPU/device weight difference across edits {worst:.9}");
        Ok(())
    }
}
