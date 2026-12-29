//! Next-token supervision through the native readout and Fast trajectory.
use super::*;
use nerva::development::ActivityFormation;
use nerva::training::UnrolledStep;

mod paired;
mod timing;
use timing::Timing;
#[cfg(feature = "cuda")]
mod resident;
use paired::{PairMode, PairObjective};

#[derive(Default)]
struct LanguageUpdate<'a> {
    #[cfg(feature = "cuda")]
    device: Option<&'a CudaCompute>,
    timing: Timing<'a>,
    formation: Option<&'a mut ActivityFormation>,
    growth: Option<GradientGrowth>,
    pruning: Option<GradientPruning>,
    local: Option<LocalOja>,
    frozen_table: Option<FrozenTable>,
    homeostasis: Option<OutputHomeostasis>,
    slow_drift_limit: Option<f64>,
}

// A contiguous readout needs no explicit zero padding on either side of
// the gradient. Keep the existing scatter operation for other graph layouts.
pub(super) fn readout_start(rows: &[usize]) -> Option<usize> {
    let &first = rows.first()?;
    rows.iter()
        .copied()
        .eq(first..first + rows.len())
        .then_some(first)
}

impl NeuralTokenModel {
    /// Train one batch and collect evidence for missing contacts from the
    /// same forward recordings. Each sequence contributes four
    /// transitions per prediction by default, without a transition across resets.
    /// No evidence is committed on a failed batch. The caller chooses when
    /// to install contacts via [`Self::form_activity_synapses`].
    pub fn train_activity_language_observing_formation(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        local: Option<LocalOja>,
        formation: &mut ActivityFormation,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_activity_language_batch(
            rule,
            sequences,
            NeuralBatchConfig {
                growth,
                pruning,
                local,
                formation: Some(formation),
                ..Default::default()
            },
        )
    }

    /// Train direct outputs using the same loss, local-learning policy,
    /// optimizer, and graph edits on CPU and CUDA. A structural proposal or
    /// formation window requires an installed scheduler. Contacts and cells
    /// never change inside a recording. The next batch sees the edited graph.
    pub fn train_activity_language_batch(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_direct_batch(rule, sequences, config, None, Timing::default(), None)
    }

    /// Group independent, nearby-length GPU examples in their original order.
    /// At most `max_padding` periods are appended after the last target of
    /// any sample. They contribute no loss, Oja updates, formation evidence,
    /// token counts or traces to a later sequence. Zero keeps exact groups.
    pub fn train_activity_language_padded(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        max_padding: usize,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_direct_batch(
            rule,
            sequences,
            config,
            None,
            Timing::regular(max_padding),
            None,
        )
    }

    /// Same optimizer as `train_activity_language_padded` with an optional
    /// bound on the change of the shared slow contribution per unit of
    /// common driving current. No extra state survives a training step.
    pub fn train_activity_language_with_drift_limit(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        max_padding: usize,
        limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_direct_batch(
            rule,
            sequences,
            config,
            None,
            Timing::regular(max_padding),
            limit,
        )
    }

    /// Add a training-only comparison between adjacent examples. At the
    /// one-based prediction position (the target's index in each sequence),
    /// optimize the joint log probability of assigning both targets correctly
    /// versus exchanging them. Equal targets have no assignment to learn and
    /// add neither loss nor weight. Ordinary per-target weights remain active.
    ///
    /// The batch loss divides by the sum of ordinary and active pair weights.
    /// GPU recordings reuse the observed outputs. The CPU implementation
    /// replays each contrasted prefix to keep only one sequence tape live.
    pub fn train_activity_language_contrast(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_direct_batch(
            rule,
            sequences,
            config,
            Some(PairObjective {
                position: target_position,
                weight,
                temperature,
                mode: PairMode::SkipEqual,
            }),
            Timing::default(),
            None,
        )
    }

    /// Couple two reversed target assignments at one prediction position.
    /// Groups of four independent examples must have labels a, b, b, a in
    /// that order. Their margin J sums the four correct-minus-swapped logit
    /// gaps. Add weight * softplus(-J / temperature) to the usual language
    /// loss and count the weight once per group. Equal labels skip this term.
    /// The batch layout and extra objective are confined to training.
    pub fn train_activity_language_square(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_direct_batch(
            rule,
            sequences,
            config,
            Some(PairObjective {
                position: target_position,
                weight,
                temperature,
                mode: PairMode::Square,
            }),
            Timing::default(),
            None,
        )
    }

    fn train_direct_batch(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        paired: Option<PairObjective>,
        timing: Timing<'_>,
        slow_drift_limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        #[cfg(feature = "cuda")]
        let cpu = config.device.is_none();
        #[cfg(not(feature = "cuda"))]
        let cpu = true;
        if timing.padding > 0 && (cpu || paired.is_some()) {
            return Err("padding requires independent CUDA trajectories".into());
        }
        if (config.growth.is_some() || config.pruning.is_some() || config.formation.is_some())
            && self.phase_scheduler().is_none()
        {
            return Err("install a phase scheduler before structural direct token training".into());
        }
        if let Some(limit) = slow_drift_limit {
            let previous = self
                .execution()
                .continuous_params()
                .and_then(|cell| cell.slow)
                .ok_or("a drift limit requires a slow state")?;
            if !limit.is_finite()
                || limit < 0.0
                || !(0.0..1.0).contains(&previous.retention)
                || !self
                    .execution()
                    .continuous_slow_retention_offsets()
                    .is_empty()
                || !self.inner.slow_retention_groups.is_empty()
            {
                return Err(
                    "expected shared retention in [0,1) and finite nonnegative drift limit".into(),
                );
            }
        }
        let mut pending = config.formation.as_deref().cloned();
        let result = self.inner.train_activity_language_impl(
            rule,
            sequences,
            config.weights,
            paired,
            LanguageUpdate {
                #[cfg(feature = "cuda")]
                device: config.device,
                timing,
                slow_drift_limit,
                growth: config.growth,
                pruning: config.pruning,
                local: config.local,
                formation: pending.as_mut(),
                ..LanguageUpdate::default()
            },
        )?;
        if let (Some(formation), Some(mut window)) = (config.formation, pending) {
            if !result.1.neurons.is_empty() || !result.1.removed_neurons.is_empty() {
                window.rebind_survivors(self.execution());
            }
            *formation = window;
        }
        Ok(result)
    }
}

impl TokenModel {
    /// Train the native softmax head, embeddings, plastic graph weights and
    /// shared cell parameters together. Each sequence starts from rest and
    /// contributes a loss for every adjacent token pair.
    ///
    /// Uses the four-tick activity training path. Its hard release decisions
    /// are held fixed in the backward pass, as in [Self::train_activity_batch].
    /// The loss is the mean before this update, in nats per target.
    /// With an explicitly attached CUDA backend, the fixed-graph mode can
    /// run the experimental hybrid cell transitions on CUDA.
    pub fn train_activity_language(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_impl(rule, sequences, None, None, LanguageUpdate::default())
            .map(|(report, _)| report)
    }

    pub(in crate::model) fn train_activity_language_homeostatic(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: Option<&[Vec<u32>]>,
        homeostasis: OutputHomeostasis,
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_impl(
            rule,
            sequences,
            weights,
            None,
            LanguageUpdate {
                homeostasis: Some(homeostasis),
                ..LanguageUpdate::default()
            },
        )
        .map(|(report, _)| report)
    }

    /// Train the graph and full output head, preserving the input table and
    /// its optimizer moments and update counts. This choice applies only to
    /// the current update, even after loading a training checkpoint.
    pub fn train_activity_language_fixed_input(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.train_fixed_tables(rule, sequences, FrozenTable::Input)
    }

    /// Train on every adjacent token pair with the current output projection
    /// and bias frozen. Their optimizer moments and update counts are held
    /// fixed. Gradients still pass through the decoder and the complete Fast
    /// trajectory to embeddings, plastic graph edges and shared cell parameters.
    pub fn train_activity_language_fixed_output(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.train_fixed_tables(rule, sequences, FrozenTable::Output)
    }

    /// Train plastic graph weights and shared cells through fixed input and
    /// output tables. The decoder still supplies the Fast feature gradients.
    /// Both tables and the output bias retain their Adam moments and counts.
    pub fn train_activity_language_fixed_interfaces(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.train_fixed_tables(rule, sequences, FrozenTable::Both)
    }

    fn train_fixed_tables(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        table: FrozenTable,
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_impl(
            rule,
            sequences,
            None,
            None,
            LanguageUpdate {
                frozen_table: Some(table),
                ..LanguageUpdate::default()
            },
        )
        .map(|(report, _)| report)
    }

    /// Train with a nonnegative integer loss weight for each target in each
    /// sequence. Targets start at index one. Weights normalize by their sum
    /// while the reported token count remains the actual number of targets.
    /// A zero weight leaves the token in the causal stream.
    pub fn train_activity_language_weighted(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: &[Vec<u32>],
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_impl(
            rule,
            sequences,
            Some(weights),
            None,
            LanguageUpdate::default(),
        )
        .map(|(report, _)| report)
    }

    /// Train normal next-token prediction with an auxiliary loss for adjacent
    /// paired examples. At the specified zero-based target position, the
    /// correct assignment of their two target tokens competes with the swapped
    /// assignment using the same native logit head.
    ///
    /// Each pair adds one loss weighted by `weight`. The joint loss divides
    /// by the ordinary target count plus these weights. The replay scores
    /// one prefix per member without keeping a second backward tape.
    pub fn train_activity_language_paired(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<SequenceReport> {
        self.train_paired_impl(rule, sequences, target_position, weight, temperature, None)
    }

    /// Same objective and Fast gradient as [Self::train_activity_language_paired],
    /// holding the output matrix and bias fixed during the optimizer step.
    pub fn train_activity_language_paired_fixed_output(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<SequenceReport> {
        self.train_paired_impl(
            rule,
            sequences,
            target_position,
            weight,
            temperature,
            Some(FrozenTable::Output),
        )
    }

    /// Paired assignment training with the input table and its Adam state
    /// held fixed, as in [Self::train_activity_language_fixed_input].
    pub fn train_activity_language_paired_fixed_input(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<SequenceReport> {
        self.train_paired_impl(
            rule,
            sequences,
            target_position,
            weight,
            temperature,
            Some(FrozenTable::Input),
        )
    }

    fn train_paired_impl(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        target_position: usize,
        weight: u32,
        temperature: f32,
        frozen_table: Option<FrozenTable>,
    ) -> TokenResult<SequenceReport> {
        self.train_activity_language_impl(
            rule,
            sequences,
            None,
            Some(PairObjective {
                position: target_position,
                mode: PairMode::Distinct,
                weight,
                temperature,
            }),
            LanguageUpdate {
                frozen_table,
                ..LanguageUpdate::default()
            },
        )
        .map(|(report, _)| report)
    }

    /// Train through Fast releases and apply optional permanent local learning
    /// and structural edits after the batch. An installed phase scheduler
    /// gates these edits and scales the global learning rates. The temporary
    /// activity traces use the supplied rule in every phase. The returned plan
    /// describes the edits actually applied.
    pub fn train_activity_language_with_structure(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        local: Option<LocalOja>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_activity_language_impl(
            rule,
            sequences,
            None,
            None,
            LanguageUpdate {
                growth,
                pruning,
                local,
                ..LanguageUpdate::default()
            },
        )
    }

    fn train_activity_language_impl(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: Option<&[Vec<u32>]>,
        paired: Option<PairObjective>,
        mut options: LanguageUpdate<'_>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.validate_language_sequences(sequences)?;
        if let Some(config) = options.homeostasis
            && (!self.is_direct()
                || !config.strength.is_finite()
                || config.strength < 0.0
                || config.ticks == 0
                || config.ticks >= NO_WRITE as usize)
        {
            return Err("homeostasis requires direct outputs, finite nonnegative strength and positive Fast ticks".into());
        }
        if let Some(paired) = paired {
            paired.validate(sequences)?;
        }
        let normalization = if let Some(weights) = weights {
            if weights.len() != sequences.len()
                || weights
                    .iter()
                    .zip(sequences)
                    .any(|(w, tokens)| w.len() != tokens.len() - 1)
            {
                return Err("expected one weight for each activity language target".into());
            }
            let total = weights.iter().flatten().try_fold(0usize, |total, &w| {
                total
                    .checked_add(w as usize)
                    .ok_or("activity language weight sum overflows")
            })?;
            if total == 0 {
                return Err("activity language weight sum must be positive".into());
            }
            total
        } else {
            sequences.iter().map(|seq| seq.len() - 1).sum()
        };
        self.validate_activity_training(rule)?;
        let (growth, pruning, local) =
            self.phase_plasticity(options.growth, options.pruning, options.local);
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() && (growth.is_some() || pruning.is_some() || local.is_some()) {
            return Err(
                "experimental CUDA Fast training requires a fixed graph without structural edits or local weight updates".into(),
            );
        }
        if growth.is_some_and(|rule| rule.initial_weight.get() > self.config.max_weight) {
            return Err("growth weight exceeds the backbone weight bound".into());
        }
        let factor = self
            .phase_settings()
            .map_or(1.0, |settings| settings.learning_rate_factor);
        if ![
            self.config.backbone_learning_rate,
            self.config.head_learning_rate,
        ]
        .iter()
        .all(|rate| (rate * factor).is_finite())
        {
            return Err("scaled learning rates must be finite".into());
        }

        let rows = self.execution.edges().rows();
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters(), rows);
        batch.frozen_table = options.frozen_table;
        batch.slow_drift_limit = options.slow_drift_limit;
        let paired = paired.filter(|objective| objective.weight > 0);
        let normalization = normalization
            .checked_add(
                paired
                    .map(|o| o.normalization(sequences))
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or("activity language loss weight sum overflows")?;
        #[cfg(feature = "cuda")]
        let cpu = options.device.is_none();
        #[cfg(not(feature = "cuda"))]
        let cpu = true;
        let pair_adjoints = paired
            .filter(|_| cpu)
            .map(|objective| objective.prepare(self, rule, sequences, &mut batch, None))
            .transpose()?;
        let mut report = SequenceReport {
            tokens: 0,
            loss: pair_adjoints.as_ref().map_or(0., |pair| pair.loss),
            spikes: 0,
        };
        #[cfg(feature = "cuda")]
        let sequences = if let Some(device) = options.device {
            if options.homeostasis.is_some() || options.frozen_table.is_some() {
                return Err("resident CUDA requires a direct next-token objective".into());
            }
            self.accumulate_cuda_batch(
                device,
                rule,
                sequences,
                &mut batch,
                &mut report,
                paired,
                options.timing,
                NeuralBatchConfig {
                    local,
                    weights,
                    formation: options.formation.as_deref_mut(),
                    ..Default::default()
                },
            )?;
            &[][..]
        } else {
            sequences
        };
        if !sequences.is_empty() {
            batch.local = local
                .map(|rule| LocalUpdates::new(rule, &self.execution))
                .transpose()?;
        }
        let period = self.fast_drive().period;
        let start = readout_start(&self.readout_rows);
        for (example, tokens) in sequences.iter().enumerate() {
            let input = &tokens[..tokens.len() - 1];
            let timing = options.timing;
            let slots = timing.slots(example, input.len(), period);
            let tape = if timing.gaps.is_some() {
                FastTape::record_ticks(
                    self,
                    rule,
                    slots,
                    None,
                    timing.drives(example, input, period),
                )?
            } else {
                FastTape::record(self, rule, input)?
            };
            if let Some(window) = options.formation.as_deref_mut() {
                window.observe_recording(&self.execution, &tape.outputs)?;
            }
            if let Some(local) = &mut batch.local {
                observe_local_activity(local, &tape, &self.execution)?;
            }
            let readout = self.sequence_parts().0;
            let mut seeds = Vec::with_capacity(slots);
            let mut tick = 0;
            for (index, &target) in tokens[1..].iter().enumerate() {
                let duration = timing.duration(example, index, period);
                tick += duration;
                if timing.gaps.is_some() {
                    seeds.resize_with(tick - 1, Vec::new);
                }
                let outputs = &tape.outputs[tick];
                let step = readout.project(outputs, duration as u32, 0)?;
                let weight = weights.map_or(1, |w| w[example][index]) as f32;
                let mut delta = if readout.is_direct() {
                    // Same softmax derivative and phase accounting as the
                    // native head, without any trainable host parameters.
                    readout.accumulate_weighted_head_bias_gradient(
                        &mut batch,
                        &mut report,
                        &step.logits,
                        target,
                        (duration, step.spikes, rows),
                        weight,
                    )
                } else {
                    readout.accumulate_weighted_head_gradients(
                        &mut batch,
                        &mut report,
                        &step,
                        target,
                        (period, rows),
                        weight,
                    )
                };
                if let Some(pair) = &pair_adjoints {
                    pair.add_to(example, index + 1, &mut delta);
                }
                // Direct logits are normalized by one shared temperature.
                // backward_readout_rows applies its derivative exactly once.
                let features = if readout.is_direct() {
                    delta
                } else {
                    readout.head_feature_seed(&delta)
                };
                let raw = if readout.normalization.tensor().is_some() {
                    readout.gather_readout(std::iter::once(outputs.as_slice()))
                } else {
                    Vec::new()
                };
                let gradient = readout.backward_readout_rows(&raw, features)?;
                seeds.push(if start.is_some() {
                    gradient
                } else {
                    readout.output_seed(&gradient, rows).rows
                });
            }
            let mut released = ReleaseAdjoints::new(
                rows,
                slots,
                &seeds,
                if timing.gaps.is_some() { 1 } else { period },
            );
            released.first_row = start.unwrap_or(0);
            tape.backward_from(self, rule, input, released, &mut batch, |_, _| {});
        }
        if let Some(config) = options.homeostasis {
            self.accumulate_resting_outputs(rule, config, normalization, &mut batch)?;
        }
        if !report.loss.is_finite()
            || !batch.graph.is_finite()
            || !batch.host.is_finite()
            || !batch.memory.is_finite()
            || !batch.bias.is_finite()
        {
            return Err("non-finite activity language loss or gradients".into());
        }
        let plastic = self.prepare_optimizer_batch(&mut batch, normalization, false)?;
        // CPU recording already advances the host clock. A device recording
        // must account for the same transitions, including zero-weight targets.
        #[cfg(feature = "cuda")]
        let recorded_steps = if options.device.is_some() {
            let active = u64::try_from(report.tokens)?
                .checked_mul(period as u64)
                .ok_or("device trajectory step count overflow")?;
            options
                .timing
                .gaps
                .into_iter()
                .flatten()
                .flatten()
                .try_fold(active, |n, &delay| n.checked_add(delay as u64))
                .ok_or("device pause count overflow")?
        } else {
            0
        };
        #[cfg(not(feature = "cuda"))]
        let recorded_steps = 0;
        let plan = self.structural_plan(&batch.graph, growth, pruning, recorded_steps)?;
        self.apply(&batch, &plan, factor, false, &plastic, 0.0)?;
        if let Some(progress) = &mut self.phase {
            progress.updates = progress.updates.saturating_add(batch.updates);
            progress.pending_changes = progress.pending_changes.saturating_add(plan.len() as u64);
        }
        report.loss /= normalization as f32;
        Ok((report, plan))
    }

    fn accumulate_resting_outputs(
        &mut self,
        rule: ActivityTrace,
        config: OutputHomeostasis,
        normalization: usize,
        batch: &mut Batch,
    ) -> TokenResult<()> {
        let tape = FastTape::record_silence(self, rule, config.ticks)?;
        let rows = self.execution.edges().rows();
        let start = readout_start(&self.readout_rows);
        let readout = self.sequence_parts().0;
        let logits = readout.project(&tape.outputs[config.ticks], 0, 0)?.logits;
        let width = logits.len() as f64;
        let mean = logits.iter().map(|&z| f64::from(z)).sum::<f64>() / width;
        // The optimizer divides the whole batch by the number of predictions.
        // Compensate so the coefficient of variance is independent of batch size.
        let scale = f64::from(config.strength) * normalization as f64 / width;
        let logit_seed = logits
            .iter()
            .map(|&z| ((f64::from(z) - mean) * scale) as f32)
            .collect();
        let seed = readout.backward_readout_rows(&[], logit_seed)?;
        if seed.iter().any(|value| !value.is_finite()) {
            return Err("non-finite output homeostasis gradient".into());
        }
        let seed = if start.is_some() {
            seed
        } else {
            readout.output_seed(&seed, rows).rows
        };
        let mut released = ReleaseAdjoints::terminal(rows, config.ticks, &seed);
        released.first_row = start.unwrap_or(0);
        tape.backward_from(self, rule, &[], released, batch, |_, _| {});
        Ok(())
    }

    /// Score next-token targets at the configured period for direct ports
    /// or four ticks for the reference model. The weights remain fixed.
    pub fn evaluate_activity_language(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.evaluate_activity_language_observed(rule, sequences, |_, _, _| {})
    }

    /// Also exposes each scored prediction and its target. The observer
    /// receives the zero-based target position within its sequence.
    pub fn evaluate_activity_language_observed(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        mut observe: impl FnMut(usize, usize, &TokenStep),
    ) -> TokenResult<SequenceReport> {
        self.validate_language_sequences(sequences)?;
        // Preflight before resetting any sequence.
        let drive = self.fast_drive();
        drop(self.activity_stream(drive.kernel(), rule)?);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        for tokens in sequences {
            self.reset_state()?;
            self.clear_synaptic_trace();
            let mut stream = self.activity_stream(drive.kernel(), rule)?;
            for (position, pair) in tokens.windows(2).enumerate() {
                for tick in 0..drive.period {
                    stream.tick(drive.input(pair[0], tick))?;
                }
                let step = stream.observe()?;
                report.loss += cross_entropy(&step.logits, pair[1]);
                report.tokens += 1;
                observe(position + 1, pair[1], &step);
            }
        }
        if !report.loss.is_finite() {
            return Err("non-finite activity language loss".into());
        }
        report.loss /= report.tokens as f32;
        Ok(report)
    }

    fn validate_language_sequences(&self, sequences: &[Vec<usize>]) -> TokenResult<()> {
        if sequences.is_empty()
            || sequences.iter().any(|tokens| {
                tokens.len() < 2 || tokens.iter().any(|&token| token >= self.vocab_size)
            })
        {
            return Err("expected nonempty activity language batch of valid token pairs".into());
        }
        Ok(())
    }
}

// Oja consumes the same fixed source gates as Fast's backward pass. Feed it
// one transition at a time so this option does not retain per-edge gates
// for the entire sequence. The rule uses only the activity rows and gates.
fn observe_local_activity(
    local: &mut LocalUpdates,
    tape: &FastTape,
    lane: &IterativeExecution,
) -> TokenResult<()> {
    let edges = lane.edges();
    let delivery = lane
        .config()
        .routing
        .fixed_source_gate()
        .ok_or("local activity requires fixed source gates")?;
    let mut buffer = Tape::new();
    let mut source_gates = vec![0.0; edges.rows()];
    for (tick, pair) in tape.outputs.windows(2).enumerate() {
        for (gate, &output) in source_gates.iter_mut().zip(&pair[0]) {
            *gate = delivery.gate(output);
        }
        buffer.push(UnrolledStep {
            step: (tick + 1) as u32,
            time: SimTime::ZERO,
            outputs_before: pair[0].clone(),
            outputs_after: pair[1].clone(),
            gates: edges
                .sources()
                .iter()
                .map(|&source| source_gates[source as usize])
                .collect(),
            delivered: Vec::new(),
        });
        local.observe(&buffer)?;
        buffer.clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelSize, NeuralTokenConfig, NeuralTokenModel, SynapticWriteGate};
    use nerva::training::{TransitionConfig, TransitionReason};

    fn language_setup() -> TokenResult<(TokenModel, ActivityTrace)> {
        let size = ModelSize {
            neurons: 24,
            layers: 4,
            degree: 7,
            steps: 4,
            context_length: 128,
            vocabulary_size: 8,
        };
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        Ok((
            TokenModel::from_size_with_seed(size, 12201)?.into_model(),
            rule,
        ))
    }

    #[test]
    fn slow_budget_only_limits_the_shared_update() -> TokenResult<()> {
        use nerva::core::continuous::SlowState;
        let (_, rule) = language_setup()?;
        let seq = [vec![1, 3, 2, 1], vec![1, 2, 3, 0]];
        let mut m = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        let run = |m: &mut NeuralTokenModel, budget| {
            m.train_activity_language_with_drift_limit(
                rule,
                &seq,
                NeuralBatchConfig::default(),
                0,
                budget,
            )
        };
        assert!(run(&mut m, Some(1.)).is_err());
        let start = SlowState {
            retention: 0.94,
            input_gain: 0.2,
            coupling: -0.4,
        };
        m.initialize_slow_state(start)?;
        let original = m.training_checkpoint()?;
        for invalid in [-1., f64::INFINITY, f64::NAN] {
            assert!(run(&mut m, Some(invalid)).is_err());
        }
        let baseline = m.train_activity_language(rule, &seq)?;
        let fitted = m.execution().continuous_params().unwrap().slow.unwrap();
        let delta = start.drift_bound(fitted).unwrap();
        assert!(delta > 0.);
        for limit in [0., delta / 3., delta, delta * 2.] {
            let mut clone = NeuralTokenModel::from_checkpoint(&original)?;
            let (stats, plan) = run(&mut clone, Some(limit))?;
            assert!(plan.is_empty());
            assert_eq!(baseline.loss, stats.loss);
            let accepted = clone.execution().continuous_params().unwrap().slow.unwrap();
            assert_eq!(Some(accepted), start.limit_drift(fitted, limit));
            assert!(start.drift_bound(accepted).unwrap() <= limit);
            assert_eq!(
                m.execution().edges().amplitudes(),
                clone.execution().edges().amplitudes()
            );
        }
        Ok(())
    }

    #[test]
    fn resting_output_gradient_matches_finite_differences_at_an_odd_tick() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let options = NeuralTokenConfig {
            temperature: 0.31,
            ..Default::default()
        };
        let config = OutputHomeostasis {
            strength: 2.0,
            ticks: 5,
        };
        let (graph, inputs, mut outputs) = NeuralTokenModel::seed_graph(32, 4, 3, options.seed)?;
        outputs.reverse();
        let bias = outputs[1];
        let build = |offset| -> TokenResult<TokenModel> {
            let mut model = NeuralTokenModel::from_network(
                graph.clone(),
                inputs.clone(),
                outputs.clone(),
                options,
            )?
            .inner;
            model.use_trainable_bias_offsets(BTreeMap::from([(bias, offset)]))?;
            Ok(model)
        };
        let mut model = build(0.13)?;
        let n = 3;
        let mut batch = Batch::new(
            model.execution.edges().len(),
            model.host_parameters(),
            model.execution.edges().rows(),
        );
        model.accumulate_resting_outputs(rule, config, n, &mut batch)?;
        let row = model.execution.edges().row_of(bias).unwrap();
        let estimate = |offset| -> TokenResult<f64> {
            let mut model = build(offset)?;
            let tape = FastTape::record_silence(&mut model, rule, config.ticks)?;
            let readout = model.sequence_parts().0;
            let logits = readout.project(tape.outputs.last().unwrap(), 0, 0)?.logits;
            let width = logits.len() as f64;
            let mean = logits.iter().map(|&z| f64::from(z)).sum::<f64>() / width;
            let squared = logits
                .iter()
                .map(|&z| (f64::from(z) - mean).powi(2))
                .sum::<f64>();
            Ok(0.5 * (n as f64) * f64::from(config.strength) * squared / width)
        };
        let difference = (estimate(0.131)? - estimate(0.129)?) / 0.002;
        assert!(difference.abs() > 0.1);
        assert!((f64::from(batch.bias_rows[row]) - difference).abs() < 5e-4);
        Ok(())
    }

    #[test]
    fn matched_silence_with_zero_strength_leaves_updates_identical() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let mut model = NeuralTokenModel::from_size(48, 4, 6, NeuralTokenConfig::default())?;
        model.enable_trainable_cell_biases()?;
        let mut control = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let data = [vec![0, 2, 1, 3], vec![3, 0, 2, 1]];
        for _ in 0..3 {
            let plain = control.train_activity_language(rule, &data)?;
            let matched = model.train_activity_language_homeostatic(
                rule,
                &data,
                OutputHomeostasis {
                    strength: 0.0,
                    ticks: 5,
                },
            )?;
            assert_eq!(plain.loss, matched.loss);
            assert_eq!(plain.tokens, matched.tokens);
            assert_eq!(control.execution().network(), model.execution().network());
            assert_eq!(
                control.execution().continuous_params(),
                model.execution().continuous_params(),
            );
            assert_eq!(
                control.execution().continuous_bias_offsets(),
                model.execution().continuous_bias_offsets(),
            );
        }
        Ok(())
    }

    #[test]
    fn rescaling_target_weights_keeps_the_homeostatic_update_invariant() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let mut model = NeuralTokenModel::from_size(48, 4, 6, NeuralTokenConfig::default())?;
        let bias = model.output_ids()[0];
        model
            .inner
            .use_trainable_bias_offsets(BTreeMap::from([(bias, 0.1)]))?;
        let mut scaled = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let data = [vec![0, 2, 1, 3], vec![3, 0, 2, 1]];
        let options = OutputHomeostasis {
            strength: 2.0,
            ticks: 4,
        };
        let a = model.train_activity_language_homeostatic_weighted(
            rule,
            &data,
            &[vec![1, 2, 4], vec![1, 2, 4]],
            options,
        )?;
        let b = scaled.train_activity_language_homeostatic_weighted(
            rule,
            &data,
            &[vec![2, 4, 8], vec![2, 4, 8]],
            options,
        )?;
        assert_eq!(a.loss, b.loss);
        assert_eq!(model.execution().network(), scaled.execution().network());
        assert_eq!(
            model.execution().continuous_bias_offsets(),
            scaled.execution().continuous_bias_offsets(),
        );
        Ok(())
    }

    #[test]
    fn assignment_with_equal_targets_is_exactly_weighted_training() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let mut ordinary = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut paired = NeuralTokenModel::from_checkpoint(&ordinary.training_checkpoint()?)?;
        let seq = [vec![0, 3, 7, 2, 4], vec![0, 5, 7, 2, 6]];
        let weights = [vec![0, 1, 1, 2], vec![0, 2, 2, 0]];
        assert!(
            paired
                .train_activity_language_paired(rule, &seq, 3, 8, 1.)
                .is_err()
        );
        for (size, pos, temp) in [(1, 3, 1.), (2, 0, 1.), (2, 5, 1.), (2, 3, f32::NAN)] {
            assert!(
                paired
                    .train_activity_language_contrast(
                        rule,
                        &seq[..size],
                        Default::default(),
                        pos,
                        8,
                        temp
                    )
                    .is_err()
            );
            assert_eq!(paired.inner.graph_optimizer.steps(), 0);
        }
        let a = ordinary.train_activity_language_weighted(rule, &seq, &weights)?;
        let b = paired.train_activity_language_contrast(
            rule,
            &seq,
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            3,
            8,
            1.,
        )?;
        assert_eq!(a, b.0);
        assert!(b.1.is_empty());
        assert_eq!(paired.inner.graph_optimizer, ordinary.inner.graph_optimizer);
        assert_eq!(paired.execution().network(), ordinary.execution().network());
        Ok(())
    }

    #[test]
    fn four_decisions_match_direct_backpropagation_including_an_equal_group() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let options = NeuralTokenConfig {
            temperature: 0.31,
            ..Default::default()
        };
        let (graph, inputs, mut outputs) = NeuralTokenModel::seed_graph(64, 8, 7, options.seed)?;
        outputs.rotate_left(2);
        let mut m = NeuralTokenModel::from_network(graph, inputs, outputs, options)?;
        m.enable_trainable_cell_biases()?;
        let mut reference = NeuralTokenModel::from_checkpoint(&m.training_checkpoint()?)?;
        let mut seq = vec![
            vec![0, 3, 7, 2, 4],
            vec![0, 3, 1, 2, 6],
            vec![0, 5, 7, 2, 6],
            vec![0, 5, 1, 2, 4],
        ];
        for (len, pos, t) in [(2, 4, 0.5), (4, 1, 0.), (4, 2, 0.5), (4, 5, 1.)] {
            assert!(
                m.train_activity_language_square(rule, &seq[..len], Default::default(), pos, 32, t)
                    .is_err()
            );
            assert_eq!(m.inner.graph_optimizer.steps(), 0);
        }
        let mut equal = seq.clone();
        for row in &mut equal {
            row[4] = 1;
        }
        seq.extend(equal);
        let mut logits = Vec::new();
        m.evaluate_activity_language_observed(rule, &seq, |_, _, step| {
            logits.push(step.logits.clone())
        })?;
        let margin = [3, 7, 11, 15]
            .into_iter()
            .enumerate()
            .map(|(i, j)| f64::from(logits[j][seq[i][4]]) - f64::from(logits[j][seq[i ^ 1][4]]))
            .sum::<f64>();
        let mut loss = 32. * (-margin / 0.125).exp().ln_1p();
        let slope = (-32. / (1. + (margin / 0.125).exp()) / 0.125) as f32;
        // Eight sequences with four transitions plus one active square of
        // weight 32. The second square has equal targets and no contrast.
        let mut seeds = vec![vec![vec![0.; 64]; 4]; 8];
        for (j, row) in logits.iter().enumerate() {
            let (i, t) = (j / 4, j % 4);
            let target = seq[i][t + 1];
            loss += f64::from(cross_entropy(row, target));
            let mut grad = softmax(row);
            grad[target] -= 1.;
            if i < 4 && t == 3 {
                grad[target] += slope;
                grad[seq[i ^ 1][4]] -= slope;
            }
            for (&k, g) in reference.inner.readout_rows.iter().zip(grad) {
                seeds[i][t][k] = g / options.temperature / 64.;
            }
        }
        let prefixes: Vec<_> = seq.iter().map(|x| x[..4].to_vec()).collect();
        reference
            .inner
            .train_activity_batch(rule, &prefixes, &seeds)?;
        let (report, plan) =
            m.train_activity_language_square(rule, &seq, Default::default(), 4, 32, 0.125)?;
        assert!(plan.is_empty());
        assert_eq!(report.tokens, 32);
        assert!((f64::from(report.loss) - loss / 64.).abs() < 1e-6);
        assert_eq!(reference.inner.graph_optimizer, m.inner.graph_optimizer);
        assert_eq!(reference.execution().network(), m.execution().network());
        assert_eq!(m.inner.host_parameters(), 0);
        Ok(())
    }

    #[test]
    fn direct_losses_match_explicit_output_adjoints_without_host_parameters() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let options = NeuralTokenConfig {
            temperature: 0.31,
            ..NeuralTokenConfig::default()
        };
        let sequences = [vec![0, 3, 7, 2, 4], vec![0, 5, 7, 2, 6]];
        let prefixes = sequences.each_ref().map(|s| s[..4].to_vec());
        let weighted = [vec![0, 1, 1, 2], vec![0, 2, 2, 0]];
        let uniform = [vec![1; 4], vec![1; 4]];
        let pair_temperature = 0.25;
        for (weights, paired) in [
            (&uniform, false),
            (&weighted, false),
            (&uniform, true),
            (&weighted, true),
        ] {
            let (graph, inputs, mut outputs) =
                NeuralTokenModel::seed_graph(64, 8, 7, options.seed)?;
            // Exercise contiguous readout as well as a nontrivial port order.
            if paired {
                outputs.reverse();
            }
            let mut model = NeuralTokenModel::from_network(graph, inputs, outputs, options)?;
            let mut reference = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
            let mut logits = Vec::new();
            model.evaluate_activity_language_observed(rule, &sequences, |_, _, step| {
                logits.push(step.logits.clone())
            })?;
            let mut loss = 0.;
            let mut slope = 0.;
            if paired {
                let margin = [3, 7]
                    .into_iter()
                    .zip([(4, 6), (6, 4)])
                    .map(|(i, (a, b))| f64::from(logits[i][a]) - f64::from(logits[i][b]))
                    .sum::<f64>()
                    / f64::from(pair_temperature);
                loss = 8. * (-margin).exp().ln_1p();
                slope = (-8. / (1. + margin.exp()) / f64::from(pair_temperature)) as f32;
            }
            // Both denominators are powers of two, so we can shift the
            // averaging before the backward pass for a bitwise comparison.
            let denominator = if paired { 16. } else { 8. };
            let mut seeds = vec![vec![vec![0.; 64]; 4]; 2];
            for (i, row) in logits.iter().enumerate() {
                let (s, t) = (i / 4, i % 4);
                let label = sequences[s][t + 1];
                let weight = weights[s][t] as f32;
                loss += f64::from(weight * cross_entropy(row, label));
                let mut gradient = softmax(row);
                gradient[label] -= 1.;
                for x in &mut gradient {
                    *x *= weight;
                }
                if paired && t == 3 {
                    gradient[label] += slope;
                    gradient[sequences[1 - s][4]] -= slope;
                }
                for (&j, g) in reference.inner.readout_rows.iter().zip(gradient) {
                    seeds[s][t][j] = g / options.temperature / denominator;
                }
            }
            reference
                .inner
                .train_activity_batch(rule, &prefixes, &seeds)?;
            let report = if paired && weights == &weighted {
                model
                    .train_activity_language_contrast(
                        rule,
                        &sequences,
                        NeuralBatchConfig {
                            weights: Some(weights),
                            ..Default::default()
                        },
                        4,
                        8,
                        pair_temperature,
                    )?
                    .0
            } else if paired {
                model.train_activity_language_paired(rule, &sequences, 4, 8, pair_temperature)?
            } else if weights == &uniform {
                model.train_activity_language(rule, &sequences)?
            } else {
                model.train_activity_language_weighted(rule, &sequences, weights)?
            };
            assert_eq!(report.tokens, 8);
            assert!((f64::from(report.loss) - loss / f64::from(denominator)).abs() < 1e-6);
            assert_eq!(model.inner.host_parameters(), 0);
            assert_eq!(model.inner.host_optimizer.steps(), 0);
            assert!(model.inner.host_optimizer.first_moments().is_empty());
            assert_eq!(
                model.inner.graph_optimizer.first_moments(),
                reference.inner.graph_optimizer.first_moments()
            );
            assert_eq!(
                model.execution().edges().amplitudes(),
                reference.execution().edges().amplitudes()
            );
            assert_eq!(
                model.execution().continuous_params(),
                reference.execution().continuous_params()
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn direct_cuda_updates_track_cpu_on_a_fixed_graph() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let mut cpu = NeuralTokenModel::from_size(1024, 135, 16, NeuralTokenConfig::default())?;
        let mut hybrid = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
        let sequences = [vec![0, 51, 79, 7, 83], vec![0, 4, 65, 127, 50]];
        hybrid.use_cuda_with_compact_synapse_aggregation(0)?;
        assert!(hybrid.train_activity_language(rule, &sequences).is_err());
        assert_eq!(hybrid.inner.graph_optimizer.steps(), 0);
        hybrid.use_cuda(0)?;
        let mut max_error = 0.0_f32;
        for paired in [false, true] {
            let run = |model: &mut NeuralTokenModel| -> TokenResult<Vec<f32>> {
                let report = if paired {
                    model.train_activity_language_paired(rule, &sequences, 4, 8, 0.25)?
                } else {
                    model.train_activity_language(rule, &sequences)?
                };
                let params = model.execution().continuous_params().unwrap();
                let mut values = vec![report.loss, params.bias, params.memory];
                values.extend(model.execution().edges().amplitudes());
                values.extend(model.inner.graph_optimizer.first_moments());
                model.evaluate_activity_language_observed(
                    rule,
                    &[vec![0, 46, 134, 48, 81]],
                    |_, _, step| values.extend(&step.logits),
                )?;
                Ok(values)
            };
            let (a, b) = (run(&mut cpu)?, run(&mut hybrid)?);
            assert_eq!(a.len(), b.len());
            for (x, y) in a.into_iter().zip(b) {
                let error = (x - y).abs();
                assert!(error <= 2e-5, "absolute error {error}");
                max_error = max_error.max(error);
            }
            assert!(hybrid.inner.cuda.is_some());
            assert_eq!(hybrid.inner.host_optimizer.steps(), 0);
        }
        println!("max absolute error {max_error}");
        Ok(())
    }

    #[test]
    fn direct_growth_accounts_for_all_ticks_and_keeps_ports_after_restore() -> TokenResult<()> {
        let (_, rule) = language_setup()?;
        let mut model = NeuralTokenModel::from_size(64, 8, 7, NeuralTokenConfig::default())?;
        let ports = (model.input_ids().to_vec(), model.output_ids().to_vec());
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
        let sequences = [vec![1, 0, 2, 4]];
        let growth = Some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: 65,
            initial_weight: Weight::new(0.01)?,
        });
        let (report, plan) =
            model.train_activity_language_with_structure(rule, &sequences, growth, None, None)?;
        assert_eq!(plan.neurons.len(), 1);
        let transition = model
            .observe_training_quality(
                -report.loss,
                PhaseBudgets {
                    updates: 3 * 4 * 64,
                    ..PhaseBudgets::default()
                },
            )?
            .unwrap();
        assert_eq!(transition.reason, TransitionReason::BudgetReached);
        let mut restored = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        assert_eq!(restored.input_ids(), ports.0);
        assert_eq!(restored.output_ids(), ports.1);
        assert_eq!(
            model.train_activity_language(rule, &sequences)?,
            restored.train_activity_language(rule, &sequences)?
        );
        assert_eq!(
            restored.execution().edges().amplitudes(),
            model.execution().edges().amplitudes()
        );
        Ok(())
    }

    #[test]
    fn initialized_inputs_keep_calibration_and_reject_invalid_values_atomically() -> TokenResult<()>
    {
        let (mut model, rule) = language_setup()?;
        let initial = model.host_values();
        let mut values = vec![0.; model.embedding.len()];
        assert!(model.initialize_token_inputs(&values[1..]).is_err());
        let width = model.config.embedding_dim;
        model.use_embedding_scale(2.)?;
        for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
            values[width] = invalid;
            assert!(model.initialize_token_inputs(&values).is_err());
            assert_eq!(model.host_values(), initial);
        }
        // Frozen inputs may exceed the optimizer's embedding clamp.
        values[width] = -1.5;
        values[2 * width - 1] = 0.125;
        model.initialize_token_inputs(&values)?;
        assert_eq!(model.embedding_scale(), 2.);
        assert_eq!(model.embedding, values);
        let drive = model.token_drive(1)?;
        assert_eq!(drive[0], (model.input_ids()[0], -3.));
        assert_eq!(drive[width - 1], (model.input_ids()[width - 1], 0.25));
        assert!(model.token_drive(0)?.iter().all(|&(_, value)| value == 0.));
        model.train_activity_language_fixed_input(rule, &[vec![1, 0, 2]])?;
        let mut restored = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        assert_eq!(restored.embedding, values);
        assert!(
            restored
                .initialize_token_inputs(&initial[..values.len()])
                .is_err()
        );
        restored.train_activity_language(rule, &[vec![1, 0, 2]])?;
        assert_ne!(restored.embedding, values);
        Ok(())
    }

    #[test]
    fn fixed_input_masks_adam_including_decay_while_head_and_graph_follow_full_training()
    -> TokenResult<()> {
        let sequences = [vec![0, 1, 3, 4], vec![0, 2, 3, 5]];
        for paired in [false, true] {
            let (mut fixed, rule) = language_setup()?;
            // Exercise the first update as well as a nonzero Adam history.
            if paired {
                fixed.train_activity_language(rule, &sequences)?;
            }
            let mut reference = TokenModel::from_checkpoint(&fixed.training_checkpoint()?)?;
            let n = fixed.embedding.len();
            let embedding = fixed.embedding.clone();
            let head = fixed.head.clone();
            let before = fixed.host_optimizer.clone();
            fixed.host_optimizer.weight_decay = 0.1;
            reference.host_optimizer.weight_decay = 0.1;
            let (observed, expected) = if paired {
                (
                    fixed
                        .train_activity_language_paired_fixed_input(rule, &sequences, 3, 8, 0.1)?,
                    reference.train_activity_language_paired(rule, &sequences, 3, 8, 0.1)?,
                )
            } else {
                (
                    fixed.train_activity_language_fixed_input(rule, &sequences)?,
                    reference.train_activity_language(rule, &sequences)?,
                )
            };
            assert_eq!(observed, expected);
            assert_eq!(fixed.embedding, embedding);
            assert_ne!(reference.embedding, embedding);
            assert_ne!(fixed.head, head);
            assert_eq!(fixed.head, reference.head);
            assert_eq!(fixed.head_bias, reference.head_bias);
            assert_eq!(
                fixed.execution.continuous_params(),
                reference.execution.continuous_params()
            );
            assert_eq!(
                fixed.execution.edges().amplitudes(),
                reference.execution.edges().amplitudes()
            );
            let after = &fixed.host_optimizer;
            if paired {
                assert!(before.first_moments()[..n].iter().any(|&v| v != 0.));
                assert_eq!(&after.first_moments()[..n], &before.first_moments()[..n]);
                assert_eq!(&after.second_moments()[..n], &before.second_moments()[..n]);
            } else {
                assert!(after.first_moments()[..n].iter().all(|&v| v == 0.));
                assert!(after.second_moments()[..n].iter().all(|&v| v == 0.));
            }
            assert!(
                after.parameter_updates()[..n]
                    .iter()
                    .all(|&count| count == before.steps())
            );
            assert!(
                after.parameter_updates()[n..fixed.host_parameters()]
                    .iter()
                    .all(|&count| count == before.steps() + 1)
            );
        }
        Ok(())
    }

    #[test]
    fn fixed_interfaces_pass_full_gradients_to_graph_and_cells() -> TokenResult<()> {
        let (mut model, rule) = language_setup()?;
        model.configure_graph_output(
            crate::GraphOutput::Distributed {
                width: 6,
                seed: 99100,
            },
            true,
        )?;
        let sequences = [vec![0, 1, 3, 4], vec![0, 2, 3, 5]];
        let initial = model.host_values();
        let weights = model.execution.edges().amplitudes().to_vec();
        let cells = model.execution.continuous_params();
        let mut reference = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        model.host_optimizer.weight_decay = 0.1;
        assert_eq!(
            model.train_activity_language_fixed_interfaces(rule, &sequences)?,
            reference.train_activity_language(rule, &sequences)?
        );
        assert_eq!(model.host_values(), initial);
        assert_ne!(reference.host_values(), initial);
        let n = model.host_parameters();
        assert!(
            model.host_optimizer.parameter_updates()[..n]
                .iter()
                .all(|&x| x == 0)
        );
        assert!(
            model.host_optimizer.first_moments()[..n]
                .iter()
                .all(|&x| x == 0.)
        );
        assert!(
            model.host_optimizer.second_moments()[..n]
                .iter()
                .all(|&x| x == 0.)
        );
        assert_ne!(model.execution.edges().amplitudes(), weights);
        assert_ne!(model.execution.continuous_params(), cells);
        assert_eq!(
            model.execution.edges().amplitudes(),
            reference.execution.edges().amplitudes()
        );
        assert_eq!(
            model.execution.continuous_params(),
            reference.execution.continuous_params()
        );
        assert_eq!(
            model.graph_optimizer.first_moments(),
            reference.graph_optimizer.first_moments()
        );
        assert_eq!(
            model.graph_optimizer.second_moments(),
            reference.graph_optimizer.second_moments()
        );
        Ok(())
    }

    #[test]
    fn paired_language_adds_the_assignment_loss_and_preserves_the_zero_weight_update()
    -> TokenResult<()> {
        let (mut model, rule) = language_setup()?;
        let sequences = [vec![0, 1, 3, 4], vec![0, 2, 3, 5]];
        let checkpoint = model.training_checkpoint()?;
        let mut standard = TokenModel::from_checkpoint(&checkpoint)?;
        let mut zero = TokenModel::from_checkpoint(&checkpoint)?;
        let observed = zero.train_activity_language_paired(rule, &sequences, 3, 0, 0.1)?;
        assert_eq!(
            observed,
            standard.train_activity_language(rule, &sequences)?
        );
        assert_eq!(zero.host_values(), standard.host_values());
        assert_eq!(
            zero.execution.edges().amplitudes(),
            standard.execution.edges().amplitudes()
        );

        assert!(
            model
                .train_activity_language_paired(rule, &sequences[..1], 3, 8, 0.1)
                .is_err()
        );
        assert!(
            model
                .train_activity_language_paired(rule, &sequences, 3, 8, 0.)
                .is_err()
        );
        let mut margins = Vec::new();
        let ordinary = model.evaluate_activity_language_observed(
            rule,
            &sequences,
            |position, target, step| {
                if position == 3 {
                    let other = if target == 4 { 5 } else { 4 };
                    margins.push(f64::from(step.logits[target]) - f64::from(step.logits[other]));
                }
            },
        )?;
        let margin = margins.iter().sum::<f64>() / f64::from(0.1_f32);
        let expectation = (f64::from(ordinary.loss) * 6. + 8. * (-margin).exp().ln_1p()) / 14.;
        let paired = model.train_activity_language_paired(rule, &sequences, 3, 8, 0.1)?;
        assert_eq!(paired.tokens, 6);
        assert!((f64::from(paired.loss) - expectation).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn phased_activity_training_grows_prunes_and_then_fixes_structure() -> TokenResult<()> {
        let size = ModelSize {
            neurons: 128,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: 128,
            vocabulary_size: 8,
        };
        let mut model = TokenModel::from_size_with_seed(size, 12201)?.into_model();
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            max_consolidation_evaluations: 1,
            ..TransitionConfig::default()
        })?);
        let inputs = model.input_ids().to_vec();
        let readouts = model.readout_ids().to_vec();
        let growth = Some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: 132,
            initial_weight: Weight::new(0.02)?,
        });
        let pruning = Some(GradientPruning {
            max_weight: Weight::new(0.07)?,
            max_importance: f32::MAX,
            max_removals: 4,
        });
        let local = Some(LocalOja {
            learning_rate: 0.0005,
        });
        let sequences = [vec![0, 1, 3, 5, 4], vec![0, 6, 2, 1, 2]];
        let (report, birth) =
            model.train_activity_language_with_structure(rule, &sequences, growth, None, local)?;
        assert_eq!((birth.neurons.len(), birth.synapses.len()), (1, 2));
        let transition = model
            .observe_training_quality(
                -report.loss,
                PhaseBudgets {
                    updates: report.tokens as u64 * 4 * size.neurons,
                    ..PhaseBudgets::default()
                },
            )?
            .unwrap();
        assert_eq!(transition.reason, TransitionReason::BudgetReached);
        assert_eq!(transition.to, TrainingPhase::Consolidation);

        model = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let (report, trim) = model
            .train_activity_language_with_structure(rule, &sequences, growth, pruning, local)?;
        assert!(trim.neurons.is_empty() && trim.synapses.is_empty());
        assert_eq!(trim.removed_synapses.len(), 2);
        let transition = model
            .observe_training_quality(-report.loss, PhaseBudgets::default())?
            .unwrap();
        assert_eq!(transition.to, TrainingPhase::FineTuning);

        let mut fixed = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let (_, frozen) = model
            .train_activity_language_with_structure(rule, &sequences, growth, pruning, local)?;
        assert!(frozen.is_empty());
        fixed.train_activity_language(rule, &sequences)?;
        assert_eq!(model.host_values(), fixed.host_values());
        assert_eq!(
            model.execution.edges().amplitudes(),
            fixed.execution.edges().amplitudes()
        );
        assert_eq!(model.input_ids(), inputs);
        assert_eq!(model.readout_ids(), readouts);

        let weights = model.host_values();
        let graph = model.execution.network().clone();
        model.enter_inference();
        assert!(model.train_activity_language(rule, &sequences).is_err());
        model.evaluate_activity_language(rule, &sequences)?;
        assert!(
            model
                .execution
                .synaptic_trace()
                .iter()
                .any(|&trace| trace != 0.)
        );
        assert_eq!(model.host_values(), weights);
        assert_eq!(model.execution.network(), &graph);
        Ok(())
    }

    #[test]
    fn trains_the_same_loss_as_the_inference_stream_and_updates_all_parts() -> TokenResult<()> {
        let size = ModelSize {
            neurons: 24,
            layers: 4,
            degree: 7,
            steps: 4,
            context_length: 128,
            vocabulary_size: 8,
        };
        let mut model = TokenModel::from_size_with_seed(size, 12201)?.into_model();
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let batch = [vec![0, 1, 3, 5, 4], vec![0, 1, 3, 5]];
        let before = model.evaluate_activity_language(rule, &batch)?;
        let head = model.head.clone();
        let embedding = model.embedding.clone();
        let edges = model.execution.edges().amplitudes().to_vec();
        let first = model.train_activity_language(rule, &batch)?;
        assert_eq!(before, first);
        assert_ne!(model.head, head);
        assert_ne!(model.embedding, embedding);
        assert_ne!(model.execution.edges().amplitudes(), &edges);
        for _ in 0..4 {
            model.train_activity_language(rule, &batch)?;
        }
        assert!(model.evaluate_activity_language(rule, &batch)?.loss < before.loss);
        let checkpoint = model.training_checkpoint()?;
        let mut resumed = TokenModel::from_checkpoint(&checkpoint)?;
        assert_eq!(
            model.train_activity_language(rule, &batch)?,
            resumed.train_activity_language(rule, &batch)?
        );
        assert_eq!(model.host_values(), resumed.host_values());
        assert_eq!(
            model.execution.edges().amplitudes(),
            resumed.execution.edges().amplitudes()
        );
        assert!(model.train_activity_language(rule, &[vec![0, 8]]).is_err());
        Ok(())
    }

    #[test]
    fn weighted_language_normalizes_the_loss_and_preserves_uniform_updates() -> TokenResult<()> {
        let size = ModelSize {
            neurons: 24,
            layers: 4,
            degree: 7,
            steps: 4,
            context_length: 128,
            vocabulary_size: 8,
        };
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let mut model = TokenModel::from_size_with_seed(size, 12201)?.into_model();
        let mut uniform = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let batch = [vec![0, 1, 3, 5]];
        let observed = uniform.train_activity_language_weighted(rule, &batch, &[vec![2; 3]])?;
        assert_eq!(observed, model.train_activity_language(rule, &batch)?);
        assert_eq!(model.host_values(), uniform.host_values());
        assert_eq!(
            model.execution.edges().amplitudes(),
            uniform.execution.edges().amplitudes()
        );

        assert!(
            model
                .train_activity_language_weighted(rule, &batch, &[vec![0; 3]])
                .is_err()
        );
        assert!(
            model
                .train_activity_language_weighted(rule, &batch, &[vec![1; 2]])
                .is_err()
        );
        let weights = [3., 0., 8.];
        let mut expected = 0.;
        model.evaluate_activity_language_observed(rule, &batch, |position, target, step| {
            expected += weights[position - 1] * cross_entropy(&step.logits, target);
        })?;
        let weighted = model.train_activity_language_weighted(rule, &batch, &[vec![3, 0, 8]])?;
        assert_eq!(weighted.tokens, 3);
        assert!((weighted.loss - expected / 11.).abs() < 1e-6);
        Ok(())
    }
}
