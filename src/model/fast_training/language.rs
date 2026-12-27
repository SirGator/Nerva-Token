//! Next-token supervision through the native readout and Fast trajectory.
use super::*;
use nerva::training::UnrolledStep;

mod paired;
use paired::PairObjective;

#[derive(Default)]
struct Plasticity {
    growth: Option<GradientGrowth>,
    pruning: Option<GradientPruning>,
    local: Option<LocalOja>,
    frozen_table: Option<FrozenTable>,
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
        self.train_activity_language_impl(rule, sequences, None, None, Plasticity::default())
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
            Plasticity {
                frozen_table: Some(table),
                ..Plasticity::default()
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
            Plasticity::default(),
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
                weight,
                temperature,
            }),
            Plasticity {
                frozen_table,
                ..Plasticity::default()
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
            Plasticity {
                growth,
                pruning,
                local,
                frozen_table: None,
            },
        )
    }

    fn train_activity_language_impl(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: Option<&[Vec<u32>]>,
        paired: Option<PairObjective>,
        plasticity: Plasticity,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.validate_language_sequences(sequences)?;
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
            self.phase_plasticity(plasticity.growth, plasticity.pruning, plasticity.local);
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
        batch.frozen_table = plasticity.frozen_table;
        batch.local = local
            .map(|rule| LocalUpdates::new(rule, &self.execution))
            .transpose()?;
        let pair_adjoints = paired
            .filter(|objective| objective.weight > 0)
            .map(|objective| objective.prepare(self, rule, sequences, &mut batch))
            .transpose()?;
        let normalization = normalization
            .checked_add(pair_adjoints.as_ref().map_or(0, |pair| pair.normalization))
            .ok_or("activity language loss weight sum overflows")?;
        let mut report = SequenceReport {
            tokens: 0,
            loss: pair_adjoints.as_ref().map_or(0., |pair| pair.loss),
            spikes: 0,
        };
        let start = readout_start(&self.readout_rows);
        for (example, tokens) in sequences.iter().enumerate() {
            let input = &tokens[..tokens.len() - 1];
            let tape = FastTape::record(self, rule, input)?;
            if let Some(local) = &mut batch.local {
                observe_local_activity(local, &tape, self.execution.edges())?;
            }
            let readout = self.sequence_parts().0;
            let mut seeds = Vec::with_capacity(input.len());
            for (index, &target) in tokens[1..].iter().enumerate() {
                let outputs = &tape.outputs[(index + 1) * K];
                let step = readout.project(outputs, K as u32, 0)?;
                let weight = weights.map_or(1, |w| w[example][index]) as f32;
                let mut delta = readout.accumulate_weighted_head_gradients(
                    &mut batch,
                    &mut report,
                    &step,
                    target,
                    (K, rows),
                    weight,
                );
                if let Some(pair) = &pair_adjoints {
                    pair.add_to(example, index + 1, &mut delta);
                }
                let features = readout.head_feature_seed(&delta);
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
            let mut released = ReleaseAdjoints::new(rows, input.len(), &seeds);
            released.first_row = start.unwrap_or(0);
            tape.backward_from(self, rule, input, released, &mut batch, |_, _| {});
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
        let plan = self.structural_plan(&batch.graph, growth, pruning)?;
        self.apply(&batch, &plan, factor, false, &plastic, 0.0)?;
        if let Some(progress) = &mut self.phase {
            progress.updates = progress.updates.saturating_add(batch.updates);
            progress.pending_changes = progress.pending_changes.saturating_add(plan.len() as u64);
        }
        report.loss /= normalization as f32;
        Ok((report, plan))
    }

    /// Score all next-token targets using exactly four ticks of the activity
    /// stream per input. The model weights remain fixed across the sequences.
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
        drop(self.activity_stream(&[1.; K], rule)?);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        for tokens in sequences {
            self.reset_state()?;
            self.clear_synaptic_trace();
            let mut stream = self.activity_stream(&[1.; K], rule)?;
            for (position, pair) in tokens.windows(2).enumerate() {
                for tick in 0..K {
                    stream.tick((tick == 0).then_some(pair[0]))?;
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

// Oja consumes the same fixed soft gates as Fast's backward pass. Feed it
// one transition at a time so this option does not retain per-edge gates
// for the entire sequence. The rule uses only the activity rows and gates.
fn observe_local_activity(
    local: &mut LocalUpdates,
    tape: &FastTape,
    edges: &EdgeTable,
) -> TokenResult<()> {
    let mut buffer = Tape::new();
    let mut source_gates = vec![0.0; edges.rows()];
    for (tick, pair) in tape.outputs.windows(2).enumerate() {
        for (gate, &output) in source_gates.iter_mut().zip(&pair[0]) {
            *gate = logistic(0.5 * output);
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
    use crate::{ModelSize, SynapticWriteGate};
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
        values[width] = -0.5;
        values[2 * width - 1] = 0.125;
        model.initialize_token_inputs(&values)?;
        assert_eq!(model.embedding_scale(), 2.);
        assert_eq!(model.embedding, values);
        let drive = model.token_drive(1)?;
        assert_eq!(drive[0], (model.input_ids()[0], -1.));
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
