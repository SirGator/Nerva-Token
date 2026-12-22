use super::*;
use crate::{
    AssociativeKeyProjection, AssociativeReadout, AssociativeWriteGate, GatedAssociativeReadout,
    MultiScaleReadout,
    memory::{ProjectedAssociation, associative_input, mix_associative_features, mix_features},
};
use nerva::framework::mechanism::{
    AssociativeGradients, CompressionError, ExecutionMode, GatedAssociativeMemory, Mechanism,
    MultiScaleGradients, MultiScaleMemory, RecurrentTape,
};

enum MemoryReadout<'a> {
    MultiScale(&'a mut MultiScaleReadout),
    Associative(
        &'a mut AssociativeReadout,
        AssociativeKeyProjection,
        Option<(&'a mut AssociativeWriteGate, Option<Sgd>)>,
    ),
}

enum TrainingMemory {
    MultiScale(MultiScaleMemory),
    Associative(GatedAssociativeMemory, AssociativeKeyProjection),
}

enum TrainingTape<'a> {
    MultiScale(RecurrentTape<'a, MultiScaleMemory, &'a [f32]>),
    Associative(
        &'a [ProjectedAssociation],
        RecurrentTape<'a, GatedAssociativeMemory, ProjectedAssociation>,
        AssociativeKeyProjection,
    ),
}

fn add_associative_seed(
    direct: &mut [f32],
    projection: &ProjectedAssociation,
    gradient: &AssociativeGradients,
    key_projection: AssociativeKeyProjection,
) -> Result<(), CompressionError> {
    let write = gradient
        .write
        .as_ref()
        .expect("recorded write has a gradient");
    let unit_key = &projection.input.association.query;
    let dot: f64 = unit_key
        .iter()
        .zip(gradient.query.iter().zip(&write.key))
        .map(|(&unit, (&query, &key))| f64::from(unit) * (f64::from(query) + f64::from(key)))
        .sum();
    let normalized = unit_key
        .iter()
        .zip(gradient.query.iter().zip(&write.key))
        .map(|(&unit, (&query, &key))| {
            // The normalization path is held fixed at a zero projection.
            if projection.norm == 0.0 {
                0.0
            } else {
                (f64::from(query) + f64::from(key) - f64::from(unit) * dot) / projection.norm
            }
        });
    if key_projection.is_identity() {
        for ((direct, key_seed), &value) in direct.iter_mut().zip(normalized).zip(&write.value) {
            *direct += (key_seed + f64::from(value)) as f32;
        }
    } else {
        let compact: Vec<_> = normalized.map(|seed| seed as f32).collect();
        let expanded = key_projection.backward(direct.len(), &compact)?;
        for ((direct, key_seed), &value) in direct.iter_mut().zip(expanded).zip(&write.value) {
            *direct += key_seed + value;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct MemoryTraining {
    step_limit: NonZeroUsize,
    supervision_start: usize,
    joint: bool,
}

impl TokenModel {
    /// Enables the existing continuous backbone's slow state without
    /// rebuilding the graph or resetting the optimizer.
    pub fn use_backbone_slow_state(
        &mut self,
        slow: nerva::core::continuous::SlowState,
    ) -> TokenResult<()> {
        let mut params = self
            .execution
            .continuous_params()
            .ok_or("slow state requires a continuous backbone")?;
        params.slow = Some(slow);
        self.execution.set_continuous_params(params)?;
        Ok(())
    }

    /// Train the vocabulary projection and the shared memory retentions on
    /// next-token loss. The embedding, backbone and topology are frozen.
    /// Each sequence starts from zero memory and must fit the tape budget.
    pub fn train_readout_with_memory(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_readout_with_memory_on_suffix(
            sequences,
            options,
            retention_optimizer,
            step_limit,
            0,
        )
    }

    /// Train the vocabulary projection and retentions on a prediction suffix
    /// while leaving the embedding, backbone and topology frozen.
    pub fn train_readout_with_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_memory_batch(
            sequences,
            MemoryReadout::MultiScale(options),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: false,
            },
        )
    }

    /// Train the continuous backbone, embeddings, vocabulary projection and
    /// retentions together. Topology stays fixed and both recurrent tapes
    /// are bounded by the supplied number of predictions per sequence.
    pub fn train_batch_with_memory(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_memory_on_suffix(
            sequences,
            options,
            retention_optimizer,
            step_limit,
            0,
        )
    }

    /// Score only a suffix, while retaining the prefix for forward state
    /// and backward credit assignment through both recurrent systems.
    pub fn train_batch_with_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::MultiScale(options),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
            },
        )
    }

    /// Train the vocabulary projection and associative retention on a
    /// suffix while freezing the backbone, embeddings and topology.
    pub fn train_readout_with_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_readout_with_projected_associative_memory_on_suffix(
            sequences,
            options,
            NonZeroUsize::MIN,
            retention_optimizer,
            step_limit,
            first_supervised_prediction,
        )
    }

    /// Train the vocabulary projection and retention using projected keys.
    pub fn train_readout_with_projected_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(options, key_projection.into(), None),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: false,
            },
        )
    }

    /// Train the continuous backbone and associative memory retention
    /// through both recurrent states, with fixed topology.
    pub fn train_batch_with_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_projected_associative_memory_on_suffix(
            sequences,
            options,
            NonZeroUsize::MIN,
            retention_optimizer,
            step_limit,
            first_supervised_prediction,
        )
    }

    /// Train the continuous backbone through key and query
    /// projections and the recurrent associative state.
    pub fn train_batch_with_projected_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(options, key_projection.into(), None),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
            },
        )
    }

    /// Train a causal write gate from next-token loss through both the
    /// associative memory and the continuous backbone. Use `None` to freeze
    /// the corresponding retention or gate parameters.
    pub fn train_batch_with_gated_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut GatedAssociativeReadout,
        retention_optimizer: Option<Sgd>,
        gate_optimizer: Option<Sgd>,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                &mut readout.options,
                readout.key_projection,
                Some((&mut readout.gate, gate_optimizer)),
            ),
            retention_optimizer,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
            },
        )
    }

    fn train_memory_batch(
        &mut self,
        sequences: &[Vec<usize>],
        options: MemoryReadout<'_>,
        retention_optimizer: Option<Sgd>,
        training: MemoryTraining,
    ) -> TokenResult<SequenceReport> {
        let MemoryTraining {
            step_limit,
            supervision_start,
            joint,
        } = training;
        if self.inference || self.quantized.is_some() {
            return Err("memory readout training requires a trainable unquantized model".into());
        }
        if sequences.is_empty() {
            return Err("a batch needs at least one sequence".into());
        }
        for sequence in sequences {
            self.validate_sequence(sequence)?;
            if supervision_start >= sequence.len() - 1 {
                return Err("each sequence must contain a supervised prediction".into());
            }
            if sequence.len() - 1 > step_limit.get() {
                return Err("memory training sequence exceeds the tape budget".into());
            }
        }

        let width = self.config.readout_width;
        let (memory, mix) = match &options {
            MemoryReadout::MultiScale(options) => (
                TrainingMemory::MultiScale(options.build(width)?),
                options.mix,
            ),
            MemoryReadout::Associative(options, key_projection, _) => (
                TrainingMemory::Associative(
                    GatedAssociativeMemory(options.build_with_projection(width, *key_projection)?),
                    *key_projection,
                ),
                options.mix,
            ),
        };
        let settings = self.phase_settings();
        let factor = settings.map_or(1.0, |settings| settings.learning_rate_factor);
        let train_routing = self.config.train_routing
            && settings.is_none_or(|settings| settings.routing_dynamics == RoutingDynamics::High);
        let head_rate = self.config.head_learning_rate * factor;
        if !head_rate.is_finite()
            || (joint && !(self.config.backbone_learning_rate * factor).is_finite())
        {
            return Err("scaled learning rates must be finite".into());
        }
        let scale_rate = |rate: Option<Sgd>| {
            rate.filter(|_| mix != 0.0 && factor > 0.0)
                .map(|rate| Sgd::new(rate.learning_rate * factor))
                .transpose()
        };
        let retention_optimizer = scale_rate(retention_optimizer)?;
        let write_gate = match &options {
            MemoryReadout::Associative(_, _, Some((gate, rate))) => {
                gate.validate(width)?;
                Some((&**gate, scale_rate(*rate)?))
            }
            _ => None,
        };
        let mut gate_gradients = vec![0.0_f64; if write_gate.is_some() { width + 1 } else { 0 }];
        let scales = match &memory {
            TrainingMemory::MultiScale(memory) => memory.retentions().len(),
            TrainingMemory::Associative(_, _) => 1,
        };
        let (edges, rows) = if joint {
            (self.execution.edges().len(), self.execution.edges().rows())
        } else {
            (0, 0)
        };
        let mut batch = Batch::new(edges, self.host_parameters(), rows);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.0,
            spikes: 0,
        };
        let mut retention_gradients = Vec::new();
        let mut associative_gradients = Vec::new();

        for sequence in sequences {
            self.reset_state()?;
            let mut steps = Vec::with_capacity(sequence.len() - 1);
            let mut backbone_tape = Vec::new();
            for &token in &sequence[..sequence.len() - 1] {
                if joint {
                    let (model, execution) = self.sequence_parts();
                    let (step, tape) = model.run_token(execution, token)?;
                    steps.push(step);
                    backbone_tape.push(tape);
                } else {
                    let (model, execution) = self.sequence_parts();
                    let report = execution.run_inference(&model.token_input(token)?)?;
                    let raw = model.gather_readout(std::iter::once(execution.outputs()));
                    steps.push(TokenStep {
                        features: model.normalize_readout_rows(&raw)?,
                        logits: Vec::new(),
                        spikes: report.spikes,
                        steps: report.steps,
                    });
                }
            }
            let features = steps
                .iter()
                .map(|step| step.features.as_slice())
                .collect::<Vec<_>>();
            let associative_inputs;
            let tape = if mix == 0.0 {
                None
            } else {
                Some(match &memory {
                    TrainingMemory::MultiScale(memory) => {
                        TrainingTape::MultiScale(RecurrentTape::record(
                            memory,
                            &features,
                            memory.initial_state()?,
                            ExecutionMode::Research,
                            step_limit.get(),
                        )?)
                    }
                    TrainingMemory::Associative(memory, key_projection) => {
                        associative_inputs = features
                            .iter()
                            .map(|features| {
                                let mut projection = associative_input(features, *key_projection)?;
                                projection.input.strength =
                                    write_gate.map(|(gate, _)| gate.strength(features));
                                Ok::<_, CompressionError>(projection)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        TrainingTape::Associative(
                            &associative_inputs,
                            RecurrentTape::record(
                                memory,
                                &associative_inputs,
                                memory.initial_state()?,
                                ExecutionMode::Research,
                                step_limit.get(),
                            )?,
                            *key_projection,
                        )
                    }
                })
            };
            let mut cotangents = Vec::new();
            let mut direct_seeds = Vec::new();
            for (index, (step, &target)) in steps.iter().zip(&sequence[1..]).enumerate() {
                let (model, execution) = self.sequence_parts();
                if index < supervision_start {
                    batch.count_unscored(
                        &mut report,
                        step.spikes,
                        step.steps as usize,
                        execution.edges().rows(),
                    );
                    if joint {
                        direct_seeds.push(vec![0.0; model.width]);
                    }
                    if tape.is_some() && (joint || retention_optimizer.is_some()) {
                        cotangents.push(vec![0.0; model.width * scales]);
                    }
                    continue;
                }
                let mut readout = step.clone();
                if let Some(tape) = &tape {
                    match tape {
                        TrainingTape::MultiScale(tape) => {
                            mix_features(&mut readout.features, &tape.outputs()[index], mix, scales)
                        }
                        TrainingTape::Associative(_, tape, _) => mix_associative_features(
                            &mut readout.features,
                            &tape.outputs()[index],
                            mix,
                        ),
                    }
                }
                if !joint || tape.is_some() {
                    readout.logits = model.readout_logits(&readout.features)?;
                }
                let delta = model.accumulate_head_gradients(
                    &mut batch,
                    &mut report,
                    &readout,
                    target,
                    step.steps as usize,
                    execution.edges().rows(),
                );
                if joint || retention_optimizer.is_some() {
                    let seed = model.head_feature_seed(&delta);
                    if tape.is_some() {
                        let from_memory = seed
                            .iter()
                            .map(|&value| value * (mix / scales as f32))
                            .collect::<Vec<_>>();
                        cotangents.push(from_memory.repeat(scales));
                    }
                    if joint {
                        direct_seeds.push(
                            seed.into_iter()
                                .map(|seed| (1.0 - mix) * seed)
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }

            if let Some(tape) = tape.filter(|_| joint || retention_optimizer.is_some()) {
                match tape {
                    TrainingTape::MultiScale(tape) => {
                        let terminal = vec![0.0; tape.final_state().as_ref().len()];
                        let gradients = tape.backward(&cotangents, &terminal)?;
                        for (direct, memory) in direct_seeds.iter_mut().zip(&gradients) {
                            for (seed, &addition) in direct.iter_mut().zip(&memory.input) {
                                *seed += addition;
                            }
                        }
                        retention_gradients.extend(gradients.into_iter().map(|gradient| {
                            MultiScaleGradients {
                                retentions: gradient.retentions,
                                input: Vec::new(),
                                previous_state: Vec::new(),
                            }
                        }));
                    }
                    TrainingTape::Associative(inputs, tape, key_projection) => {
                        let terminal = vec![0.0; tape.final_state().as_ref().len()];
                        let gradients = tape.backward(&cotangents, &terminal)?;
                        // Inputs and gradients share the forward step order.
                        for (index, (input, gradient)) in inputs.iter().zip(&gradients).enumerate()
                        {
                            let direct = direct_seeds.get_mut(index);
                            if let Some(direct) = direct {
                                add_associative_seed(
                                    direct,
                                    input,
                                    &gradient.association,
                                    key_projection,
                                )?;
                                if let (Some((gate, _)), Some(strength)) =
                                    (write_gate, input.input.strength)
                                {
                                    let score_seed =
                                        gradient.strength * strength * (1.0 - strength);
                                    gate_gradients[width] += f64::from(score_seed);
                                    for ((seed, total), (&weight, &feature)) in direct
                                        .iter_mut()
                                        .zip(&mut gate_gradients[..width])
                                        .zip(gate.weights.iter().zip(features[index]))
                                    {
                                        *seed += score_seed * weight;
                                        *total += f64::from(score_seed) * f64::from(feature);
                                    }
                                }
                            }
                        }
                        associative_gradients.extend(gradients.into_iter().map(|gradient| {
                            AssociativeGradients {
                                query: Vec::new(),
                                previous_state: Vec::new(),
                                write: gradient.association.write.map(|write| {
                                    nerva::framework::mechanism::AssociationWriteGradients {
                                        key: Vec::new(),
                                        value: Vec::new(),
                                        retention: write.retention,
                                    }
                                }),
                            }
                        }));
                    }
                }
            }
            if joint {
                let (model, execution) = self.sequence_parts();
                let kernel = StraightThroughBackward::from_execution(execution);
                let mut sequence_tape = Vec::with_capacity(backbone_tape.len());
                for ((&token, tape), seed) in sequence.iter().zip(backbone_tape).zip(direct_seeds) {
                    let output = model.readout_seed(seed, &tape, rows)?;
                    sequence_tape.push((token, tape, output));
                }
                model.backward_sequence(&kernel, &mut batch, &mut sequence_tape)?;
            }
        }

        let inverse_tokens = 1.0 / report.tokens as f32;
        report.loss *= inverse_tokens;

        let next_memory = retention_optimizer
            .map(|optimizer| -> TokenResult<TrainingMemory> {
                Ok(match &memory {
                    TrainingMemory::MultiScale(memory) => {
                        for step in &mut retention_gradients {
                            for value in &mut step.retentions {
                                *value *= inverse_tokens;
                            }
                        }
                        TrainingMemory::MultiScale(
                            optimizer.update_multi_scale_memory(memory, &retention_gradients)?,
                        )
                    }
                    TrainingMemory::Associative(memory, key_projection) => {
                        for step in &mut associative_gradients {
                            if let Some(write) = &mut step.write {
                                write.retention *= inverse_tokens;
                            }
                        }
                        TrainingMemory::Associative(
                            GatedAssociativeMemory(
                                optimizer
                                    .update_associative_memory(&memory.0, &associative_gradients)?,
                            ),
                            *key_projection,
                        )
                    }
                })
            })
            .transpose()?;

        let next_gate = if let Some((gate, Some(optimizer))) = write_gate {
            let clip = f64::from(self.config.gradient_clip);
            let update = |value: f32, gradient: f64| {
                let gradient = (gradient * f64::from(inverse_tokens)).clamp(-clip, clip);
                value - optimizer.learning_rate * gradient as f32
            };
            let result = AssociativeWriteGate {
                weights: gate
                    .weights
                    .iter()
                    .zip(&gate_gradients)
                    .map(|(&value, &gradient)| update(value, gradient))
                    .collect(),
                bias: update(gate.bias, gate_gradients[width]),
            };
            result.validate(width)?;
            Some(result)
        } else {
            None
        };

        if joint {
            let plastic = self.prepare_optimizer_batch(&mut batch, report.tokens, train_routing)?;
            self.apply_fixed_graph_batch(&batch, factor, train_routing, &plastic, head_rate)?;
        } else if head_rate > 0.0 {
            batch.host.scale(inverse_tokens);
            batch.host.clip_global_norm(self.config.gradient_clip);
            let count = self.host_parameters();
            let mut parameters = ParameterBuffers::from_values(self.host_values(), count);
            let mut optimizer = self.host_optimizer.clone();
            optimizer.learning_rate = head_rate;
            let mut plastic = vec![true; count];
            plastic[..self.embedding.len()].fill(false);
            optimizer.step_masked(&mut parameters, &batch.host, &plastic)?;
            if !parameters.values().iter().all(|value| value.is_finite()) {
                return Err("memory readout parameter update is nonfinite".into());
            }
            optimizer.learning_rate = self.config.head_learning_rate;
            let head_start = self.embedding.len();
            let bias_start = head_start + self.head.len();
            self.head
                .copy_from_slice(&parameters.values()[head_start..bias_start]);
            self.head_bias
                .copy_from_slice(&parameters.values()[bias_start..count]);
            self.host_optimizer = optimizer;
        }
        match (options, next_memory) {
            (MemoryReadout::MultiScale(options), Some(TrainingMemory::MultiScale(next))) => {
                options.retentions = next.retentions().to_vec();
            }
            (MemoryReadout::Associative(options, _, gate), next) => {
                if let Some(TrainingMemory::Associative(next, _)) = next {
                    options.retention = next.0.retention();
                }
                if let (Some((gate, _)), Some(next)) = (gate, next_gate) {
                    *gate = next;
                }
            }
            (_, None) => {}
            _ => unreachable!("retention update preserves the memory family"),
        }
        if let Some(progress) = &mut self.phase {
            progress.updates = progress.updates.saturating_add(batch.updates);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_associative_gate_matches_native_and_declarative_sessions() -> TokenResult<()> {
        let mut model = TokenModel::new(6, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams {
            memory: 0.2,
            ..ContinuousParams::default()
        })?;
        let mut readout = GatedAssociativeReadout {
            options: AssociativeReadout {
                retention: 0.9,
                mix: 0.5,
                write_rule: crate::AssociativeWriteRule::Delta,
            },
            key_projection: NonZeroUsize::MIN.into(),
            gate: AssociativeWriteGate {
                weights: vec![0.0; model.config().readout_width],
                bias: 0.0,
            },
        };
        let initial_gate = readout.gate.clone();
        let sequences = [vec![0, 1, 2, 0, 1], vec![3, 5, 2, 3, 5]];
        let delta = 0.01;
        let mut bias_gradient = 0.0;
        let mut weight_gradient = 0.0;
        for sequence in &sequences {
            for (coefficient, gradient) in [(0, &mut weight_gradient), (1, &mut bias_gradient)] {
                let mut plus = readout.clone();
                let mut minus = readout.clone();
                if coefficient == 0 {
                    plus.gate.weights[0] += delta;
                    minus.gate.weights[0] -= delta;
                } else {
                    plus.gate.bias += delta;
                    minus.gate.bias -= delta;
                }
                let plus = model
                    .evaluate_gated_associative_memory_suffix(sequence, plus, 2)?
                    .0
                    .loss;
                let minus = model
                    .evaluate_gated_associative_memory_suffix(sequence, minus, 2)?
                    .0
                    .loss;
                *gradient += (plus - minus) / (4.0 * delta);
            }
        }
        let gate_optimizer = Sgd::new(0.2)?;
        let report = model.train_batch_with_gated_associative_memory_on_suffix(
            &sequences,
            &mut readout,
            None,
            Some(gate_optimizer),
            NonZeroUsize::new(4).unwrap(),
            2,
        )?;
        assert_eq!(report.tokens, 4);
        assert_eq!(readout.options.retention, 0.9);
        assert_ne!(readout.gate, initial_gate);
        for (updated, expected) in [
            (readout.gate.bias, bias_gradient),
            (readout.gate.weights[0], weight_gradient),
        ] {
            let actual = -updated / gate_optimizer.learning_rate;
            assert!((actual - expected).abs() < 0.0002, "{actual} vs {expected}");
        }
        let expected =
            model.evaluate_gated_associative_memory_suffix(&sequences[0], readout.clone(), 2)?;
        let context = DeclarativeReadout::GatedAssociative(readout);
        assert_eq!(
            model.evaluate_declarative_suffix(&sequences[0], 2, context.clone())?,
            expected
        );
        {
            let DeclarativeReadout::GatedAssociative(options) = context.clone() else {
                unreachable!()
            };
            let mut session = model.gated_associative_memory_session(options)?;
            let first = session.forward(0)?;
            session.forward(1)?;
            session.reset()?;
            assert_eq!(session.forward(0)?, first);
        }

        #[cfg(feature = "checkpoint")]
        {
            let tokenizer = crate::Tokenizer::from_text("abcdef");
            let path = std::env::temp_dir()
                .join(format!("nerva-gated-association-{}.nt", std::process::id()));
            crate::export_declarative_model(&mut model, &tokenizer, &context, &path)?;
            let restored = crate::load_declarative_model(&path);
            std::fs::remove_file(path)?;
            let (mut inference, _, archived) = restored?;
            assert_eq!(archived, context);
            assert_eq!(
                inference.evaluate_declarative_suffix(&sequences[0], 2, archived)?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn associative_projection_pullback_matches_centered_differences() {
        use nerva::framework::mechanism::AssociationWriteGradients;

        let features = [0.5, -0.3, 0.8];
        let dot = |x: &[f32], y: &[f32]| {
            assert_eq!(x.len(), y.len());
            x.iter()
                .zip(y)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        for projection in [
            AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN),
            AssociativeKeyProjection::BlockMean(NonZeroUsize::new(2).unwrap()),
            AssociativeKeyProjection::BlockMean(NonZeroUsize::new(4).unwrap()),
            AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(2).unwrap()),
            AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(4).unwrap()),
        ] {
            let key_width = projection.encoded_width(features.len());
            let gradient = AssociativeGradients {
                query: [0.4, -0.1, 0.8][..key_width].to_vec(),
                previous_state: vec![],
                write: Some(AssociationWriteGradients {
                    key: [-0.2, 0.3, 0.5][..key_width].to_vec(),
                    value: vec![0.5, -0.6, 0.2],
                    retention: 0.0,
                }),
            };
            let mut analytic = [0.0; 3];
            add_associative_seed(
                &mut analytic,
                &associative_input(&features, projection).unwrap(),
                &gradient,
                projection,
            )
            .unwrap();
            let objective = |features: &[f32]| {
                let input = associative_input(features, projection).unwrap().input;
                let association = input.association.write.unwrap();
                let write = gradient.write.as_ref().unwrap();
                dot(&input.association.query, &gradient.query)
                    + dot(&association.key, &write.key)
                    + dot(&association.value, &write.value)
            };
            for (index, analytic) in analytic.into_iter().enumerate() {
                let (mut plus, mut minus) = (features, features);
                plus[index] += 0.001;
                minus[index] -= 0.001;
                let numeric =
                    (objective(&plus) - objective(&minus)) / f64::from(plus[index] - minus[index]);
                assert!((numeric - f64::from(analytic)).abs() < 0.0001);
            }
        }
    }

    #[test]
    fn memory_training_updates_readout_and_retention_but_keeps_backbone_frozen() -> TokenResult<()>
    {
        let config = TokenConfig {
            seed: 7,
            ..TokenConfig::default()
        };
        let mut model = TokenModel::new(8, config)?;
        let sequences = [vec![1, 2, 1, 2, 1]];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let original_retention = options.retentions.clone();
        let original_head = model.head.clone();
        let original_embedding = model.embedding.clone();
        let optimizer = || {
            ParameterBuffers::from_execution(
                model.execution.network(),
                model.execution.edges(),
                &model.routing,
            )
        };
        let original_graph = optimizer()?;
        let initial_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        let rate = Sgd::new(0.1)?;
        assert!(
            model
                .train_readout_with_memory(&sequences, &mut options, rate, NonZeroUsize::MIN)
                .is_err()
        );
        assert_eq!(model.head, original_head);
        assert_eq!(options.retentions, original_retention);

        let limit = NonZeroUsize::new(4).unwrap();
        for _ in 0..8 {
            model.train_readout_with_memory(&sequences, &mut options, rate, limit)?;
        }
        let final_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        assert!(final_loss < initial_loss);
        assert_ne!(model.head, original_head);
        assert_ne!(options.retentions, original_retention);
        assert!(
            options
                .retentions
                .iter()
                .all(|value| (0.0..=1.0).contains(value))
        );
        assert_eq!(model.embedding, original_embedding);
        assert_eq!(
            original_graph,
            ParameterBuffers::from_execution(
                model.execution.network(),
                model.execution.edges(),
                &model.routing
            )?
        );
        assert!(
            model.host_optimizer.parameter_updates()[..model.embedding.len()]
                .iter()
                .all(|count| *count == 0)
        );
        Ok(())
    }

    #[test]
    fn token_loss_retention_gradient_matches_centered_differences() -> TokenResult<()> {
        let mut model = TokenModel::new(8, TokenConfig::default())?;
        let sequence = vec![1, 2, 1, 2, 1];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let mut expected = Vec::new();
        let delta = 0.002;
        for index in 0..options.retentions.len() {
            let mut plus = options.clone();
            let mut minus = options.clone();
            plus.retentions[index] += delta;
            minus.retentions[index] -= delta;
            let plus = model.evaluate_with_memory(&sequence, plus)?.loss;
            let minus = model.evaluate_with_memory(&sequence, minus)?.loss;
            expected.push((plus - minus) / (2.0 * delta));
        }
        let previous = options.retentions.clone();
        let rate = Sgd::new(0.1)?;
        model.train_readout_with_memory(
            &[sequence],
            &mut options,
            rate,
            NonZeroUsize::new(4).unwrap(),
        )?;
        for ((old, &new), numeric) in previous.into_iter().zip(&options.retentions).zip(expected) {
            let analytic = (old - new) / rate.learning_rate;
            assert!(
                (analytic - numeric).abs() < 0.0002,
                "{analytic} != {numeric}"
            );
        }
        Ok(())
    }

    #[test]
    fn zero_mix_joint_training_matches_existing_sequence_bptt() -> TokenResult<()> {
        let mut baseline = TokenModel::new(8, TokenConfig::default())?;
        baseline.use_continuous_backbone(ContinuousParams::default())?;
        let mut contextual = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
        let sequences = [vec![1, 2, 1, 3, 5]];
        let mut options = MultiScaleReadout {
            mix: 0.0,
            retentions: vec![0.25, 0.75],
        };
        let report = baseline.train_batch_through_sequence(&sequences, None, None)?;
        let observed = contextual.train_batch_with_memory(
            &sequences,
            &mut options,
            Sgd::new(0.1)?,
            NonZeroUsize::new(4).unwrap(),
        )?;
        assert_eq!(report, observed);
        assert_eq!(contextual.host_values(), baseline.host_values());
        assert_eq!(contextual.execution.network(), baseline.execution.network());
        assert_eq!(
            contextual.execution.continuous_params(),
            baseline.execution.continuous_params()
        );
        assert_eq!(options.retentions, [0.25, 0.75]);
        Ok(())
    }

    #[test]
    fn joint_training_updates_graph_and_memory_without_editing_topology() -> TokenResult<()> {
        let mut model = TokenModel::new(8, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams::default())?;
        let sequences = [vec![1, 2, 3, 1, 2]];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let head = model.head.clone();
        let embeddings = model.embedding.clone();
        let ids = model.execution.edges().synapse_ids().to_vec();
        let before = ParameterBuffers::from_execution(
            model.execution.network(),
            model.execution.edges(),
            &model.routing,
        )?;
        let limit = NonZeroUsize::new(4).unwrap();
        let rate = Sgd::new(0.1)?;
        let initial_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        for _ in 0..6 {
            model.train_batch_with_memory(&sequences, &mut options, rate, limit)?;
        }
        let after = ParameterBuffers::from_execution(
            model.execution.network(),
            model.execution.edges(),
            &model.routing,
        )?;
        assert_ne!(before, after);
        assert_ne!(head, model.head);
        assert_ne!(embeddings, model.embedding);
        assert_ne!(options.retentions, [0.25, 0.75]);
        assert_eq!(model.execution.edges().synapse_ids(), ids);
        let final_loss = model.evaluate_with_memory(&sequences[0], options)?.loss;
        assert!(final_loss < initial_loss);
        Ok(())
    }

    #[test]
    fn disabled_memory_suffix_matches_the_existing_suffix_trainer() -> TokenResult<()> {
        let mut baseline = TokenModel::new(8, TokenConfig::default())?;
        baseline.use_continuous_backbone(ContinuousParams::default())?;
        let mut contextual = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
        let sequences = [vec![1, 2, 1, 3, 5]];
        let mut options = MultiScaleReadout {
            mix: 0.0,
            retentions: vec![0.25],
        };
        let report = baseline.train_batch_supervised_suffix(&sequences, 2)?;
        let observed = contextual.train_batch_with_memory_on_suffix(
            &sequences,
            &mut options,
            Sgd::new(0.1)?,
            NonZeroUsize::new(4).unwrap(),
            2,
        )?;
        assert_eq!(report.tokens, 2);
        assert_eq!(report, observed);
        assert_eq!(contextual.host_values(), baseline.host_values());
        assert_eq!(contextual.execution.network(), baseline.execution.network());
        assert_eq!(
            contextual.execution.continuous_params(),
            baseline.execution.continuous_params()
        );
        let (evaluation, correct) = contextual.evaluate_memory_suffix(&sequences[0], options, 2)?;
        assert_eq!(evaluation.tokens, 2);
        assert!(correct <= evaluation.tokens);
        Ok(())
    }
}
