//! Experimental output layouts on a shared, already calibrated graph.
use super::*;

/// Select existing readout cells, retaining their recurrent graph dynamics.
/// Direct and distributed decoders are ordinary dense FP32 matrices in this
/// pilot. Use [TokenModel::train_activity_language_fixed_output] to keep
/// them fixed during training, including after a checkpoint restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphOutput {
    /// One normalized readout feature per token, with identity projection.
    Direct,
    /// Fewer cells than tokens. Each token has a distinct balanced sign code.
    Distributed { width: usize, seed: u64 },
    /// Subset of the original readout with fan-in adjusted initial weights.
    Learned { width: usize },
}

impl TokenModel {
    /// Select evenly spaced output cells from an untrained FP32 model.
    /// No cells, embeddings, calibration scales or learning rates are changed.
    /// Each selected cell retains its own original incoming graph edges.
    ///
    /// With feedback off, block only edges from selected outputs to other
    /// parts of the graph. The result is the number of such edges blocked.
    /// Configure once before training. The regular training API can still
    /// learn the decoder. Freezing it is an explicit choice on each update.
    pub fn configure_graph_output(
        &mut self,
        output: GraphOutput,
        feedback: bool,
    ) -> TokenResult<usize> {
        self.require_fresh_output()?;
        let available = self.readout_ids.len();
        let width = match output {
            GraphOutput::Direct => self.vocab_size,
            GraphOutput::Distributed { width, .. } | GraphOutput::Learned { width } => width,
        };
        if width < 2 || width > available {
            return Err("output width must be between two and the original readout width".into());
        }
        let selected: Vec<_> = (0..width)
            .map(|i| (i as u128 * available as u128 / width as u128) as usize)
            .collect();
        let ids: Vec<_> = selected.iter().map(|&i| self.readout_ids[i]).collect();
        let rows = selected.iter().map(|&i| self.readout_rows[i]).collect();
        let head = match output {
            GraphOutput::Direct => {
                let mut values = vec![0.; width * width];
                for i in 0..width {
                    values[i * width + i] = 1.;
                }
                values
            }
            GraphOutput::Distributed { seed, .. } => sign_codes(self.vocab_size, width, seed)?,
            GraphOutput::Learned { .. } => {
                let gain = (available as f64 / width as f64).sqrt() as f32;
                self.head
                    .chunks_exact(available)
                    .flat_map(|row| selected.iter().map(move |&i| row[i] * gain))
                    .collect()
            }
        };
        let blocked = if feedback {
            0
        } else {
            self.block_output_feedback(&ids)?
        };
        self.config.readout_width = width;
        self.readout_ids = ids;
        self.readout_rows = rows;
        self.head = head;
        self.head_bias.fill(0.);
        Ok(blocked)
    }

    fn require_fresh_output(&self) -> TokenResult<()> {
        if self.graph_optimizer.steps() != 0
            || self.host_optimizer.steps() != 0
            || self.inference
            || self.quantized.is_some()
            || self.attention_scales.is_some()
            || self.execution.continuous_params().is_none()
        {
            return Err(
                "graph output requires a fresh continuous FP32 model without attention scales"
                    .into(),
            );
        }
        Ok(())
    }

    /// Append one fixed excitatory return per output to its strongest
    /// eligible excitatory predecessor. Ties prefer the lowest synapse ID.
    /// Zero amplitude adds the same topology. The original calibration and
    /// incoming budgets are retained. The new base weights count toward
    /// those budgets and still participate in transient Fast modulation.
    pub fn configure_short_output_feedback(&mut self, amplitude: f32) -> TokenResult<usize> {
        self.require_fresh_output()?;
        if !(0.0..=self.config.max_weight).contains(&amplitude)
            || !self.execution.channel_overrides().is_empty()
            || self.short_output_ids().is_ok()
        {
            return Err(
                "invalid return weight, overridden channels or existing short feedback".into(),
            );
        }
        let weight = Weight::new(amplitude)?;
        let network = self.execution.network();
        let outputs: BTreeSet<_> = self.readout_ids.iter().copied().collect();
        let excitatory = |id| {
            network
                .neuron(id)
                .is_some_and(|n| n.polarity() == Polarity::Excitatory)
        };
        let mut added = Vec::with_capacity(outputs.len());
        let SynapseId(mut last) = self.identity_maxima.1;
        for &source in &self.readout_ids {
            if !excitatory(source) {
                return Err("short feedback needs excitatory outputs".into());
            }
            let targets: BTreeSet<_> = network
                .outgoing_synapses(source)?
                .map(|s| s.post())
                .collect();
            let incoming = network
                .incoming_synapses(source)?
                .filter(|s| {
                    s.is_enabled()
                        && s.weight().get() > 0.
                        && excitatory(s.pre())
                        && !outputs.contains(&s.pre())
                        && !targets.contains(&s.pre())
                })
                .max_by(|a, b| {
                    a.weight()
                        .get()
                        .total_cmp(&b.weight().get())
                        .then_with(|| b.id().cmp(&a.id()))
                })
                .ok_or("no eligible predecessor for short feedback")?;
            last = last.checked_add(1).ok_or("feedback ID overflow")?;
            added.push(Synapse::new(
                SynapseId(last),
                source,
                incoming.pre(),
                weight,
                1,
                false,
            )?);
        }
        for edge in added {
            self.template.complete_mut()?.add_synapse(edge.clone())?;
            self.execution.network_mut().add_synapse(edge)?;
        }
        self.identity_maxima.1 = SynapseId(last);
        self.execution.refresh_edges()?;
        self.reset_state()?;
        Ok(outputs.len())
    }

    // Only the fixed topology is supported. Check the complete suffix of
    // stable IDs, including its order and reciprocal edges, before masking.
    fn short_output_ids(&self) -> TokenResult<Vec<SynapseId>> {
        let network = self.execution.network();
        let outputs: BTreeSet<_> = self.readout_ids.iter().copied().collect();
        let SynapseId(last) = self.identity_maxima.1;
        let start = last
            .checked_sub(outputs.len() as u64)
            .ok_or("missing short feedback")?;
        let mut ids = Vec::with_capacity(outputs.len());
        for (i, &source) in self.readout_ids.iter().enumerate() {
            let id = SynapseId(start + i as u64 + 1);
            let edge = network.synapse(id).ok_or("missing short feedback edge")?;
            if edge.pre() != source
                || !edge.is_enabled()
                || edge.is_plastic()
                || outputs.contains(&edge.post())
                || !network
                    .outgoing_synapses(edge.post())?
                    .any(|s| s.post() == source && s.is_enabled())
            {
                return Err("expected short feedback as last fixed edges".into());
            }
            ids.push(id);
        }
        Ok(ids)
    }

    /// Resting copy with only the appended short feedback muted. Use on
    /// the fixed graph produced by [Self::configure_short_output_feedback].
    pub fn without_short_output_feedback(&self) -> TokenResult<(Self, usize)> {
        let blocked = self.short_output_ids()?;
        let mut copy = self.feedback_copy()?;
        copy.silence_feedback(&blocked)?;
        Ok((copy, blocked.len()))
    }

    /// Build an independent, resting copy of a trained model with only
    /// output-to-nonoutput feedback suppressed. Returns the edge count.
    /// Internal output-to-output connections, edge IDs and scaling survive.
    pub fn without_graph_output_feedback(&self) -> TokenResult<(Self, usize)> {
        let mut copy = self.feedback_copy()?;
        let blocked = copy.block_output_feedback(&self.readout_ids)?;
        Ok((copy, blocked))
    }

    fn feedback_copy(&self) -> TokenResult<Self> {
        let copy = Self::from_checkpoint(&self.training_checkpoint()?)?;
        #[cfg(feature = "cuda")]
        let copy = {
            let mut restored = copy;
            restored.cuda = self.cuda.clone();
            restored.execution = self.attach_backend(restored.execution);
            restored
        };
        Ok(copy)
    }

    fn block_output_feedback(&mut self, ids: &[NeuronId]) -> TokenResult<usize> {
        let outputs: BTreeSet<_> = ids.iter().copied().collect();
        let blocked: Vec<_> = self
            .execution
            .network()
            .synapses()
            .filter(|s| outputs.contains(&s.pre()) && !outputs.contains(&s.post()))
            .map(|s| s.id())
            .collect();
        self.silence_feedback(&blocked)?;
        Ok(blocked.len())
    }

    fn silence_feedback(&mut self, blocked: &[SynapseId]) -> TokenResult<()> {
        // Both the live graph and the optimizer's rebuild template need the
        // mask. A fixed zero magnitude also suppresses trace-modulated signals.
        let zero = Weight::new(0.)?;
        for graph in [self.execution.network_mut(), self.template.complete_mut()?] {
            for &id in blocked {
                let edge = graph
                    .synapse_mut(id)
                    .ok_or("missing output feedback edge")?;
                edge.set_weight(zero)?;
                edge.set_plastic(false);
            }
        }
        self.execution.refresh_edges()?;
        Ok(())
    }
}

fn sign_codes(tokens: usize, width: usize, seed: u64) -> TokenResult<Vec<f32>> {
    if !width.is_multiple_of(2) || width >= tokens {
        return Err("distributed output requires an even width smaller than the vocabulary".into());
    }
    let mut rng = SplitMix64::new(seed);
    let mut used = BTreeSet::new();
    let mut signs = vec![false; width];
    signs[width / 2..].fill(true);
    let scale = 1. / (width as f32).sqrt();
    let mut head = Vec::with_capacity(tokens * width);
    for _ in 0..tokens {
        for i in (1..width).rev() {
            signs.swap(i, (rng.next_u64() % (i + 1) as u64) as usize);
        }
        // On collision advance through the distinct permutations of this
        // balanced row. A full cycle means there are too few possible codes.
        let first = signs.clone();
        while !used.insert(signs.clone()) {
            if let Some(i) = signs.windows(2).rposition(|p| !p[0] && p[1]) {
                let j = signs.iter().rposition(|&s| s).unwrap();
                signs.swap(i, j);
                signs[i + 1..].reverse();
            } else {
                signs.reverse();
            }
            if signs == first {
                return Err("not enough distinct balanced codes for this vocabulary".into());
            }
        }
        head.extend(signs.iter().map(|&s| if s { scale } else { -scale }));
    }
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelSize, SynapticWriteGate};

    const DISTRIBUTED: GraphOutput = GraphOutput::Distributed { width: 6, seed: 53 };

    fn setup() -> TokenResult<(TokenModel, ActivityTrace)> {
        let size = ModelSize {
            neurons: 128,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: 32,
            vocabulary_size: 16,
        };
        let model = TokenModel::from_size_with_seed(size, 13401)?.into_model();
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            threshold: 1e-5,
            release_fraction: 0.5,
            delayed: false,
        };
        Ok((model, rule))
    }

    #[test]
    fn output_codes_are_reproducible_distinct_balanced_and_bounded() -> TokenResult<()> {
        let codes = sign_codes(20, 6, 53)?;
        assert_eq!(codes, sign_codes(20, 6, 53)?);
        assert_ne!(codes, sign_codes(20, 6, 54)?);
        let mut unique = BTreeSet::new();
        for row in codes.chunks_exact(6) {
            assert!(unique.insert(row.iter().map(|&x| x > 0.).collect::<Vec<_>>()));
            assert_eq!(row.iter().filter(|&&x| x > 0.).count(), 3);
            assert!((row.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-6);
        }
        assert!(sign_codes(21, 6, 53).is_err());
        assert!(sign_codes(16, 5, 53).is_err());
        let (mut model, _) = setup()?;
        let initial = model.host_values();
        for output in [
            GraphOutput::Learned { width: 33 },
            GraphOutput::Distributed { width: 4, seed: 1 },
            GraphOutput::Distributed { width: 16, seed: 1 },
        ] {
            assert!(model.configure_graph_output(output, false).is_err());
            assert_eq!(model.host_values(), initial);
            assert!(model.execution.network().synapses().all(|s| s.is_plastic()));
        }
        Ok(())
    }

    #[test]
    fn output_and_learned_controls_share_the_same_graph_and_calibration() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let mut learned = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let old = model.head.clone();
        let cells = model.readout_ids.clone();
        learned.configure_graph_output(GraphOutput::Learned { width: 6 }, true)?;
        model.configure_graph_output(DISTRIBUTED, true)?;
        assert_eq!(model.readout_ids, learned.readout_ids);
        assert_eq!(model.embedding, learned.embedding);
        assert_eq!(model.readout_scale, learned.readout_scale);
        assert_eq!(
            model.execution.edges().amplitudes(),
            learned.execution.edges().amplitudes()
        );
        let gain = (32_f64 / 6.).sqrt() as f32;
        for i in 0..6 {
            assert_eq!(model.readout_ids[i], cells[i * 32 / 6]);
            assert_eq!(learned.head[i], old[i * 32 / 6] * gain);
        }
        let mut stream = model.activity_stream(&[1.; 4], rule)?;
        stream.tick(Some(3))?;
        for _ in 1..4 {
            stream.tick(None)?;
        }
        let step = stream.observe()?;
        for (row, &logit) in sign_codes(16, 6, 53)?.chunks_exact(6).zip(&step.logits) {
            assert_eq!(
                logit,
                row.iter()
                    .zip(&step.features)
                    .map(|(x, y)| x * y)
                    .sum::<f32>()
            );
        }
        Ok(())
    }

    #[test]
    fn fixed_decoder_passes_identical_gradients_but_skips_its_optimizer() -> TokenResult<()> {
        for output in [GraphOutput::Direct, DISTRIBUTED] {
            let (mut model, rule) = setup()?;
            assert_eq!(model.configure_graph_output(output, true)?, 0);
            let mut reference = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
            let sequences = [vec![0, 3, 4, 1, 7], vec![8, 12, 10, 9, 3]];
            let initial =
                model.evaluate_activity_language_observed(rule, &sequences, |_, _, step| {
                    if output == GraphOutput::Direct {
                        assert_eq!(step.logits, step.features);
                    }
                })?;
            let (head, embedding, weights) = (
                model.head.clone(),
                model.embedding.clone(),
                model.execution.edges().amplitudes().to_vec(),
            );
            assert_eq!(
                model.train_activity_language_fixed_output(rule, &sequences)?,
                initial
            );
            assert_eq!(
                reference.train_activity_language(rule, &sequences)?,
                initial
            );
            assert_ne!(model.embedding, embedding);
            assert_ne!(model.execution.edges().amplitudes(), weights);
            assert_ne!(reference.head, head);
            assert_eq!(model.embedding, reference.embedding);
            assert_eq!(
                model.execution.edges().amplitudes(),
                reference.execution.edges().amplitudes()
            );
            assert_eq!(
                model.execution.continuous_params(),
                reference.execution.continuous_params()
            );
            assert_eq!(model.head, head);
            assert!(model.head_bias.iter().all(|&b| b == 0.));
            assert!(
                model.host_optimizer.parameter_updates()[embedding.len()..model.host_parameters()]
                    .iter()
                    .all(|&updates| updates == 0)
            );
            let mut restored = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
            assert_eq!(
                restored.train_activity_language_fixed_output(rule, &sequences)?,
                model.train_activity_language_fixed_output(rule, &sequences)?
            );
            assert_eq!(model.head, head);
            assert_eq!(model.host_values(), restored.host_values());
            assert!(model.configure_graph_output(output, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn ring_layout_blocks_only_crossing_output_edges() -> TokenResult<()> {
        let initial = TokenModel::from_size_with_seed(
            ModelSize {
                neurons: 1000,
                layers: 4,
                degree: 16,
                steps: 4,
                context_length: 23,
                vocabulary_size: 135,
            },
            13501,
        )?
        .into_model()
        .training_checkpoint()?;
        for (layout, crossing, internal) in [
            (GraphOutput::Direct, 1890, 270),
            (
                GraphOutput::Distributed {
                    width: 32,
                    seed: 53,
                },
                512,
                0,
            ),
        ] {
            let mut model = TokenModel::from_checkpoint(&initial)?;
            assert_eq!(model.configure_graph_output(layout, false)?, crossing);
            assert_eq!(model.execution.edges().len(), 16000);
            let outputs = &model.readout_ids;
            let source_edges: Vec<_> = model
                .execution
                .network()
                .synapses()
                .filter(|s| outputs.contains(&s.pre()))
                .collect();
            assert_eq!(source_edges.len(), crossing + internal);
            assert_eq!(
                source_edges.iter().filter(|s| s.is_plastic()).count(),
                internal
            );
        }
        Ok(())
    }

    #[test]
    fn feedback_cut_preserves_internal_edges_and_survives_training_and_restore() -> TokenResult<()>
    {
        let (mut model, rule) = setup()?;
        let mut off = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let before = off.configure_graph_output(GraphOutput::Direct, false)?;
        model.configure_graph_output(GraphOutput::Direct, true)?;
        let sequences = [vec![0, 1, 2, 3, 4, 5]];
        model.train_activity_language_fixed_output(rule, &sequences)?;
        let (mut copy, blocked) = model.without_graph_output_feedback()?;
        assert_eq!(before, blocked);
        assert_eq!(copy.host_values(), model.host_values());
        assert_eq!(copy.readout_scale, model.readout_scale);
        assert_eq!(copy.embedding_scale, model.embedding_scale);
        assert_eq!(
            copy.execution.edges().synapse_ids(),
            model.execution.edges().synapse_ids()
        );
        let outputs = &model.readout_ids;
        let mut masked = Vec::new();
        let mut internal = 0;
        for original in model.execution.network().synapses() {
            let id = original.id();
            let edge = copy.execution.network().synapse(id).unwrap();
            if outputs.contains(&edge.pre()) && !outputs.contains(&edge.post()) {
                assert_eq!(edge.weight().get(), 0.);
                assert!(!edge.is_plastic());
                masked.push(id);
            } else {
                assert_eq!(edge.weight(), original.weight());
                assert_eq!(edge.is_plastic(), original.is_plastic());
                if outputs.contains(&edge.pre()) {
                    internal += 1;
                }
            }
        }
        assert!(internal > 0 && blocked > 0);
        assert_eq!(masked.len(), blocked);
        assert_ne!(
            model.evaluate_activity_language(rule, &sequences)?.loss,
            copy.evaluate_activity_language(rule, &sequences)?.loss
        );
        for candidate in [copy, off] {
            let mut restored = TokenModel::from_checkpoint(&candidate.training_checkpoint()?)?;
            restored.train_activity_language_fixed_output(rule, &sequences)?;
            for &id in &masked {
                let edge = restored.execution.network().synapse(id).unwrap();
                assert!(!edge.is_plastic());
                assert_eq!(edge.weight().get(), 0.);
            }
        }
        Ok(())
    }

    #[test]
    fn short_feedback_reaches_its_source_after_two_ticks() -> TokenResult<()> {
        for output in [GraphOutput::Direct, DISTRIBUTED] {
            let (mut model, rule) = setup()?;
            model.configure_graph_output(output, true)?;
            assert!(model.without_short_output_feedback().is_err());
            let mut off = model.feedback_copy()?;
            let n = model.readout_ids.len();
            for amplitude in [-0.1, f32::NAN, f32::INFINITY, 2.] {
                assert!(model.configure_short_output_feedback(amplitude).is_err());
            }
            assert_eq!(model.configure_short_output_feedback(0.01)?, n);
            assert_eq!(off.configure_short_output_feedback(0.)?, n);
            assert!(model.configure_short_output_feedback(0.01).is_err());
            assert_eq!(
                model.execution.edges().synapse_ids(),
                off.execution.edges().synapse_ids()
            );
            let ids = model.short_output_ids()?;
            let edge = model.execution.network().synapse(ids[0]).unwrap();
            let source = edge.pre();
            let x = model.execution.edges().row_of(source).unwrap();
            let y = model.execution.edges().row_of(edge.post()).unwrap();
            let (a, b) = (&mut model.execution, &mut off.execution);
            for lane in [&mut *a, &mut *b] {
                lane.tick_inference(&[(source, 1.)])?;
            }
            assert_eq!(a.outputs(), b.outputs());
            a.tick_inference(&[])?;
            b.tick_inference(&[])?;
            assert_ne!(a.outputs()[y], b.outputs()[y]);
            assert_eq!(a.outputs()[x], b.outputs()[x]);
            a.tick_inference(&[])?;
            b.tick_inference(&[])?;
            assert_ne!(a.outputs()[x], b.outputs()[x]);
            model.train_activity_language_fixed_output(rule, &[vec![1, 3, 7, 9]])?;
            let (mut muted, blocked) = model.without_short_output_feedback()?;
            assert_eq!(blocked, n);
            assert_eq!(muted.host_values(), model.host_values());
            for original in model.execution.network().synapses() {
                let edge = muted.execution.network().synapse(original.id()).unwrap();
                if ids.contains(&original.id()) {
                    assert_eq!(original.weight().get(), 0.01);
                    assert_eq!(edge.weight().get(), 0.);
                    assert!(!edge.is_plastic());
                } else {
                    assert_eq!(edge.weight(), original.weight());
                }
            }
            assert!(muted.configure_short_output_feedback(0.01).is_err());
        }
        Ok(())
    }

    #[test]
    fn zero_returns_preserve_the_original_fast_update() -> TokenResult<()> {
        for output in [GraphOutput::Direct, DISTRIBUTED] {
            let (mut original, rule) = setup()?;
            original.configure_graph_output(output, true)?;
            let mut off = original.feedback_copy()?;
            off.configure_short_output_feedback(0.)?;
            let sequences = [vec![2, 9, 0, 7, 11, 14]];
            assert_eq!(
                original.train_activity_language_fixed_output(rule, &sequences)?,
                off.train_activity_language_fixed_output(rule, &sequences)?
            );
            assert_eq!(original.host_values(), off.host_values());
            assert_eq!(
                original.execution.continuous_params(),
                off.execution.continuous_params()
            );
            for edge in original.execution.network().synapses() {
                let other = off.execution.network().synapse(edge.id()).unwrap();
                assert_eq!(edge.weight(), other.weight());
            }
        }
        Ok(())
    }

    #[test]
    fn paired_fixed_decoder_preserves_fast_gradients_and_zero_weight_update() -> TokenResult<()> {
        let sequences = [vec![0, 1, 3, 4], vec![0, 2, 3, 5]];
        for output in [GraphOutput::Direct, DISTRIBUTED] {
            let (mut original, rule) = setup()?;
            original.configure_graph_output(output, true)?;
            for weight in [0, 8] {
                let mut fixed = original.feedback_copy()?;
                let mut reference = original.feedback_copy()?;
                let observed = fixed.train_activity_language_paired_fixed_output(
                    rule, &sequences, 3, weight, 0.1,
                )?;
                let expected = if weight == 0 {
                    reference.train_activity_language_fixed_output(rule, &sequences)?
                } else {
                    reference.train_activity_language_paired(rule, &sequences, 3, weight, 0.1)?
                };
                assert_eq!(observed, expected);
                assert_eq!(fixed.head, original.head);
                assert_eq!(fixed.head_bias, original.head_bias);
                assert_eq!(reference.head == original.head, weight == 0);
                assert_ne!(fixed.embedding, original.embedding);
                assert_eq!(fixed.embedding, reference.embedding);
                assert_eq!(
                    fixed.execution.continuous_params(),
                    reference.execution.continuous_params()
                );
                assert_eq!(
                    fixed.execution.edges().amplitudes(),
                    reference.execution.edges().amplitudes()
                );
                assert_eq!(
                    fixed.graph_optimizer.first_moments(),
                    reference.graph_optimizer.first_moments()
                );
                let n = fixed.embedding.len();
                assert_eq!(
                    &fixed.host_optimizer.first_moments()[..n],
                    &reference.host_optimizer.first_moments()[..n]
                );
                assert!(
                    fixed.host_optimizer.parameter_updates()[n..fixed.host_parameters()]
                        .iter()
                        .all(|&count| count == 0)
                );
            }
        }
        Ok(())
    }
}
