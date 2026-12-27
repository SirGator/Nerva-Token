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

    /// Build an independent, resting copy of a trained model with only
    /// output-to-nonoutput feedback suppressed. Returns the edge count.
    /// Internal output-to-output connections, edge IDs and scaling survive.
    pub fn without_graph_output_feedback(&self) -> TokenResult<(Self, usize)> {
        let mut copy = Self::from_checkpoint(&self.training_checkpoint()?)?;
        #[cfg(feature = "cuda")]
        {
            copy.cuda = self.cuda.clone();
            copy.execution = self.attach_backend(copy.execution);
        }
        let blocked = copy.block_output_feedback(&self.readout_ids)?;
        Ok((copy, blocked))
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
        // Both the live graph and the optimizer's rebuild template need the
        // mask. A fixed zero magnitude also suppresses trace-modulated signals.
        let zero = Weight::new(0.)?;
        for graph in [self.execution.network_mut(), &mut self.template] {
            for &id in &blocked {
                let edge = graph
                    .synapse_mut(id)
                    .ok_or("missing output feedback edge")?;
                edge.set_weight(zero)?;
                edge.set_plastic(false);
            }
        }
        self.execution.refresh_edges()?;
        Ok(blocked.len())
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
}
