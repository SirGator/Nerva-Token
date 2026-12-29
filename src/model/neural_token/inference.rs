//! Frozen direct models with live recurrent and short-term synaptic dynamics.
use super::*;

/// A direct model with only inference operations. The long-term graph,
/// local cell coefficients and port identities are fixed; sessions may
/// still update all transient state. No training schedule is exposed.
pub struct NeuralTokenInference(NeuralTokenModel);

impl NeuralTokenModel {
    /// Export the graph and its current long-term parameters at a sequence
    /// boundary. No optimizer moments, phase progress or token history.
    pub fn inference_checkpoint(&self) -> TokenResult<NeuralTokenCheckpoint> {
        Ok(NeuralTokenCheckpoint(self.inner.snapshot(false)?))
    }
}

impl NeuralTokenInference {
    /// Start a new independent sequence from a training or inference archive.
    pub fn from_checkpoint(checkpoint: &NeuralTokenCheckpoint) -> TokenResult<Self> {
        let mut inner = TokenModel::restore_snapshot(&checkpoint.0, None, true)?;
        inner.enter_inference();
        inner.phase = None;
        inner.cell_training = None;
        inner.graph_optimizer = optimizer(inner.config.backbone_learning_rate)?;
        Ok(Self(NeuralTokenModel { inner }))
    }

    /// Reconstruct a fresh diagnostic session with selected synapses
    /// disabled by stable ID. Neither the checkpoint nor the training graph
    /// is changed. All intrinsic cell parameters and contact weights are
    /// those of the checkpoint. An unknown ID invalidates the intervention.
    pub fn from_checkpoint_blocking(
        checkpoint: &NeuralTokenCheckpoint,
        blocked: &[SynapseId],
    ) -> TokenResult<Self> {
        let mut frozen = Self::from_checkpoint(checkpoint)?;
        if !blocked.is_empty() {
            let execution = &mut frozen.0.inner.execution;
            let graph = execution.network_mut();
            for &id in blocked {
                graph
                    .synapse_mut(id)
                    .ok_or("unknown synapse for diagnostic block")?
                    .set_enabled(false);
            }
            execution.refresh_edges()?;
            execution.reset()?;
        }
        Ok(frozen)
    }

    /// Remove fitted local offsets only at selected input ports on a new
    /// frozen branch. This does not affect output ports for the same tokens.
    pub fn from_checkpoint_probing_inputs(
        checkpoint: &NeuralTokenCheckpoint,
        choice: SharedInput,
        ports: &[usize],
    ) -> TokenResult<Self> {
        if ports.is_empty() {
            return Err("expected at least one receptor".into());
        }
        let mut branch = Self::from_checkpoint(checkpoint)?;
        let ids = ports
            .iter()
            .map(|&i| {
                branch
                    .input_ids()
                    .get(i)
                    .copied()
                    .ok_or("unknown input port")
            })
            .collect::<Result<Vec<_>, _>>()?;
        branch.0.remove_input_offsets(choice, &ids)?;
        Ok(branch)
    }

    /// Branch from a graph with a slow state and vary only the three shared
    /// slow coefficients for diagnosis. The source checkpoint and ordinary
    /// inference sessions retain their fitted parameters. No new state may
    /// be introduced into a one-state model by this intervention.
    pub fn from_checkpoint_probing_slow(
        checkpoint: &NeuralTokenCheckpoint,
        slow: nerva::core::continuous::SlowState,
    ) -> TokenResult<Self> {
        let mut branch = Self::from_checkpoint(checkpoint)?;
        if branch
            .execution()
            .continuous_params()
            .and_then(|p| p.slow)
            .is_none()
        {
            return Err("diagnostic requires a fitted slow state".into());
        }
        branch.0.initialize_slow_state(slow)?;
        Ok(branch)
    }

    /// The immutable graph view also exposes current transient activity.
    pub fn execution(&self) -> &IterativeExecution {
        self.0.execution()
    }

    pub fn input_ids(&self) -> &[NeuronId] {
        self.0.input_ids()
    }

    pub fn output_ids(&self) -> &[NeuronId] {
        self.0.output_ids()
    }

    pub fn ticks_per_token(&self) -> u32 {
        self.0.ticks_per_token()
    }

    /// Drive applied to the assigned receptor during a token event.
    pub fn input_amplitude(&self) -> f32 {
        self.0.input_amplitude()
    }

    pub fn temperature(&self) -> f32 {
        self.0.temperature()
    }

    /// Clear both short-term stores between independent prompts.
    /// Keep a single session for all tokens of one conversation.
    pub fn reset_sequence(&mut self) -> TokenResult<()> {
        self.0.reset_state()?;
        self.0.clear_synaptic_trace();
        Ok(())
    }

    pub fn session(&mut self, rule: ActivityTrace) -> TokenResult<NeuralTokenSession<'_>> {
        self.0.session(rule)
    }

    /// CPU diagnostics at the resolution of an individual neural transition.
    /// Keep this stream across the sequence. A normal direct token consists
    /// of `ticks_per_token()` successive calls to `tick(Some(token))`.
    /// Observing between ticks does not advance the local write clock.
    pub fn tick_stream(&mut self, rule: ActivityTrace) -> TokenResult<EventStream<'_>> {
        self.0.activity_stream(&[1.], rule)
    }

    /// Start a new independent device stream at rest. The frozen host graph
    /// and its activity remain unchanged. Keep this stream across tokens.
    #[cfg(feature = "cuda")]
    pub fn cuda_session<'a>(
        &'a self,
        device: &'a CudaCompute,
        rule: ActivityTrace,
    ) -> TokenResult<NeuralTokenSession<'a>> {
        self.0.cuda_session(device, rule)
    }

    /// Differentiate the final target loss from rest on a CPU Fast trajectory.
    /// The equally long contrast is only a direction for the derivative.
    /// No contrast token or target is presented as an input to the graph.
    /// All parameters stay frozen and the last input leaves its transient
    /// state on the host. This offline diagnostic records the trajectory.
    /// Normal inference stores no such tape.
    ///
    /// Holds release and routing decisions fixed on the executed branch.
    /// A finite substitution can cross a branch boundary or change later
    /// currents nonlinearly, so compare against actual paired runs.
    pub fn final_sensitivities(
        &mut self,
        rule: ActivityTrace,
        inputs: &[usize],
        target: usize,
        contrast: &[usize],
    ) -> TokenResult<(SequenceReport, Vec<NeuralTokenSensitivity>)> {
        self.0
            .inner
            .direct_sensitivities(rule, inputs, target, contrast)
    }

    /// Score independently reset prompts using the ordinary model stream.
    /// The last prompt leaves its transient state on the host.
    pub fn evaluate_activity_language_observed(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        observe: impl FnMut(usize, usize, &TokenStep),
    ) -> TokenResult<SequenceReport> {
        self.0
            .evaluate_activity_language_observed(rule, sequences, observe)
    }

    /// Score variable-length prompts on independent CUDA states. Does not
    /// alter this frozen graph or its ongoing host activity.
    #[cfg(feature = "cuda")]
    pub fn evaluate_activity_language_cuda_observed(
        &self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        max_batch: usize,
        observe: impl FnMut(usize, usize, &TokenStep),
    ) -> TokenResult<SequenceReport> {
        self.0
            .evaluate_activity_language_cuda_observed(device, rule, sequences, max_batch, observe)
    }

    #[cfg(feature = "cuda")]
    pub fn use_cuda(&mut self, ordinal: usize) -> TokenResult<()> {
        self.0.use_cuda(ordinal)
    }

    #[cfg(feature = "cuda")]
    pub fn use_cpu(&mut self) {
        self.0.use_cpu()
    }
}

impl NeuralTokenSession<'_> {
    /// Draw from the current direct output and feed the result into the same
    /// running graph. Temperature 1 with top_p 1 uses the native distribution.
    /// Randomness belongs to the caller. No history buffer or token rules.
    pub fn sample_next(
        &mut self,
        temperature: f32,
        top_p: f32,
        rng: &mut SplitMix64,
    ) -> TokenResult<usize> {
        let options = crate::SamplingOptions {
            temperature,
            top_p,
            ..Default::default()
        };
        let token = options.draw_from_logits(&self.observe()?.logits, &[], rng)?;
        self.advance_token(token)?;
        Ok(token)
    }
}

#[cfg(feature = "checkpoint")]
impl NeuralTokenCheckpoint {
    const VOCAB_MAGIC: [u8; 8] = *b"NVTWORD1";

    fn validate_vocabulary(&self, tokens: &[String]) -> TokenResult<()> {
        if tokens.len() != self.0.vocab_size
            || tokens.iter().any(String::is_empty)
            || tokens.iter().collect::<BTreeSet<_>>().len() != tokens.len()
        {
            return Err("expected one unique nonempty symbol per direct port".into());
        }
        Ok(())
    }

    /// Store ordered token names without specifying a segmentation algorithm.
    /// Character/BPE archives use `write_with_tokenizer` instead.
    pub fn write_with_vocabulary(
        &self,
        tokens: &[String],
        writer: impl std::io::Write,
    ) -> TokenResult<()> {
        self.validate_vocabulary(tokens)?;
        self.write_payload(
            writer,
            Self::VOCAB_MAGIC,
            (&self.0, &self.0.bias_offsets, tokens),
        )
    }

    pub fn read_with_vocabulary(reader: impl std::io::Read) -> TokenResult<(Self, Vec<String>)> {
        let ((c, biases, tokens), memory, cells): ((_, _, Vec<String>), _, _) =
            Self::read_payload(reader, Self::VOCAB_MAGIC)?;
        let checkpoint = Self::with_offsets(c, biases, memory, cells)?;
        checkpoint.validate_vocabulary(&tokens)?;
        Ok((checkpoint, tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::rule;
    use super::*;

    #[test]
    fn slow_intervention_preserves_the_archive_and_requires_two_states() -> TokenResult<()> {
        use nerva::core::continuous::SlowState;
        let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        let initial = SlowState {
            retention: 0.95,
            input_gain: 0.1,
            coupling: -0.8,
        };
        let probe = NeuralTokenInference::from_checkpoint_probing_slow;
        assert!(probe(&model.inference_checkpoint()?, initial).is_err());
        model.initialize_slow_state(initial)?;
        model.train_activity_language(rule()?, &[vec![1, 2, 3, 4], vec![7, 2, 6, 4]])?;
        let archive = model.inference_checkpoint()?;
        let fitted = model.execution().continuous_params().unwrap();
        let slow = fitted.slow.unwrap();
        for bad in [
            SlowState {
                input_gain: f32::NAN,
                ..slow
            },
            SlowState {
                retention: 1.01,
                ..slow
            },
            SlowState {
                coupling: f32::INFINITY,
                ..slow
            },
        ] {
            assert!(probe(&archive, bad).is_err());
        }
        let mut baseline = probe(&archive, slow)?;
        let alternate = SlowState {
            retention: 0.0,
            ..slow
        };
        let mut changed = probe(&archive, alternate)?;
        let mut restored = NeuralTokenInference::from_checkpoint(&archive)?;
        assert_eq!(restored.execution().continuous_params(), Some(fitted));
        assert_eq!(
            changed.execution().continuous_params().unwrap().slow,
            Some(alternate)
        );
        assert_eq!(restored.input_ids(), changed.input_ids());
        assert_eq!(restored.output_ids(), changed.output_ids());
        let mut a = baseline.session(rule()?)?;
        let mut b = restored.session(rule()?)?;
        let mut c = changed.session(rule()?)?;
        let mut difference = false;
        for token in [1, 2, 3, 4, 0, 6, 7] {
            let actual = a.push_token(token)?.logits;
            assert_eq!(b.push_token(token)?.logits, actual);
            difference |= c.push_token(token)?.logits != actual;
        }
        assert!(difference);
        Ok(())
    }

    #[test]
    fn diagnostic_block_only_affects_the_new_branch() -> TokenResult<()> {
        let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        model.enable_trainable_cell_biases()?;
        model.set_trainable_cell_memory(|id| if id.get() % 2 == 0 { 0.6 } else { 0.3 })?;
        model.train_activity_language(rule()?, &[vec![1, 2, 3, 4], vec![7, 2, 6, 4]])?;
        let checkpoint = model.inference_checkpoint()?;
        let mut original = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        let ids = original
            .execution()
            .network()
            .synapses()
            .filter(|s| original.output_ids().contains(&s.post()))
            .map(|s| s.id())
            .collect::<Vec<_>>();
        assert!(!ids.is_empty());
        let mut blocked = NeuralTokenInference::from_checkpoint_blocking(&checkpoint, &ids)?;
        assert!(
            NeuralTokenInference::from_checkpoint_blocking(
                &checkpoint,
                &[ids[0], SynapseId(u64::MAX)]
            )
            .is_err()
        );
        let mut copy = NeuralTokenInference::from_checkpoint_blocking(&checkpoint, &[])?;
        assert_eq!(blocked.input_ids(), original.input_ids());
        assert_eq!(blocked.output_ids(), original.output_ids());
        assert_eq!(
            blocked.execution().continuous_bias_offsets(),
            original.execution().continuous_bias_offsets()
        );
        assert_eq!(
            blocked.execution().continuous_memory_offsets(),
            original.execution().continuous_memory_offsets()
        );
        for id in ids {
            let edge = |g: &NeuralTokenInference| {
                let s = g.execution().network().synapse(id).unwrap();
                (s.weight(), s.is_enabled())
            };
            assert_eq!(edge(&copy), edge(&original));
            assert_eq!(edge(&blocked), (edge(&original).0, false));
        }
        let mut a = original.session(rule()?)?;
        let mut b = copy.session(rule()?)?;
        let mut c = blocked.session(rule()?)?;
        let mut changed = false;
        for token in [1, 2, 3, 4, 7, 6] {
            let observed = a.push_token(token)?.logits;
            assert_eq!(observed, b.push_token(token)?.logits);
            changed |= observed != c.push_token(token)?.logits;
        }
        assert!(changed);
        Ok(())
    }

    #[test]
    fn observing_every_tick_reproduces_whole_tokens_and_live_traces() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        let checkpoint = model.inference_checkpoint()?;
        let mut a = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        let mut b = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        let period = a.ticks_per_token();
        {
            let mut session = a.session(rule()?)?;
            let mut stream = b.tick_stream(rule()?)?;
            for _ in 0..2 {
                session.reset_sequence()?;
                stream.reset_sequence()?;
                for token in [3, 1, 4, 0, 3, 2, 6, 7] {
                    session.advance_token(token)?;
                    let expected = session.observe()?;
                    for _ in 0..period {
                        stream.tick(Some(token))?;
                        let now = stream.observe()?;
                        assert_eq!(stream.observe()?, now);
                    }
                    assert_eq!(session.ticks(), stream.ticks());
                    assert_eq!(stream.observe()?, expected);
                }
            }
        }
        assert_eq!(a.execution().outputs(), b.execution().outputs());
        let traces = a.execution().synaptic_trace();
        assert!(traces.iter().any(|&x| x != 0.));
        assert_eq!(traces, b.execution().synaptic_trace());
        Ok(())
    }

    #[test]
    fn frozen_forward_matches_training_and_feedback_replays_exactly() -> TokenResult<()> {
        let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        model.enable_trainable_cell_biases()?;
        model.set_trainable_cell_memory(|id| 0.45 + (id.get() % 3) as f32 * 0.2)?;
        model.train_activity_language(rule()?, &[vec![0, 4, 1, 3, 5]])?;
        let trained = model.training_checkpoint()?;
        let export = model.inference_checkpoint()?;
        assert!(!trained.0.graph.first_moments.is_empty());
        assert!(export.0.graph.first_moments.is_empty());
        assert!(export.0.graph.second_moments.is_empty());
        assert!(export.0.graph.parameter_updates.is_empty());
        assert!(NeuralTokenModel::from_checkpoint(&export).is_err());
        let mut locked = NeuralTokenInference::from_checkpoint(&export)?;
        let mut control = NeuralTokenInference::from_checkpoint(&trained)?;
        assert_eq!(locked.input_ids(), model.input_ids());
        assert_eq!(locked.output_ids(), model.output_ids());
        let initial = locked.execution().edges().amplitudes().to_vec();
        let mut rng = SplitMix64::new(14566);
        let mut other = rng.clone();
        let mut session = locked.session(rule()?)?;
        let mut replay = control.session(rule()?)?;
        let mut live = NeuralTokenModel::from_checkpoint(&trained)?;
        let mut baseline = live.session(rule()?)?;
        for token in [1, 0, 4] {
            let actual = session.push_token(token)?.logits;
            assert_eq!(actual, replay.push_token(token)?.logits);
            assert_eq!(actual, baseline.push_token(token)?.logits);
        }
        let first = session.observe()?.logits;
        assert!(session.sample_next(0., 1., &mut rng).is_err());
        assert_eq!(rng, other);
        assert_eq!(session.ticks(), 12);
        for _ in 0..16 {
            let expected = crate::SamplingOptions::default().draw_from_logits(
                &replay.observe()?.logits,
                &[],
                &mut other,
            )?;
            assert_eq!(session.sample_next(1., 1., &mut rng)?, expected);
            assert_eq!(
                session.observe()?.logits,
                replay.push_token(expected)?.logits
            );
        }
        assert_eq!(session.ticks(), 76);
        drop(session);
        assert_eq!(locked.execution().edges().amplitudes(), initial);
        locked.reset_sequence()?;
        let mut reset = locked.session(rule()?)?;
        for token in [1, 0, 4] {
            reset.push_token(token)?;
        }
        assert_eq!(reset.observe()?.logits, first);
        Ok(())
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn word_archive_preserves_symbol_order_and_rejects_malformed_tables() -> TokenResult<()> {
        let mut model = NeuralTokenModel::from_size(64, 4, 4, NeuralTokenConfig::default())?;
        let words = ["<s>", "Wort", "Äpfel", "</s>"].map(String::from);
        for local in [false, true] {
            if local {
                model.set_trainable_cell_memory(|_| 0.8)?;
            }
            let export = model.inference_checkpoint()?;
            let mut raw = vec![];
            assert!(export.write_with_vocabulary(&words[..2], &mut raw).is_err());
            for bad in ["", "Wort"] {
                let mut invalid = words.clone();
                invalid[0] = bad.into();
                assert!(export.write_with_vocabulary(&invalid, &mut raw).is_err());
            }
            assert!(raw.is_empty());
            export.write_with_vocabulary(&words, &mut raw)?;
            assert!(NeuralTokenCheckpoint::read_with_tokenizer(&raw[..]).is_err());
            let (copy, names) = NeuralTokenCheckpoint::read_with_vocabulary(&raw[..])?;
            assert_eq!(words.as_slice(), names);
            let restored = NeuralTokenInference::from_checkpoint(&copy)?;
            assert_eq!(restored.output_ids(), model.output_ids());
            raw.push(0);
            assert!(NeuralTokenCheckpoint::read_with_vocabulary(&raw[..]).is_err());
        }
        Ok(())
    }
}
