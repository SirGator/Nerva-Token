use super::*;

/// Neurons that share one trainable offset on the continuous slow retention.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct SlowRetentionGroup {
    pub neurons: Vec<NeuronId>,
    pub offset: f32,
}

impl SlowRetentionGroup {
    /// Assigns neurons to groups cyclically in the supplied order.
    pub fn interleaved(neurons: &[NeuronId], offsets: &[f32]) -> TokenResult<Vec<Self>> {
        if offsets.is_empty() || offsets.len() > neurons.len() {
            return Err("interleaved groups require between one and the number of neurons".into());
        }
        let mut groups: Vec<_> = offsets.iter().map(|&offset| Self {
            neurons: Vec::new(),
            offset,
        }).collect();
        for (row, &id) in neurons.iter().enumerate() {
            groups[row % offsets.len()].neurons.push(id);
        }
        Ok(groups)
    }
}

impl TokenModel {
    /// Installs disjoint groups before training. Neurons outside the groups
    /// retain the fixed shared retention while the grouped offsets are trained.
    pub fn use_slow_retention_groups(&mut self, groups: Vec<SlowRetentionGroup>) -> TokenResult<()> {
        if self.inference {
            return Err("slow retention groups require training mode".into());
        }
        install(&mut self.execution, &groups)?;
        self.slow_retention_groups = groups;
        Ok(())
    }

    pub fn slow_retention_groups(&self) -> &[SlowRetentionGroup] {
        &self.slow_retention_groups
    }
}

pub(super) fn install(
    execution: &mut IterativeExecution,
    groups: &[SlowRetentionGroup],
) -> TokenResult<()> {
    let mut offsets = BTreeMap::new();
    for group in groups {
        if group.neurons.is_empty() {
            return Err("a slow retention group requires at least one neuron".into());
        }
        for &id in &group.neurons {
            if offsets.insert(id, group.offset).is_some() {
                return Err("a neuron can belong to only one slow retention group".into());
            }
        }
    }
    if !offsets.is_empty() || !execution.continuous_slow_retention_offsets().is_empty() {
        execution.set_continuous_slow_retention_offsets(offsets)?;
    }
    Ok(())
}

pub(super) fn step(
    groups: &mut [SlowRetentionGroup],
    execution: &mut IterativeExecution,
    gradients: &[f32],
    rate: f32,
    clip: f32,
) -> TokenResult<()> {
    if groups.is_empty() || gradients.is_empty() {
        return Ok(());
    }
    let edges = execution.edges();
    if gradients.len() != edges.rows() || gradients.iter().any(|gradient| !gradient.is_finite()) {
        return Err("invalid slow retention gradients".into());
    }
    let shared = execution.continuous_params()
        .and_then(|params| params.slow)
        .ok_or("slow retention groups require a slow state")?
        .retention;
    for group in groups.iter_mut() {
        let mut gradient = 0.0_f64;
        for &id in &group.neurons {
            let row = edges.row_of(id).ok_or("slow retention group neuron is missing")?;
            gradient += f64::from(gradients[row]);
        }
        let gradient = gradient.clamp(-f64::from(clip), f64::from(clip)) as f32;
        group.offset = (group.offset - rate * gradient).clamp(-shared, 1.0 - shared);
    }
    install(execution, groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::core::continuous::SlowState;

    fn grouped_model(vocab_size: usize) -> TokenResult<TokenModel> {
        let mut model = TokenModel::new(vocab_size, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams {
            slow: Some(SlowState { retention: 0.6, input_gain: 0.3, coupling: 0.4 }),
            ..ContinuousParams::default()
        })?;
        let ids = model.readout_ids();
        model.use_slow_retention_groups(vec![
            SlowRetentionGroup { neurons: ids[..2].to_vec(), offset: 0.18 },
            SlowRetentionGroup { neurons: ids[2..4].to_vec(), offset: -0.15 },
        ])?;
        Ok(model)
    }

    #[test]
    fn grouped_retention_learns_and_replays_with_temporally_shared_gradients() -> TokenResult<()> {
        let mut full = grouped_model(6)?;
        let initial = full.slow_retention_groups().to_vec();
        let mut invalid = initial.clone();
        let duplicate = invalid[0].neurons[0];
        invalid[1].neurons.push(duplicate);
        assert!(full.use_slow_retention_groups(invalid).is_err());
        assert_eq!(full.slow_retention_groups(), initial);
        let mut invalid = initial.clone();
        invalid[0].offset = 0.6;
        assert!(full.use_slow_retention_groups(invalid).is_err());
        assert_eq!(full.slow_retention_groups(), initial);

        let checkpoint = full.training_checkpoint()?;
        let mut replay = TokenModel::from_checkpoint(&checkpoint)?;
        let batch = [vec![1, 2, 4], vec![3, 5], vec![2, 3, 4, 5, 1, 0]];
        for _ in 0..2 {
            assert_eq!(
                full.train_batch_through_sequence(&batch, None, None)?,
                replay.train_batch_checkpointed(&batch, NonZeroUsize::new(2).unwrap(), None, None)?,
            );
            assert_eq!(full.slow_retention_groups(), replay.slow_retention_groups());
            assert_eq!(full.execution().continuous_slow_retention_offsets(), replay.execution().continuous_slow_retention_offsets());
            assert_eq!(full.forward(2)?, replay.forward(2)?);
        }
        let params = full.execution().continuous_params().unwrap();
        assert_eq!(params.slow.unwrap().retention, 0.6);
        for (group, before) in full.slow_retention_groups().iter().zip(&initial) {
            assert_ne!(group.offset, before.offset);
            for id in &group.neurons {
                assert_eq!(full.execution().continuous_slow_retention_offsets()[id], group.offset);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn grouped_retention_replay_updates_match_cpu_and_cuda() -> TokenResult<()> {
        let mut cpu = grouped_model(6)?;
        let mut cuda = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
        cuda.use_cuda(0)?;
        let batch = [vec![1, 2, 4], vec![3, 5, 1, 0, 4]];
        let segment = NonZeroUsize::new(2).unwrap();
        let expected = cpu.train_batch_checkpointed(&batch, segment, None, None)?;
        let observed = cuda.train_batch_checkpointed(&batch, segment, None, None)?;
        assert_eq!(expected.tokens, observed.tokens);
        assert!((expected.loss - observed.loss).abs() < 2e-5);
        for (reference, device) in cpu.slow_retention_groups().iter().zip(cuda.slow_retention_groups()) {
            assert_eq!(reference.neurons, device.neurons);
            assert!((reference.offset - device.offset).abs() < 2e-6);
        }
        Ok(())
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn grouped_retention_round_trips_with_subword_training_and_inference_archives() -> TokenResult<()> {
        use crate::{Tokenizer, export_model, load_exported_model, load_training_file, save_training_file};

        let tokenizer = Tokenizer::train_bpe("abcdef", &["abcdef", "abcdef"], 2)?;
        let mut model = grouped_model(tokenizer.vocab_size())?;
        let sequence = tokenizer.encode("abcdefabcdef")?;
        model.train_batch_through_sequence(std::slice::from_ref(&sequence), None, None)?;
        let training_path = std::env::temp_dir().join(format!("nerva-retentions-train-{}.nt", std::process::id()));
        save_training_file(&model, &tokenizer, &training_path)?;
        let restored = load_training_file(&training_path);
        std::fs::remove_file(training_path)?;
        let (mut restored, restored_tokenizer) = restored?;
        assert_eq!(restored_tokenizer, tokenizer);
        assert_eq!(restored.slow_retention_groups(), model.slow_retention_groups());
        assert_eq!(
            model.train_batch_through_sequence(std::slice::from_ref(&sequence), None, None)?,
            restored.train_batch_through_sequence(std::slice::from_ref(&sequence), None, None)?,
        );
        assert_eq!(restored.slow_retention_groups(), model.slow_retention_groups());

        let model_path = std::env::temp_dir().join(format!("nerva-retentions-inference-{}.nt", std::process::id()));
        export_model(&model, &tokenizer, &model_path)?;
        let inference = load_exported_model(&model_path);
        std::fs::remove_file(model_path)?;
        let (mut inference, _) = inference?;
        let retained = inference.slow_retention_groups().to_vec();
        assert_eq!(retained, model.slow_retention_groups());
        assert!(inference.use_slow_retention_groups(Vec::new()).is_err());
        assert_eq!(model.evaluate(&sequence)?, inference.evaluate(&sequence)?);
        assert_eq!(inference.slow_retention_groups(), retained);
        Ok(())
    }
}
