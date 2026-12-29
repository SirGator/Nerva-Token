//! Share intrinsic coefficients by dropping their local offsets. Synapses,
//! pulse amplitudes, port assignments and cell state dynamics are unchanged.
use super::*;

/// Which receptor properties use the graph-wide coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedInput {
    Memory,
    Bias,
    Both,
}

impl NeuralTokenModel {
    /// Train all input cells with a shared memory coefficient, bias or both.
    /// Call after initializing offsets and before selecting the optimizer.
    /// Other cells must retain learnable offsets so the base stays fixed.
    pub fn share_input_parameters(&mut self, choice: SharedInput) -> TokenResult<()> {
        if self.inner.inference
            || self.inner.graph_optimizer.steps() != 0
            || self.inner.cell_training.is_some()
        {
            return Err("select input parameters before optimizer history".into());
        }
        let ports = self.input_ids().to_vec();
        self.remove_input_offsets(choice, &ports)
    }

    pub(super) fn remove_input_offsets(
        &mut self,
        choice: SharedInput,
        ids: &[NeuronId],
    ) -> TokenResult<()> {
        let without = |values: &BTreeMap<NeuronId, f32>| -> TokenResult<_> {
            let mut offsets = values.clone();
            for id in ids {
                if offsets.remove(id).is_none() {
                    return Err("requested input offset is missing or repeated".into());
                }
            }
            if offsets.is_empty() && !self.inner.inference {
                return Err("no trainable offset would remain outside the inputs".into());
            }
            Ok(offsets)
        };
        let bias = (choice != SharedInput::Memory)
            .then(|| without(self.execution().continuous_bias_offsets()))
            .transpose()?;
        let memory = (choice != SharedInput::Bias)
            .then(|| without(self.execution().continuous_memory_offsets()))
            .transpose()?;
        if let Some(b) = bias {
            self.inner.execution.set_continuous_bias_offsets(b)?;
        }
        if let Some(m) = memory {
            self.inner.execution.set_continuous_memory_offsets(m)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::rule;
    use super::*;

    fn configured() -> TokenResult<NeuralTokenModel> {
        let (g, mut inputs, outputs) = NeuralTokenModel::seed_graph(32, 6, 8, 91)?;
        inputs.rotate_left(2);
        let mut m = NeuralTokenModel::from_network(g, inputs, outputs, Default::default())?;
        m.initialize_cell_biases(
            m.execution()
                .neuron_ids()
                .iter()
                .map(|&id| (id, 0.02))
                .collect(),
        )?;
        m.set_trainable_cell_memory(|_| 0.8)?;
        Ok(m)
    }

    #[test]
    fn diagnostic_uses_port_order_and_preserves_every_other_offset() -> TokenResult<()> {
        let checkpoint = configured()?.inference_checkpoint()?;
        for ports in [&[][..], &[6], &[1, 2, 1]] {
            assert!(
                NeuralTokenInference::from_checkpoint_probing_inputs(
                    &checkpoint,
                    SharedInput::Both,
                    ports
                )
                .is_err()
            );
        }
        let branch = NeuralTokenInference::from_checkpoint_probing_inputs(
            &checkpoint,
            SharedInput::Both,
            &[1, 4],
        )?;
        let original = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        assert_eq!(branch.execution().edges(), original.execution().edges());
        let target = [original.input_ids()[1], original.input_ids()[4]];
        assert!(!target.contains(&NeuronId(1)));
        for &id in original.execution().neuron_ids() {
            for (changed, unchanged) in [
                (
                    branch.execution().continuous_bias_offsets(),
                    original.execution().continuous_bias_offsets(),
                ),
                (
                    branch.execution().continuous_memory_offsets(),
                    original.execution().continuous_memory_offsets(),
                ),
            ] {
                assert_ne!(unchanged[&id], 0.);
                assert_eq!(
                    changed.get(&id),
                    (!target.contains(&id)).then_some(&unchanged[&id])
                );
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "checkpoint")]
    fn partial_input_or_missing_core_offset_is_not_a_shared_population() -> TokenResult<()> {
        let mut model = configured()?;
        model.share_input_parameters(SharedInput::Both)?;
        let c = model.inference_checkpoint()?;
        let read = |ck: &NeuralTokenCheckpoint| -> TokenResult<_> {
            let mut buf = vec![];
            ck.write(&mut buf)?;
            NeuralTokenCheckpoint::read(buf.as_slice())
        };
        let ok = read(&c)?;
        assert_eq!(ok.0.memory_offsets, c.0.memory_offsets);
        let mut incorrect = c.clone();
        incorrect.0.memory_offsets.insert(model.input_ids()[0], 0.);
        assert!(read(&incorrect).is_err());
        incorrect.0.memory_offsets.remove(&NeuronId(30));
        assert!(read(&incorrect).is_err());
        incorrect.0.memory_offsets.remove(&model.input_ids()[0]);
        assert!(read(&incorrect).is_err());
        Ok(())
    }

    #[test]
    fn unshared_cells_keep_learning_through_checkpoint_roundtrip() -> TokenResult<()> {
        for c in [SharedInput::Memory, SharedInput::Bias, SharedInput::Both] {
            let mut m = configured()?;
            m.share_input_parameters(c)?;
            m.use_cell_adam(Some(1.), Some(1.))?;
            assert!(m.share_input_parameters(SharedInput::Both).is_err());
            let seq = [vec![0, 1, 2, 3], vec![2, 1, 0, 3]];
            m.train_activity_language(rule()?, &seq)?;
            let ck = m.training_checkpoint()?;
            let mut other = NeuralTokenModel::from_checkpoint(&ck)?;
            for v in [&mut m, &mut other] {
                v.train_activity_language(rule()?, &seq)?;
                let b = v.execution().continuous_bias_offsets();
                let a = v.execution().continuous_memory_offsets();
                assert!(b.values().any(|&val| val != 0.02));
                assert!(a.values().any(|&val| val != 0.5));
                for id in v.execution().neuron_ids() {
                    assert_eq!(
                        a.contains_key(id),
                        !v.input_ids().contains(id) || c == SharedInput::Bias
                    );
                    assert_eq!(
                        b.contains_key(id),
                        !v.input_ids().contains(id) || c == SharedInput::Memory
                    );
                }
                assert_eq!(v.cell_optimizer_storage().0, b.len() + a.len());
                let x = v.execution().continuous_params().unwrap();
                assert_eq!((x.bias, x.memory), (0., 0.3));
            }
            assert_eq!(
                m.execution().continuous_memory_offsets(),
                other.execution().continuous_memory_offsets()
            );
            assert_eq!(
                m.execution().continuous_bias_offsets(),
                other.execution().continuous_bias_offsets()
            );
        }
        Ok(())
    }
}
