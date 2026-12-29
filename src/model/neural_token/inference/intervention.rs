//! Counterfactuals on two aligned frozen graphs. No optimizer or transient state crosses over.
use super::*;
use nerva::core::gated::UpdateGate;

/// Fitted values that can be transplanted into an independent inference session.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrozenGroup {
    Weights,
    Biases,
    Memory,
    Gate,
}

impl NeuralTokenInference {
    /// Replace the fitted update gate on a frozen copy. Only a graph already
    /// using this gate is eligible. Nothing is written back to the checkpoint.
    pub fn from_checkpoint_probing_gate(
        checkpoint: &NeuralTokenCheckpoint,
        gate: UpdateGate,
    ) -> TokenResult<Self> {
        let mut branch = Self::from_checkpoint(checkpoint)?;
        if !gate.is_finite()
            || branch
                .execution()
                .continuous_params()
                .and_then(|p| p.gate)
                .is_none()
        {
            return Err("diagnostic requires a fitted gate and finite coefficients".into());
        }
        branch.0.initialize_update_gate(gate)?;
        Ok(branch)
    }

    /// Take fitted parameters from another snapshot on the same fixed graph.
    /// The caller must separately check the external vocabulary and trace rule.
    /// IDs, endpoints and polarities must agree even for a sham intervention.
    pub fn from_checkpoints_restoring(
        base: &NeuralTokenCheckpoint,
        donor: &NeuralTokenCheckpoint,
        groups: &[FrozenGroup],
    ) -> TokenResult<Self> {
        let mut branch = Self::from_checkpoint(base)?;
        let other = Self::from_checkpoint(donor)?;
        branch.check_alignment(&other)?;
        let source = other.execution();
        let lane = &mut branch.0.inner.execution;
        if groups.contains(&FrozenGroup::Weights) {
            for s in source.network().synapses() {
                lane.network_mut()
                    .synapse_mut(s.id())
                    .ok_or("missing contact")?
                    .set_weight(s.weight())?;
            }
            lane.refresh_edges()?;
        }
        if groups.contains(&FrozenGroup::Gate) {
            let mut p = lane
                .continuous_params()
                .ok_or("continuous cells required")?;
            p.gate = source.continuous_params().unwrap().gate;
            lane.set_continuous_params(p)?;
        }
        if groups.contains(&FrozenGroup::Biases) {
            lane.set_continuous_bias_offsets(source.continuous_bias_offsets().clone())?;
        }
        if groups.contains(&FrozenGroup::Memory) {
            lane.set_continuous_memory_offsets(source.continuous_memory_offsets().clone())?;
        }
        lane.reset()?;
        Ok(branch)
    }

    fn check_alignment(&self, other: &Self) -> TokenResult<()> {
        let (a, b) = (self.execution(), other.execution());
        let mut expected = a.continuous_params().ok_or("continuous cells required")?;
        let p = b.continuous_params().ok_or("continuous donor required")?;
        if expected.gate.is_none() || p.gate.is_none() || p.slow.is_some() {
            return Err("restoration requires two one-state gated graphs".into());
        }
        expected.gate = p.gate;
        if p != expected
            || self.input_ids() != other.input_ids()
            || self.output_ids() != other.output_ids()
            || self.temperature() != other.temperature()
            || self.input_amplitude() != other.input_amplitude()
            || self.ticks_per_token() != other.ticks_per_token()
            || a.neuron_ids() != b.neuron_ids()
            || a.network().synapse_count() != b.network().synapse_count()
            || a.edges().synapse_ids() != b.edges().synapse_ids()
            || a.continuous_bias_offsets()
                .keys()
                .ne(b.continuous_bias_offsets().keys())
            || a.continuous_memory_offsets()
                .keys()
                .ne(b.continuous_memory_offsets().keys())
            || a.neuron_ids().iter().any(|&id| {
                a.network().neuron(id).map(|n| n.polarity())
                    != b.network().neuron(id).map(|n| n.polarity())
            })
            || a.network().synapses().any(|s| {
                b.network().synapse(s.id()).is_none_or(|t| {
                    (s.pre(), s.post(), s.is_enabled(), s.delay_us())
                        != (t.pre(), t.post(), t.is_enabled(), t.delay_us())
                })
            })
        {
            return Err("incompatible frozen graphs".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::neural_token::tests::rule;

    fn model(seed: u64) -> TokenResult<NeuralTokenModel> {
        let mut m = NeuralTokenModel::from_size(
            64,
            8,
            8,
            NeuralTokenConfig {
                seed,
                ..Default::default()
            },
        )?;
        m.initialize_update_gate(UpdateGate {
            recurrent: -4.,
            input: 8.,
            bias: -0.5,
        })?;
        m.enable_trainable_cell_biases()?;
        m.set_trainable_cell_memory(|_| 0.3)?;
        Ok(m)
    }

    fn replay(mut m: NeuralTokenInference) -> TokenResult<Vec<Vec<f32>>> {
        let mut session = m.session(rule()?)?;
        [1, 3, 4, 0, 6, 2]
            .into_iter()
            .map(|t| Ok(session.push_token(t)?.logits))
            .collect()
    }

    #[test]
    fn probe_ticks_are_transient_and_preserve_the_stream_clock() -> TokenResult<()> {
        let cp = model(8023)?.inference_checkpoint()?;
        let mut a = NeuralTokenInference::from_checkpoint(&cp)?;
        let receptor = a.input_ids()[0];
        let id = a.execution().neuron_ids()[18];
        let old_read = a.execution().synaptic_trace_read();
        let mut stream = a.tick_stream(rule()?)?;
        stream.tick(Some(3))?;
        let point = stream.point()?;
        stream.tick(None)?;
        let baseline = stream.execution().outputs().to_vec();
        stream.restore_point(&point)?;
        stream.tick_with_probe(&[(id, 0.)])?;
        assert_eq!(stream.ticks(), 2);
        assert_eq!(stream.execution().outputs(), baseline);
        stream.restore_point(&point)?;
        for bad in [
            vec![(receptor, 1.)],
            vec![(id, f32::NAN)],
            vec![(id, 1.), (id, 1.)],
            vec![(NeuronId(u64::MAX), 0.)],
        ] {
            assert!(stream.tick_with_probe(&bad).is_err());
            assert_eq!(stream.ticks(), 1);
        }
        stream.tick_with_probe(&[(id, 2.)])?;
        assert_ne!(stream.execution().outputs(), baseline);
        stream.restore_point(&point)?;
        stream.tick_with_probe(&[])?;
        assert_eq!(stream.execution().outputs(), baseline);
        stream.set_synaptic_trace_read(!old_read);
        assert_eq!(stream.execution().synaptic_trace_read(), !old_read);
        drop(stream);
        assert_eq!(a.execution().synaptic_trace_read(), old_read);
        Ok(())
    }

    #[test]
    fn restoration_is_reciprocal_and_leaves_both_sources_intact() -> TokenResult<()> {
        use FrozenGroup::*;
        let mut m = model(8023)?;
        let a = m.inference_checkpoint()?;
        m.train_activity_language(rule()?, &[vec![1, 2, 3, 4], vec![7, 2, 6, 4]])?;
        let b = m.inference_checkpoint()?;
        let read = |s| replay(NeuralTokenInference::from_checkpoint(s)?);
        let (before, after) = (read(&a)?, read(&b)?);
        assert_ne!(before, after);
        let all = [Weights, Gate, Memory, Biases];
        for (src, dst, first, last) in [(&a, &b, &before, &after), (&b, &a, &after, &before)] {
            let copy =
                |g: &[FrozenGroup]| NeuralTokenInference::from_checkpoints_restoring(src, dst, g);
            assert_eq!(replay(copy(&[])?)?, *first);
            assert_eq!(replay(copy(&all)?)?, *last);
            let bias = copy(&[Biases])?;
            let old = copy(&[])?;
            let target = copy(&all)?;
            assert_eq!(
                bias.execution().continuous_bias_offsets(),
                target.execution().continuous_bias_offsets()
            );
            assert_eq!(
                bias.execution().continuous_memory_offsets(),
                old.execution().continuous_memory_offsets()
            );
            assert_eq!(
                bias.execution().edges().amplitudes(),
                old.execution().edges().amplitudes()
            );
        }
        let other = model(8024)?.inference_checkpoint()?;
        assert!(NeuralTokenInference::from_checkpoints_restoring(&a, &other, &all).is_err());
        let mut gate = NeuralTokenInference::from_checkpoint(&b)?
            .execution()
            .continuous_params()
            .unwrap()
            .gate
            .unwrap();
        assert_eq!(
            replay(NeuralTokenInference::from_checkpoint_probing_gate(
                &b, gate
            )?)?,
            after
        );
        gate.bias = f32::NAN;
        assert!(NeuralTokenInference::from_checkpoint_probing_gate(&b, gate).is_err());
        assert_eq!(before, read(&a)?);
        assert_eq!(after, read(&b)?);
        Ok(())
    }
}
