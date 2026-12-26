//! Next-token supervision through the native readout and Fast trajectory.
use super::*;

impl TokenModel {
    /// Train the native softmax head, embeddings, plastic graph weights and
    /// shared cell parameters together. Each sequence starts from rest and
    /// contributes a loss for every adjacent token pair.
    ///
    /// Uses the four-tick activity training path. Its hard release decisions
    /// are held fixed in the backward pass, as in [Self::train_activity_batch].
    /// The loss is the mean before this update, in nats per target.
    pub fn train_activity_language(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.validate_language_sequences(sequences)?;
        self.validate_activity_training(rule)?;

        let rows = self.execution.edges().rows();
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters(), rows);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        for tokens in sequences {
            let input = &tokens[..tokens.len() - 1];
            let tape = FastTape::record(self, rule, input)?;
            let readout = self.sequence_parts().0;
            let mut seeds = Vec::with_capacity(input.len());
            for (index, &target) in tokens[1..].iter().enumerate() {
                let outputs = &tape.outputs[(index + 1) * K];
                let step = readout.project(outputs, K as u32, 0)?;
                let features =
                    readout.accumulate_head(&mut batch, &mut report, &step, target, K, rows);
                let raw = readout.gather_readout(std::iter::once(outputs.as_slice()));
                let gradient = readout.backward_readout_rows(&raw, features)?;
                seeds.push(readout.output_seed(&gradient, rows).rows);
            }
            tape.backward(self, rule, input, &seeds, &mut batch);
        }
        if !report.loss.is_finite()
            || !batch.graph.is_finite()
            || !batch.host.is_finite()
            || !batch.memory.is_finite()
            || !batch.bias.is_finite()
        {
            return Err("non-finite activity language loss or gradients".into());
        }
        let plastic = self.prepare_optimizer_batch(&mut batch, report.tokens, false)?;
        self.apply_fixed_graph_batch(&batch, 1.0, false, &plastic, 0.0)?;
        report.loss /= report.tokens as f32;
        Ok(report)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelSize, SynapticWriteGate};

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
}
