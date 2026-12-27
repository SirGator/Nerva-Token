//! Read-only adjoint measurements on the executed Fast branch.
use super::*;

pub(super) enum Gradient<'a> {
    Trace(&'a [f32]),
    Activity(&'a [f32]),
}

fn norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

impl TokenModel {
    /// Isolate the native next-token loss for the final token of a sequence.
    /// The preceding inputs run from rest, with no weight or optimizer update.
    /// At each input's last tick the callback receives its zero-based index
    /// and the L2 norms of the activity, trace and embedding gradients, in
    /// that order. The embedding gradient sums all occurrences of its ID.
    ///
    /// Holds the discrete release schedule fixed. The activity derivative
    /// includes same-tick writes and later references to the released source.
    /// The trace derivative measures sensitivity to the post-write edge state,
    /// even when the actual write scale is zero.
    pub fn observe_final_activity_gradient(
        &mut self,
        rule: ActivityTrace,
        sequence: &[usize],
        mut observe: impl FnMut(usize, f64, f64, f64),
    ) -> TokenResult<SequenceReport> {
        if sequence.len() < 2 || sequence.iter().any(|&v| v >= self.vocab_size) {
            return Err("expected at least one valid input and a valid target".into());
        }
        self.validate_activity_training(rule)?;
        let (&target, tokens) = sequence.split_last().unwrap();
        let tape = FastTape::record(self, rule, tokens)?;
        let n = self.execution.edges().rows();
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters(), n);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        let outputs = &tape.outputs[tokens.len() * K];
        let readout = self.sequence_parts().0;
        let step = readout.project(outputs, K as u32, 0)?;
        let features = readout.accumulate_head(&mut batch, &mut report, &step, target, K, n);
        let raw = readout.gather_readout(std::iter::once(outputs.as_slice()));
        let gradient = readout.backward_readout_rows(&raw, features)?;
        let seed = readout.output_seed(&gradient, n).rows;
        let mut norms = vec![(0., 0.); tokens.len()];
        tape.backward_observed(self, rule, tokens, &[seed], &mut batch, |tick, gradient| {
            if tick.is_multiple_of(K) {
                let row = &mut norms[tick / K - 1];
                match gradient {
                    Gradient::Activity(dh) => row.0 = norm(dh),
                    Gradient::Trace(ds) => row.1 = norm(ds),
                }
            }
        });
        if !report.loss.is_finite()
            || !batch.host.is_finite()
            || norms.iter().any(|(h, s)| !h.is_finite() || !s.is_finite())
        {
            return Err("non-finite final target gradient".into());
        }
        let width = self.input_rows.len();
        for (i, (&token, (dh, ds))) in tokens.iter().zip(norms).enumerate() {
            let start = token * width;
            observe(
                i,
                dh,
                ds,
                norm(&batch.host.edge_weights()[start..start + width]),
            );
        }
        Ok(report)
    }
}
