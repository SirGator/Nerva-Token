//! Read-only adjoint measurements on the executed Fast branch.
use super::*;

pub(super) enum Gradient<'a> {
    Carried {
        trace: &'a [f32],
        slow: Option<&'a [f32]>,
    },
    Scale(f64),
    Current(&'a [f32]),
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
                    Gradient::Carried { trace, .. } => row.1 = norm(trace),
                    Gradient::Scale(_) | Gradient::Current(_) => (),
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

impl TokenModel {
    pub(in crate::model) fn direct_sensitivities(
        &mut self,
        rule: ActivityTrace,
        inputs: &[usize],
        target: usize,
        contrast: &[usize],
    ) -> TokenResult<(SequenceReport, Vec<NeuralTokenSensitivity>)> {
        if !self.is_direct()
            || inputs.is_empty()
            || inputs.len() != contrast.len()
            || target >= self.vocab_size
            || inputs.iter().chain(contrast).any(|&v| v >= self.vocab_size)
        {
            return Err("expected direct ports, aligned inputs and a valid target".into());
        }
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return Err("use the CPU for diagnostic sensitivities".into());
        }
        self.validate_activity_dynamics(rule)?;
        let period = self.fast_drive().period;
        let tape = FastTape::record(self, rule, inputs)?;
        let n = self.execution.edges().rows();
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters(), n);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.,
            spikes: 0,
        };
        let readout = self.sequence_parts().0;
        let step = readout.project(&tape.outputs[inputs.len() * period], period as u32, 0)?;
        let delta = readout.accumulate_weighted_head_bias_gradient(
            &mut batch,
            &mut report,
            &step.logits,
            target,
            (period, step.spikes, n),
            1.,
        );
        let gradient = readout.backward_readout_rows(&[], delta)?;
        let seed = readout.output_seed(&gradient, n).rows;
        let mut rows = vec![NeuralTokenSensitivity::default(); inputs.len()];
        let seeds = [seed];
        let released = ReleaseAdjoints::new(n, inputs.len(), &seeds, period);
        let mut scale = 1.;
        tape.reverse::<true>(self, rule, inputs, released, &mut batch, |tick, g| {
            let i = (tick - 1) / period;
            let row = &mut rows[i];
            match g {
                Gradient::Scale(factor) => scale *= factor,
                Gradient::Current(z) => {
                    let actual = f64::from(z[self.input_rows[inputs[i]]]);
                    let other = f64::from(z[self.input_rows[contrast[i]]]);
                    row.amplitude += scale * actual;
                    row.toward_contrast +=
                        scale * f64::from(self.embedding_scale) * (other - actual);
                }
                Gradient::Activity(h) if tick.is_multiple_of(period) => {
                    row.activity = scale * norm(h)
                }
                Gradient::Carried { trace, slow } if tick.is_multiple_of(period) => {
                    row.trace = scale * norm(trace);
                    row.carried_slow = scale * slow.map_or(0., norm);
                }
                _ => (),
            }
        });
        if !report.loss.is_finite()
            || rows.iter().any(|r| {
                ![
                    r.activity,
                    r.trace,
                    r.carried_slow,
                    r.amplitude,
                    r.toward_contrast,
                ]
                .iter()
                .all(|v| v.is_finite())
            })
        {
            return Err("non-finite direct sensitivity".into());
        }
        Ok((report, rows))
    }
}
