//! Reverse the deterministic activity stream used by the context experiments.
//! The discrete release schedule is locally constant away from detector ties.

use super::*;
use nerva::{core::continuous::Activation, runtime::iterative::logistic};

const K: usize = 4;
const NO_WRITE: usize = usize::MAX;

impl TokenModel {
    /// Train the graph magnitudes, shared cell memory and bias, and embeddings
    /// on independent four-tick rectangular streams. The internal head is frozen.
    /// Each suffix row is dLoss/dOutputs immediately after a token's final tick.
    /// The last row refers to the last input token. Gradients are summed, so the
    /// caller supplies any desired averaging. Each sequence starts from rest.
    ///
    /// Supports the deterministic CPU tanh backbone with fixed soft routing
    /// and immediate local releases. Differentiates the executed branch through
    /// reads, writes and previous release times, holding hard decisions fixed.
    /// At a trace clipping boundary the chosen derivative is zero.
    pub fn train_activity_batch(
        &mut self,
        rule: ActivityTrace,
        inputs: &[Vec<usize>],
        suffix_seeds: &[Vec<Vec<f32>>],
    ) -> TokenResult<()> {
        let mut batch = self.activity_gradients(rule, inputs, suffix_seeds)?;
        let plastic = self.prepare_optimizer_batch(&mut batch, 1, false)?;

        // A zero head gradient would still update existing Adam moments.
        // Mask those parameters, then use the regular graph-only update path.
        let mut host = ParameterBuffers::from_values(self.host_values(), self.host_parameters());
        let mut optimizer = self.host_optimizer.clone();
        let rate = self.config.head_learning_rate;
        if rate > 0.0 {
            let mut mask = vec![false; host.edges()];
            mask[..self.embedding.len()].fill(true);
            optimizer.learning_rate = rate;
            optimizer.step_masked(&mut host, &batch.host, &mask)?;
        }
        self.config.head_learning_rate = 0.0;
        let result = self.apply_fixed_graph_batch(&batch, 1.0, false, &plastic, 0.0);
        self.config.head_learning_rate = rate;
        result?;
        self.host_optimizer = optimizer;
        self.set_host_values(host.values());
        Ok(())
    }

    fn activity_gradients(
        &mut self,
        rule: ActivityTrace,
        inputs: &[Vec<usize>],
        suffix_seeds: &[Vec<Vec<f32>>],
    ) -> TokenResult<Batch> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return Err("activity training requires CPU execution".into());
        }
        let lane = &self.execution;
        let params = lane
            .continuous_params()
            .ok_or("expected continuous cells")?;
        if self.inference
            || self.phase.is_some()
            || self.quantized.is_some()
            || self.config.steps != K as u32
            || self.config.train_routing
            || lane.config().halting != HaltingConfig::fixed(K as u32)
            || lane.config().routing != RoutingConfig::soft(0.0, 0.5)
            || lane.config().decay_length.is_some()
            || !lane.channel_overrides().is_empty()
            || !lane.continuous_memory_offsets().is_empty()
            || !lane.continuous_bias_offsets().is_empty()
            || params.activation != Activation::Tanh
            || params.gate.is_some()
            || params.noise.is_some()
            || params.slow.is_some()
            || lane.transmission_dynamics().is_some()
            || lane.synaptic_read_gate().is_some()
            || lane.edges().enabled().contains(&false)
            || rule.delayed
        {
            return Err(
                "expected plain four-tick tanh cells, fixed soft routing and immediate writes"
                    .into(),
            );
        }
        let n = lane.edges().rows();
        if inputs.is_empty() || inputs.len() != suffix_seeds.len() {
            return Err("expected one seed suffix per activity sequence".into());
        }
        for (tokens, seeds) in inputs.iter().zip(suffix_seeds) {
            if tokens.iter().any(|&t| t >= self.vocab_size)
                || seeds.is_empty()
                || seeds.len() > tokens.len()
                || seeds
                    .iter()
                    .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
            {
                return Err("invalid activity token or suffix gradient".into());
            }
        }
        // Validate the rule before the first reset, using the stream's checks.
        drop(self.activity_stream(&[1.; K], rule)?);
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters(), n);
        for (tokens, seeds) in inputs.iter().zip(suffix_seeds) {
            let tape = FastTape::record(self, rule, tokens)?;
            tape.backward(self, rule, tokens, seeds, &mut batch);
        }
        if !batch.graph.is_finite()
            || !batch.host.is_finite()
            || !batch.memory.is_finite()
            || !batch.bias.is_finite()
        {
            return Err("non-finite activity gradient".into());
        }
        Ok(batch)
    }
}

// Row 0 is the resting state. A release at t reads the source at its
// previous release, which can be many ticks before t-1.
struct FastTape {
    outputs: Vec<Vec<f32>>,
    trace: Vec<Vec<f32>>,
    origin: Vec<Vec<usize>>,
}

impl FastTape {
    fn record(model: &mut TokenModel, rule: ActivityTrace, tokens: &[usize]) -> TokenResult<Self> {
        model.reset_state()?;
        model.clear_synaptic_trace();
        let mut stream = model.activity_stream(&[1.; K], rule)?;
        let sources = stream.execution().edges().sources().to_vec();
        let n = stream.execution().outputs().len();
        let mut last = vec![0; n];
        let mut tape = Self {
            outputs: vec![vec![0.; n]],
            trace: vec![vec![0.; sources.len()]],
            origin: vec![vec![NO_WRITE; n]],
        };
        for &token in tokens {
            for phase in 0..K {
                let mut origin = vec![NO_WRITE; n];
                stream.tick_observed((phase == 0).then_some(token), |edge, _, _, _| {
                    let i = sources[edge] as usize;
                    origin[i] = last[i];
                })?;
                for (i, &from) in origin.iter().enumerate() {
                    if from != NO_WRITE {
                        last[i] = tape.outputs.len();
                    }
                }
                let lane = stream.execution();
                tape.outputs.push(lane.outputs().to_vec());
                let mut trace = lane.synaptic_trace().to_vec();
                trace.resize(sources.len(), 0.);
                tape.trace.push(trace);
                tape.origin.push(origin);
            }
        }
        Ok(tape)
    }

    fn backward(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        seeds: &[Vec<f32>],
        batch: &mut Batch,
    ) {
        let edges = model.execution.edges();
        let (src, dst) = (edges.sources(), edges.targets());
        let (amp, sign) = (edges.amplitudes(), edges.weight_sensitivities());
        let memory = model.execution.continuous_params().unwrap().memory;
        let mut dh = vec![vec![0.; edges.rows()]; self.outputs.len()];
        let mut ds = vec![0.; edges.len()];
        let mut gates = vec![0.; edges.rows()];
        for (k, row) in seeds.iter().rev().enumerate() {
            dh[(tokens.len() - k) * K].copy_from_slice(row);
        }
        for t in (1..self.outputs.len()).rev() {
            let (x, y) = (&self.outputs[t - 1], &self.outputs[t]);
            let (past, now) = dh.split_at_mut(t);
            let dy = &mut now[0];
            let s = &self.trace[t - 1];
            // Reverse the postsynaptic write before the transition that
            // produced y. Unselected edges carry ds back unchanged.
            for k in 0..edges.len() {
                let i = src[k] as usize;
                let from = self.origin[t][i];
                if from == NO_WRITE || ds[k] == 0.0 {
                    continue;
                }
                let j = dst[k] as usize;
                let pre = self.outputs[from][i];
                let (de, prior) =
                    write_partials(rule, sign[k] * pre * y[j], s[k], self.trace[t][k]);
                let pair = ds[k] * de * sign[k];
                past[from][i] += pair * y[j];
                dy[j] += pair * pre;
                ds[k] *= prior;
            }
            let dx = &mut past[t - 1];
            for j in 0..edges.rows() {
                dy[j] *= 1. - y[j] * y[j];
                batch.bias += dy[j];
                batch.memory += dy[j] * x[j];
                dx[j] += memory * dy[j];
                gates[j] = logistic(0.5 * x[j]);
            }
            let base = tokens[(t - 1) / K] * model.input_rows.len();
            for (p, &j) in model.input_rows.iter().enumerate() {
                batch.host.edge_weights_mut()[base + p] += model.embedding_scale * dy[j];
            }
            // Each delivered amplitude is w_signed * (1+s) * gate(x) * x.
            let dw = batch.graph.edge_weights_mut();
            for k in 0..edges.len() {
                let (i, j) = (src[k] as usize, dst[k] as usize);
                let gate = gates[i];
                let d = dy[j] * gate;
                let gain = 1. + s[k];
                dw[k] += d * sign[k] * gain * x[i];
                ds[k] += d * amp[k] * x[i];
                dx[i] += d * amp[k] * gain * (1. + 0.5 * x[i] * (1. - gate));
            }
        }
    }
}

// Partial derivatives of the new trace with respect to signed
// coactivity and old trace. Choose zero for the slope of abs at zero.
fn write_partials(rule: ActivityTrace, e: f32, s: f32, next: f32) -> (f32, f32) {
    if next.abs() >= 0.9 {
        return (0.0, 0.0);
    }
    let [bias, activity, magnitude, agreement] = rule.gate.coefficients();
    let denom = 0.001 + s.abs();
    let z = s / denom;
    let g = logistic(bias + activity * e.abs() + magnitude * z.abs() + agreement * e * z);
    let sign = |v: f32| if v == 0. { 0. } else { v.signum() };
    let scale = rule.scale * 0.225;
    let slope = scale * e * g * (1. - g);
    let de = scale * g + slope * (activity * sign(e) + agreement * z);
    let ds = 1. + slope * (magnitude * sign(z) + agreement * e) * 0.001 / (denom * denom);
    (de, ds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelSize, SynapticWriteGate};

    fn setup() -> TokenResult<(TokenModel, ActivityTrace)> {
        let size = ModelSize {
            neurons: 16,
            layers: 4,
            degree: 7,
            steps: 4,
            context_length: 128,
            vocabulary_size: 8,
        };
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            threshold: 1e-5,
            release_fraction: 0.5,
            delayed: false,
        };
        Ok((
            TokenModel::from_size_with_seed(size, 12201)?.into_model(),
            rule,
        ))
    }

    #[test]
    fn suffix_gradients_match_perturbations_with_unchanged_releases() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let inputs = [vec![0, 1, 2, 3, 4, 5, 6, 7]];
        let mut seeds = [vec![vec![0.; 16]; 2]];
        seeds[0][0][5] = 0.7;
        seeds[0][1][10] = -1.;
        let batch = model.activity_gradients(rule, &inputs, &seeds)?;
        let tape = FastTape::record(&mut model, rule, &inputs[0])?;
        let checkpoint = model.training_checkpoint()?;
        let check = |analytic: f32,
                     change: &dyn Fn(&mut TokenModel, f32) -> TokenResult<()>|
         -> TokenResult<()> {
            let run = |offset| -> TokenResult<Option<f64>> {
                let mut m = TokenModel::from_checkpoint(&checkpoint)?;
                change(&mut m, offset)?;
                let run = FastTape::record(&mut m, rule, &inputs[0])?;
                if run.origin != tape.origin {
                    return Ok(None);
                }
                Ok(Some(
                    f64::from(run.outputs[28][5]) * f64::from(0.7f32)
                        - f64::from(run.outputs[32][10]),
                ))
            };
            for h in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6] {
                if let (Some(a), Some(b)) = (run(h)?, run(-h)?) {
                    let numeric = ((a - b) / (2. * f64::from(h))) as f32;
                    assert!(
                        (numeric - analytic).abs() < 0.02 * analytic.abs() + 3e-6,
                        "analytic={analytic}, numeric={numeric}, h={h}"
                    );
                    return Ok(());
                }
            }
            panic!("all perturbations changed a release decision");
        };
        // Token 0 occurs only once, six token boundaries before the first loss.
        let prefix = &batch.host.edge_weights()[..model.input_rows.len()];
        let e = (0..prefix.len())
            .max_by(|&a, &b| prefix[a].abs().total_cmp(&prefix[b].abs()))
            .unwrap();
        assert!(prefix[e].abs() > 1e-5);
        check(prefix[e], &|m, h| {
            m.embedding[e] += h;
            Ok(())
        })?;
        let edges = model.execution.edges();
        let dw = batch.graph.edge_weights();
        for channel in [SignalChannel::Excitatory, SignalChannel::Inhibitory] {
            let k = (0..edges.len())
                .filter(|&k| edges.channels()[k] == channel)
                .max_by(|&a, &b| dw[a].abs().total_cmp(&dw[b].abs()))
                .unwrap();
            let id = edges.synapse_ids()[k];
            assert!(dw[k].abs() > 1e-5);
            check(dw[k], &|m, h| {
                let synapse = m.execution.network_mut().synapse_mut(id).unwrap();
                synapse.set_weight(Weight::new(synapse.weight().get() + h)?)?;
                m.execution.refresh_edges()?;
                Ok(())
            })?;
        }
        for (memory, gradient) in [(true, batch.memory), (false, batch.bias)] {
            check(gradient, &|m, h| {
                let mut params = m.execution.continuous_params().unwrap();
                if memory {
                    params.memory += h;
                } else {
                    params.bias += h;
                }
                m.execution.set_continuous_params(params)?;
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn write_derivatives_follow_the_runtime_including_both_clip_limits() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let lane = &mut model.execution;
        let edges = lane.edges();
        let (n, m) = (edges.rows(), edges.len());
        let source = edges.sources()[0] as usize;
        let target = edges.targets()[0] as usize;
        let sign = edges.weight_sensitivities()[0];
        lane.tick_inference(&[(lane.neuron_ids()[target], 1.0)])?;
        let post = lane.outputs()[target];
        let mut write = |e: f32, s| -> TokenResult<f32> {
            lane.set_synaptic_trace(vec![s; m])?;
            let mut pre = vec![0.0; n];
            pre[source] = e / (post * sign);
            lane.advance_gated_sources_observed(
                &pre,
                &vec![true; n],
                rule.gate,
                rule.scale,
                |_, _, _, _| {},
            )?;
            Ok(lane.synaptic_trace()[0])
        };
        for (e, s) in [(0.5, 0.89), (-0.5, -0.89), (0.04, -0.0003), (-0.06, 0.0005)] {
            let next = write(e, s)?;
            assert_eq!(next.abs() == 0.9, s.abs() > 0.8);
            let (de, ds) = write_partials(rule, e, s, next);
            let numeric_e = (write(e + 1e-4, s)? - write(e - 1e-4, s)?) / 2e-4;
            let numeric_s = (write(e, s + 1e-6)? - write(e, s - 1e-6)?) / 2e-6;
            assert!((numeric_e - de).abs() < 2e-5);
            assert!((numeric_s - ds).abs() < 1e-3);
        }
        Ok(())
    }

    #[test]
    fn one_update_sums_sequences_and_preserves_a_trained_internal_head() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let inputs = [vec![3, 2, 1, 5, 6]];
        let seeds = [vec![vec![0.1; 16]]];
        model.train_batch_supervised_suffix(&inputs, 2)?;
        let initial = model.training_checkpoint()?;
        let control = TokenModel::from_checkpoint(&initial)?;
        let expected = model.activity_gradients(rule, &inputs, &seeds)?;
        model.train_activity_batch(
            rule,
            &[inputs[0].clone(), inputs[0].clone()],
            &[seeds[0].clone(), seeds[0].clone()],
        )?;
        let params = model.execution.continuous_params().unwrap();
        let old = initial.continuous.unwrap();
        let lr = model.config.backbone_learning_rate;
        assert!((params.memory - (old.memory - lr * 2. * expected.memory)).abs() < 1e-7);
        assert!((params.bias - (old.bias - lr * 2. * expected.bias)).abs() < 1e-7);
        assert_ne!(params.memory, old.memory);
        assert_ne!(params.bias, old.bias);
        assert_ne!(
            model.execution.edges().amplitudes(),
            control.execution.edges().amplitudes()
        );
        assert_ne!(model.embedding, control.embedding);
        assert_eq!(model.head, control.head);
        assert_eq!(model.head_bias, control.head_bias);
        let head = model.embedding.len()..model.host_parameters();
        assert_eq!(
            &model.host_optimizer.first_moments()[head.clone()],
            &control.host_optimizer.first_moments()[head.clone()]
        );
        assert_eq!(
            &model.host_optimizer.parameter_updates()[head.clone()],
            &control.host_optimizer.parameter_updates()[head]
        );
        assert_eq!(model.graph_optimizer.steps(), 2);
        assert_eq!(model.host_optimizer.steps(), 2);
        // The next sequence must start from a clean activity stream.
        assert!(model.execution.synaptic_trace().is_empty());
        Ok(())
    }

    #[test]
    fn unsupported_dynamics_and_bad_seeds_fail_before_reset() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let inputs = [vec![0, 1]];
        let seeds = [vec![vec![1.; 16]]];
        model.forward_with_gated_trace(3, 1., rule.gate)?;
        let state = model.execution.state().clone();
        let trace = model.execution.synaptic_trace().to_vec();
        for invalid in [
            vec![],
            vec![vec![0.; 15]],
            vec![vec![f32::NAN; 16]],
            vec![vec![0.; 16]; 3],
        ] {
            assert!(
                model
                    .train_activity_batch(rule, &inputs, &[invalid])
                    .is_err()
            );
        }
        assert!(model.train_activity_batch(rule, &inputs, &[]).is_err());
        assert!(
            model
                .train_activity_batch(rule, &[vec![8]], &seeds)
                .is_err()
        );
        assert!(
            model
                .train_activity_batch(
                    ActivityTrace {
                        delayed: true,
                        ..rule
                    },
                    &inputs,
                    &seeds
                )
                .is_err()
        );
        model.set_synaptic_read_gate(Some(crate::SynapticReadGate::new([0.; 5])?));
        assert!(model.train_activity_batch(rule, &inputs, &seeds).is_err());
        assert_eq!(model.execution.state(), &state);
        assert_eq!(model.execution.synaptic_trace(), trace);
        assert_eq!(model.graph_optimizer.steps(), 0);
        Ok(())
    }
}
