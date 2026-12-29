//! Reverse the deterministic activity stream used by the context experiments.
//! The discrete release schedule is locally constant away from detector ties.

use super::*;
use nerva::{core::continuous::Activation, runtime::iterative::logistic};

#[cfg(all(test, feature = "cuda"))]
mod cuda_probe;
mod fitted_head;
mod horizon;
mod language;

const K: usize = 4;
const NO_WRITE: u32 = u32::MAX;

/// Keep the four-step reference stream intact. The direct path repeats a
/// single indexed drive for the whole interval so pending state is constant.
#[derive(Clone, Copy)]
struct Drive {
    period: usize,
    direct: bool,
}

impl Drive {
    fn kernel(self) -> &'static [f32] {
        if self.direct { &[1.] } else { &[1.; K] }
    }

    fn input(self, token: usize, phase: usize) -> Option<usize> {
        (self.direct || phase == 0).then_some(token)
    }
}

impl TokenModel {
    fn fast_drive(&self) -> Drive {
        let direct = self.is_direct();
        Drive {
            period: if direct {
                self.config.steps as usize
            } else {
                K
            },
            direct,
        }
    }
}

impl TokenModel {
    /// Train the graph magnitudes, shared cell memory and bias, and embeddings
    /// on independent four-tick rectangular streams. The internal head is frozen.
    /// Each suffix row is dLoss/dOutputs immediately after a token's final tick.
    /// The last row refers to the last input token. Gradients are summed, so the
    /// caller supplies any desired averaging. Each sequence starts from rest.
    ///
    /// Supports tanh cells with fixed presynaptic gates and immediate local releases.
    /// A sparse gate uses the derivative of the selected branch, including
    /// the transmitting branch for a score exactly on its cutoff.
    /// CPU is the default. With the cuda feature, explicitly calling `use_cuda`
    /// selects experimental CUDA cell transitions. Aggregation, writes, backward
    /// and optimization stay on the host. Rounding can affect hard decisions
    /// and accumulate across optimizer updates. Compact aggregation is unsupported.
    /// Differentiates the executed branch through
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
        batch.frozen_table = Some(FrozenTable::Output);
        self.apply_fixed_graph_batch(&batch, 1.0, false, &plastic, 0.0)
    }

    // Both suffix supervision and language training differentiate this exact
    // fixed-period transition and its immediate, undamped writes.
    fn validate_activity_training(&mut self, rule: ActivityTrace) -> TokenResult<()> {
        if self.inference {
            return Err("cannot train a frozen activity graph".into());
        }
        self.validate_activity_dynamics(rule)
    }

    fn validate_activity_dynamics(&mut self, rule: ActivityTrace) -> TokenResult<()> {
        #[cfg(feature = "cuda")]
        if let Some(backend) = &self.cuda {
            use nerva::compute::ComputeBackend;
            if backend.supports_compact_continuous_inference() {
                return Err("Fast training supports use_cuda without compact aggregation".into());
            }
        }
        let lane = &self.execution;
        let params = lane
            .continuous_params()
            .ok_or("expected continuous cells")?;
        if self.quantized.is_some()
            || (!self.is_direct() && self.config.steps != K as u32)
            || self.config.train_routing
            || lane.config().halting != HaltingConfig::fixed(self.config.steps)
            || lane.config().routing.fixed_source_gate().is_none()
            || lane.config().decay_length.is_some()
            || !lane.channel_overrides().is_empty()
            || (!self.is_direct()
                && (!lane.continuous_memory_offsets().is_empty()
                    || !lane.continuous_bias_offsets().is_empty()))
            || params.activation != Activation::Tanh
            || (!self.is_direct() && params.gate.is_some())
            || params.noise.is_some()
            || (!self.is_direct() && params.slow.is_some())
            || !lane.continuous_slow_retention_offsets().is_empty()
            || lane.transmission_dynamics().is_some()
            || lane.synaptic_read_gate().is_some()
            || lane.edges().enabled().contains(&false)
            || rule.delayed
        {
            return Err(
                "expected supported fixed-period tanh cells, fixed source routing and immediate writes"
                    .into(),
            );
        }
        // Validate the rule before the first reset, using the stream's checks.
        drop(self.activity_stream(self.fast_drive().kernel(), rule)?);
        Ok(())
    }

    fn activity_gradients(
        &mut self,
        rule: ActivityTrace,
        inputs: &[Vec<usize>],
        suffix_seeds: &[Vec<Vec<f32>>],
    ) -> TokenResult<Batch> {
        if self.phase.is_some() {
            return Err("external activity suffix gradients require no training phase".into());
        }
        let n = self.execution.edges().rows();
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
        self.validate_activity_training(rule)?;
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

// Releases of one source form a chain: every release refers only to the
// immediately preceding one. Sweeping backwards, at most one earlier tick
// per source can still be waiting for its write gradient. Several outgoing
// edges may contribute to that same tick, in their original traversal order.
struct ReleaseAdjoints<'a> {
    pending: Vec<(u32, f32)>,
    seeds: &'a [Vec<f32>],
    first_tick: usize,
    period: usize,
    first_row: usize,
}

impl<'a> ReleaseAdjoints<'a> {
    fn new(rows: usize, tokens: usize, seeds: &'a [Vec<f32>], period: usize) -> Self {
        Self {
            pending: vec![(NO_WRITE, 0.); rows],
            seeds,
            first_tick: (tokens + 1 - seeds.len()) * period,
            period,
            first_row: 0,
        }
    }

    fn terminal(rows: usize, tick: usize, seed: &'a Vec<f32>) -> Self {
        Self {
            pending: vec![(NO_WRITE, 0.); rows],
            seeds: std::slice::from_ref(seed),
            first_tick: tick,
            period: 1,
            first_row: 0,
        }
    }

    fn value(&self, tick: usize, source: usize) -> f32 {
        let (due, value) = self.pending[source];
        if due as usize == tick {
            value
        } else if tick >= self.first_tick
            && (tick - self.first_tick).is_multiple_of(self.period)
            && source >= self.first_row
        {
            self.seeds[(tick - self.first_tick) / self.period]
                .get(source - self.first_row)
                .copied()
                .unwrap_or(0.)
        } else {
            0.
        }
    }

    fn add(&mut self, from: u32, source: usize, contribution: f32) {
        // Start with the target seed *before* adding the first edge, as in
        // a fully seeded dense tape. Adding that seed later changes f32 ties.
        let prior = self.value(from as usize, source);
        self.pending[source] = (from, prior + contribution);
    }
}

// Row 0 is the resting state. A release at t reads the source at its
// previous release, which can be many ticks before t-1.
struct FastTape {
    // When enabled, row t-1 holds the input of the transition x[t-1] -> x[t].
    currents: Option<Vec<Vec<f32>>>,
    // Slow states precede the corresponding transition. No storage for
    // trajectories without a second continuous state.
    slow: Option<Vec<Vec<f32>>>,
    outputs: Vec<Vec<f32>>,
    checkpoints: Vec<Vec<f32>>,
    stride: usize,
    origin: Vec<Vec<u32>>,
}

impl FastTape {
    fn record(model: &mut TokenModel, rule: ActivityTrace, tokens: &[usize]) -> TokenResult<Self> {
        Self::record_strided(model, rule, tokens, None)
    }

    // Tick zero is the initial state. Reserve u32::MAX for rows without a
    // release, and reject overflow before resetting the persistent lane.
    fn checked_ticks(tokens: usize, period: usize) -> TokenResult<usize> {
        tokens
            .checked_mul(period)
            .filter(|&ticks| ticks < NO_WRITE as usize)
            .ok_or_else(|| "activity sequence exceeds the Fast release index range".into())
    }

    fn record_strided(
        model: &mut TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        stride: Option<usize>,
    ) -> TokenResult<Self> {
        let drive = model.fast_drive();
        let ticks = Self::checked_ticks(tokens.len(), drive.period)?;
        let inputs = tokens
            .iter()
            .flat_map(|&token| (0..drive.period).map(move |phase| drive.input(token, phase)));
        Self::record_ticks(model, rule, ticks, stride, inputs)
    }

    fn record_silence(
        model: &mut TokenModel,
        rule: ActivityTrace,
        ticks: usize,
    ) -> TokenResult<Self> {
        Self::record_ticks(model, rule, ticks, None, std::iter::repeat_n(None, ticks))
    }

    fn record_ticks(
        model: &mut TokenModel,
        rule: ActivityTrace,
        ticks: usize,
        stride: Option<usize>,
        inputs: impl Iterator<Item = Option<usize>>,
    ) -> TokenResult<Self> {
        // Minimize the number of stored edge rows, about T/stride + stride.
        let stride = stride.unwrap_or_else(|| ticks.isqrt().max(1));
        model.reset_state()?;
        model.clear_synaptic_trace();
        let mut stream = model.activity_stream(model.fast_drive().kernel(), rule)?;
        let sources = stream.execution().edges().sources().to_vec();
        let n = stream.execution().outputs().len();
        let mut last = vec![0; n];
        let params = stream.execution().continuous_params().unwrap();
        let mut tape = Self {
            currents: (params.gate.is_some() || params.slow.is_some())
                .then(|| Vec::with_capacity(ticks)),
            slow: params.slow.map(|_| Vec::with_capacity(ticks)),
            outputs: vec![vec![0.; n]],
            checkpoints: vec![vec![0.; sources.len()]],
            stride,
            origin: vec![vec![NO_WRITE; n]],
        };
        for input in inputs {
            if let Some(record) = &mut tape.slow {
                record.push(stream.execution().slow_states().to_vec());
            }
            let mut origin = vec![NO_WRITE; n];
            stream.tick_recording(input, true, tape.currents.as_mut(), |edge, _, _, _| {
                let i = sources[edge] as usize;
                origin[i] = last[i];
            })?;
            for (i, &from) in origin.iter().enumerate() {
                if from != NO_WRITE {
                    last[i] = tape.outputs.len() as u32;
                }
            }
            let lane = stream.execution();
            tape.outputs.push(lane.outputs().to_vec());
            let t = tape.outputs.len() - 1;
            if t.is_multiple_of(stride) || t == ticks {
                let mut trace = lane.synaptic_trace().to_vec();
                trace.resize(sources.len(), 0.);
                tape.checkpoints.push(trace);
            }
            tape.origin.push(origin);
        }
        Ok(tape)
    }

    // Fill only the interior rows. Both boundary rows are exact snapshots.
    // Reversing additions by subtraction loses bits, and saturation destroys
    // information. Instead replay the undamped writes (retention one) forward
    // from the recorded releases, without rerunning cells or detector logic.
    fn replay_interior(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        block: usize,
        rows: &mut [Vec<f32>],
    ) {
        let edges = model.execution.edges();
        let (src, dst) = (edges.sources(), edges.targets());
        // Fixed routing, no distance decay: the sensitivity is the polarity.
        let sign = edges.weight_sensitivities();
        let mut previous = &self.checkpoints[block];
        for (offset, row) in rows.iter_mut().enumerate() {
            let t = block * self.stride + offset + 1;
            row.copy_from_slice(previous);
            for k in 0..edges.len() {
                let i = src[k] as usize;
                let from = self.origin[t][i];
                if from != NO_WRITE {
                    // Tanh already bounds pre and post. Keep the runtime's
                    // f32 multiplication order even for the 0.225 factor.
                    let pre = self.outputs[from as usize][i];
                    let post = self.outputs[t][dst[k] as usize];
                    let s = previous[k];
                    let z = s / (0.001 + s.abs());
                    let g = write_gain(rule, sign[k] * pre * post, z);
                    let raw = g * (0.225 * sign[k] * pre * post);
                    row[k] = (s + raw * rule.scale).clamp(-0.9, 0.9);
                }
            }
            previous = row;
        }
    }

    fn backward(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        seeds: &[Vec<f32>],
        batch: &mut Batch,
    ) {
        self.backward_observed(model, rule, tokens, seeds, batch, |_, _| {});
    }

    fn backward_observed(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        seeds: &[Vec<f32>],
        batch: &mut Batch,
        observe: impl FnMut(usize, horizon::Gradient<'_>),
    ) {
        let gradients = ReleaseAdjoints::new(
            model.execution.edges().rows(),
            tokens.len(),
            seeds,
            model.fast_drive().period,
        );
        self.backward_from(model, rule, tokens, gradients, batch, observe);
    }

    fn backward_from(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        released: ReleaseAdjoints<'_>,
        batch: &mut Batch,
        observe: impl FnMut(usize, horizon::Gradient<'_>),
    ) {
        self.reverse::<false>(model, rule, tokens, released, batch, observe)
    }

    // Only the single-target diagnostic can change adjoint units. Its Batch
    // is discarded, and no earlier loss seeds are introduced during reversal.
    fn reverse<const FINAL_PROBE: bool>(
        &self,
        model: &TokenModel,
        rule: ActivityTrace,
        tokens: &[usize],
        mut released: ReleaseAdjoints<'_>,
        batch: &mut Batch,
        mut observe: impl FnMut(usize, horizon::Gradient<'_>),
    ) {
        if FINAL_PROBE {
            assert_eq!(released.seeds.len(), 1);
            assert_eq!(released.first_tick, self.outputs.len() - 1);
        }
        let edges = model.execution.edges();
        let (src, dst) = (edges.sources(), edges.targets());
        let (amp, sign) = (edges.amplitudes(), edges.weight_sensitivities());
        let params = model.execution.continuous_params().unwrap();
        let memory = params.memory;
        let offsets = model.execution.continuous_memory_offsets();
        // Resolve stable identities once per sequence. No per-tick map lookups
        // or per-edge state are needed for the local time scales.
        let row_memory: Option<Vec<_>> = (!offsets.is_empty()).then(|| {
            edges
                .neuron_ids()
                .iter()
                .map(|id| memory + offsets.get(id).copied().unwrap_or_default())
                .collect()
        });
        let routing = model.execution.config().routing;
        let delivery = routing
            .fixed_source_gate()
            .expect("validated activity routing");
        let biases = model.execution.continuous_bias_offsets();
        let intrinsic_bias = !biases.is_empty();
        let cells = self.currents.as_ref().map(|currents| {
            let parameters: Vec<_> = edges
                .neuron_ids()
                .iter()
                .enumerate()
                .map(|(i, id)| ContinuousParams {
                    bias: params.bias + biases.get(id).copied().unwrap_or_default(),
                    memory: row_memory.as_ref().map_or(memory, |m| m[i]),
                    ..params
                })
                .collect();
            (currents, parameters)
        });
        let mut dy = vec![0.; edges.rows()];
        if let Some(last) = released.seeds.last() {
            dy[released.first_row..][..last.len()].copy_from_slice(last);
        }
        let mut dx = vec![0.; edges.rows()];
        let mut dslow = self.slow.as_ref().map(|s| (s, vec![0.; edges.rows()]));
        let mut ds = vec![0.; edges.len()];
        let mut gates = vec![0.; edges.rows()];
        let last = self.outputs.len() - 1;
        let mut interior = vec![vec![0.; edges.len()]; self.stride - 1];
        for t in (1..=last).rev() {
            if FINAL_PROBE {
                // A long unstable trajectory can exceed f32 range even when
                // the forward graph stays bounded. Renormalize all live
                // adjoints by the same exact power of two, including source
                // contributions that will be consumed many ticks from now.
                const FACTOR: f32 = (1_u64 << 60) as f32;
                if dy
                    .iter()
                    .chain(&ds)
                    .chain(dslow.iter().flat_map(|(_, a)| a))
                    .chain(released.pending.iter().map(|(_, v)| v))
                    .any(|v| v.abs() >= FACTOR)
                {
                    for v in dy
                        .iter_mut()
                        .chain(&mut ds)
                        .chain(dslow.iter_mut().flat_map(|(_, a)| a))
                        .chain(released.pending.iter_mut().map(|(_, v)| v))
                    {
                        *v /= FACTOR;
                    }
                    observe(t, horizon::Gradient::Scale(f64::from(FACTOR)));
                }
            }
            let block = (t - 1) / self.stride;
            let start = block * self.stride;
            let end = last.min(start + self.stride);
            if t == end {
                self.replay_interior(model, rule, block, &mut interior[..end - start - 1]);
            }
            let s = if t == start + 1 {
                &self.checkpoints[block]
            } else {
                &interior[t - start - 2]
            };
            let next = if t == end {
                &self.checkpoints[block + 1]
            } else {
                &interior[t - start - 1]
            };
            let (x, y) = (&self.outputs[t - 1], &self.outputs[t]);
            // ds already includes all later reads of this post-write trace.
            observe(
                t,
                horizon::Gradient::Carried {
                    trace: &ds,
                    slow: dslow.as_ref().map(|(_, gradient)| gradient.as_slice()),
                },
            );
            // Reverse the postsynaptic write before the transition that
            // produced y. Unselected edges carry ds back unchanged.
            for k in 0..edges.len() {
                let i = src[k] as usize;
                let from = self.origin[t][i];
                if from == NO_WRITE || ds[k] == 0.0 {
                    continue;
                }
                let j = dst[k] as usize;
                let pre = self.outputs[from as usize][i];
                let (de, prior) = write_partials(rule, sign[k] * pre * y[j], s[k], next[k]);
                let pair = ds[k] * de * sign[k];
                released.add(from, i, pair * y[j]);
                dy[j] += pair * pre;
                ds[k] *= prior;
            }
            // h_t also feeds this tick's writes. Observe its full adjoint
            // before applying the derivative of tanh.
            observe(t, horizon::Gradient::Activity(&dy));
            for j in 0..edges.rows() {
                let (bias, prev) = if let Some((currents, parameters)) = &cells {
                    // Replay the exact per-cell transition. The gate sees the
                    // integrated current before the intrinsic bias is added.
                    let p = parameters[j];
                    let current = currents[t - 1][j];
                    let g = if let Some((slow, adjoint)) = &mut dslow {
                        let step = p.forward_state(x[j], slow[t - 1][j], current);
                        let g = p.backward_state(step, dy[j], adjoint[j]);
                        adjoint[j] = g.previous_slow;
                        for (total, part) in batch.slow.iter_mut().zip(g.slow) {
                            *total += part;
                        }
                        g
                    } else {
                        p.backward(p.forward(x[j], current), dy[j])
                    };
                    for (total, part) in batch.gate.iter_mut().zip(g.gate) {
                        *total += part;
                    }
                    dy[j] = g.input;
                    (g.bias, g.previous)
                } else {
                    dy[j] *= 1. - y[j] * y[j];
                    let factor = row_memory.as_ref().map_or(memory, |m| m[j]);
                    (dy[j], factor * dy[j])
                };
                batch.bias += bias;
                if intrinsic_bias {
                    batch.bias_rows[j] += bias;
                }
                if row_memory.is_some() {
                    batch.memory_rows[j] += bias * x[j];
                } else {
                    batch.memory += bias * x[j];
                }
                dx[j] = released.value(t - 1, j) + prev;
                gates[j] = delivery.gate(x[j]);
            }
            if model.is_direct() {
                // All tick currents within an event share one stimulus amplitude.
                observe(t, horizon::Gradient::Current(&dy));
            } else {
                let base = tokens[(t - 1) / K] * model.input_rows.len();
                for (p, &j) in model.input_rows.iter().enumerate() {
                    batch.host.edge_weights_mut()[base + p] += model.embedding_scale * dy[j];
                }
            }
            // Each delivered amplitude is w_signed * (1+s) * gate(x) * x.
            // A suppressed gate sets d to zero, including the source term.
            // The local trace adjoints above are independent of transmission.
            let dw = batch.graph.edge_weights_mut();
            for k in 0..edges.len() {
                let (i, j) = (src[k] as usize, dst[k] as usize);
                let gate = gates[i];
                let d = dy[j] * gate;
                let gain = 1. + s[k];
                dw[k] += d * sign[k] * gain * x[i];
                ds[k] += d * amp[k] * x[i];
                dx[i] += d * amp[k] * gain * (1. + routing.gate_gain * x[i] * (1. - gate));
            }
            std::mem::swap(&mut dy, &mut dx);
        }
    }
}

fn write_gain(rule: ActivityTrace, e: f32, z: f32) -> f32 {
    let [bias, activity, magnitude, agreement] = rule.gate.coefficients();
    logistic(bias + activity * e.abs() + magnitude * z.abs() + agreement * e * z)
}

// Partial derivatives of the new trace with respect to signed
// coactivity and old trace. Choose zero for the slope of abs at zero.
fn write_partials(rule: ActivityTrace, e: f32, s: f32, next: f32) -> (f32, f32) {
    if next.abs() >= 0.9 {
        return (0.0, 0.0);
    }
    let [_, activity, magnitude, agreement] = rule.gate.coefficients();
    let denom = 0.001 + s.abs();
    let z = s / denom;
    let g = write_gain(rule, e, z);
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

    fn backward(
        model: &TokenModel,
        tape: &FastTape,
        rule: ActivityTrace,
        tokens: &[usize],
        seeds: &[Vec<f32>],
    ) -> Batch {
        let edges = model.execution.edges();
        let mut batch = Batch::new(edges.len(), model.host_parameters(), edges.rows());
        tape.backward(model, rule, tokens, seeds, &mut batch);
        batch
    }

    pub(super) fn same_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits(), "{x} vs {y}");
        }
    }

    fn same_gradients(a: &Batch, b: &Batch) {
        same_bits(a.graph.edge_weights(), b.graph.edge_weights());
        same_bits(a.host.edge_weights(), b.host.edge_weights());
        same_bits(&[a.bias, a.memory], &[b.bias, b.memory]);
    }

    #[test]
    fn release_adjoints_match_dense_seeds_and_tied_edge_additions() {
        // At 2^24, each +1 is a half-ULP tie. Summing both edges before
        // applying the seed would incorrectly increase the result by two.
        let tie = 16_777_216.0_f32;
        let seeds = [
            vec![tie, -tie, 0.125, -0.0],
            vec![2., 4., 8., 16.],
            vec![1., 3., 5., 7.],
            vec![0.25, 0.5, 0.75, 1.],
        ];
        // Simultaneous releases, different previous releases, adjacent
        // ticks, and one source which never releases.
        let chains: [&[usize]; 4] = [&[0, 4, 12, 16], &[0, 4, 8, 9, 16], &[0, 4, 16], &[0]];
        for offset in 0..seeds.len() {
            let mut dense = vec![vec![0.; 4]; 4 * K + 1];
            let mut released = ReleaseAdjoints::new(4, 4, &seeds[offset..], K);
            for i in offset..seeds.len() {
                dense[(i + 1) * K].copy_from_slice(&seeds[i]);
            }
            for t in (1..=4 * K).rev() {
                for (i, chain) in chains.iter().enumerate() {
                    if let Some(pair) = chain.windows(2).find(|p| p[1] == t) {
                        let from = pair[0];
                        let delta = if i == 1 { -1. } else { 1. };
                        for _ in 0..2 {
                            released.add(from as u32, i, delta);
                            dense[from][i] += delta;
                        }
                    }
                    assert_eq!(
                        released.value(t - 1, i).to_bits(),
                        dense[t - 1][i].to_bits()
                    );
                }
            }
            if offset == 0 {
                same_bits(&dense[K][..2], &[tie, -tie]);
            }
        }
    }

    #[test]
    fn readout_features_and_gradient_windows_match_dense_rows() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let tokens: Vec<_> = (0..23).map(|t| (t + t / 3) % 8).collect();
        assert_eq!(language::readout_start(&[4, 6, 8, 10]), None);
        assert_eq!(language::readout_start(&[7, 6, 5, 4]), None);
        assert_eq!(language::readout_start(&[4, 4, 5, 6]), None);
        for normalization in [
            ReadoutNormalization::CalibratedCentering,
            ReadoutNormalization::LayerNorm { epsilon: 1e-5 },
            ReadoutNormalization::RmsNorm { epsilon: 1e-6 },
        ] {
            model.use_readout_normalization(normalization)?;
            model.reset_state()?;
            model.clear_synaptic_trace();
            let mut stream = model.activity_stream(&[1.; K], rule)?;
            for &token in &tokens {
                for tick in 0..K {
                    stream.tick((tick == 0).then_some(token))?;
                }
            }
            let trace = stream.execution().synaptic_trace().to_vec();
            let features = stream.observe_features()?;
            same_bits(&features, &stream.observe()?.features);
            same_bits(&trace, stream.execution().synaptic_trace());
            assert_eq!(stream.ticks(), (tokens.len() * K) as u64);
            drop(stream);
            // Exercise zero padding before and after the readout, plus a
            // window that starts at row zero or ends at the final cell.
            let tape = FastTape::record(&mut model, rule, &tokens)?;
            for first in [0, 5, 12] {
                model.readout_rows = (first..first + 4).collect();
                assert_eq!(language::readout_start(&model.readout_rows), Some(first));
                let readout = model.sequence_parts().0;
                let compact: Vec<_> = (1..=tokens.len())
                    .map(|i| {
                        let output = &tape.outputs[i * K];
                        let raw = readout.gather_readout(std::iter::once(output.as_slice()));
                        readout.backward_readout_rows(&raw, vec![0.1, -0.01, i as f32 * 0.02, 0.03])
                    })
                    .collect::<TokenResult<_>>()?;
                let dense: Vec<_> = compact
                    .iter()
                    .map(|seed| readout.output_seed(seed, 16).rows)
                    .collect();
                for start in [0, 7, tokens.len() - 1] {
                    let expected = backward(&model, &tape, rule, &tokens, &dense[start..]);
                    let mut released = ReleaseAdjoints::new(16, tokens.len(), &compact[start..], K);
                    released.first_row = first;
                    let mut actual =
                        Batch::new(model.execution.edges().len(), model.host_parameters(), 16);
                    tape.backward_from(&model, rule, &tokens, released, &mut actual, |_, _| {});
                    same_gradients(&expected, &actual);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "isolated readout profile, run in release mode with --ignored --nocapture"]
    fn profile_fast_readout() -> TokenResult<()> {
        use std::{hint::black_box, time::Instant};
        let (_, rule) = setup()?;
        for neurons in [1000, 10_000] {
            let size = ModelSize {
                neurons,
                layers: 4,
                degree: 16,
                steps: 4,
                context_length: 23,
                vocabulary_size: 135,
            };
            let mut model = TokenModel::from_size_with_seed(size, 13501)?.into_model();
            let width = model.readout_rows.len();
            assert!(language::readout_start(&model.readout_rows).is_some());
            let mut stream = model.activity_stream(&[1.; K], rule)?;
            for token in [
                0, 51, 79, 7, 83, 62, 3, 10, 127, 89, 23, 3, 40, 84, 22, 118, 14, 3, 11,
            ] {
                for tick in 0..K {
                    stream.tick((tick == 0).then_some(token))?;
                }
            }
            same_bits(&stream.observe()?.features, &stream.observe_features()?);
            // Only the final observation is timed, excluding all 76 cell ticks.
            let count = 500;
            for rep in 0..7 {
                for full in [rep % 2 == 0, rep % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..count {
                        if full {
                            black_box(stream.observe()?);
                        } else {
                            black_box(stream.observe_features()?);
                        }
                    }
                    let ns = start.elapsed().as_nanos() / count;
                    println!("neurons={neurons} width={width} rep={rep} full={full} ns={ns}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gradient_observer_preserves_backward_bits_and_native_loss() -> TokenResult<()> {
        let (mut model, rule) = setup()?;
        let sequence = vec![0, 1, 2, 1, 3, 5, 6, 7];
        let tokens = &sequence[..sequence.len() - 1];
        let tape = FastTape::record(&mut model, rule, tokens)?;
        let seeds = [vec![0.025; 16]];
        let expected = backward(&model, &tape, rule, tokens, &seeds);
        let edges = model.execution.edges();
        let mut batch = Batch::new(edges.len(), model.host_parameters(), edges.rows());
        let mut callbacks = 0;
        tape.backward_observed(&model, rule, tokens, &seeds, &mut batch, |tick, g| {
            match g {
                horizon::Gradient::Scale(_) | horizon::Gradient::Current(_) => {
                    panic!("expected embedded reference")
                }
                horizon::Gradient::Carried { trace: ds, slow } => {
                    assert!(slow.is_none());
                    if tick == tokens.len() * K {
                        assert!(ds.iter().all(|&x| x == 0.));
                    }
                }
                horizon::Gradient::Activity(dh) => {
                    if tick == tokens.len() * K {
                        same_bits(dh, &seeds[0]);
                    }
                }
            }
            callbacks += 1;
        });
        assert_eq!(callbacks, 2 * tokens.len() * K);
        same_gradients(&expected, &batch);

        let mut loss = None;
        model.evaluate_activity_language_observed(
            rule,
            std::slice::from_ref(&sequence),
            |i, target, step| {
                if i == tokens.len() {
                    loss = Some(cross_entropy(&step.logits, target));
                }
            },
        )?;
        let before = model.host_values();
        let mut norms = Vec::new();
        let isolated = model.observe_final_activity_gradient(rule, &sequence, |i, h, s, e| {
            assert_eq!(i, norms.len());
            norms.push((h, s, e));
        })?;
        assert_eq!(isolated.tokens, 1);
        assert_eq!(Some(isolated.loss), loss);
        assert_eq!(tokens.len(), norms.len());
        assert_eq!(norms.last().unwrap().1, 0.);
        assert!(norms[0].2 > 0.);
        assert_eq!(norms[1].2, norms[3].2);
        assert_eq!(before, model.host_values());
        assert_eq!(model.graph_optimizer.steps(), 0);
        assert_eq!(model.host_optimizer.steps(), 0);
        Ok(())
    }

    #[test]
    fn release_indices_keep_the_sentinel_outside_the_tick_range() -> TokenResult<()> {
        let limit = (u32::MAX as usize - 1) / K;
        assert_eq!(FastTape::checked_ticks(limit, K)?, limit * K);
        assert!(FastTape::checked_ticks(limit + 1, K).is_err());
        assert!(FastTape::checked_ticks(usize::MAX, K).is_err());
        Ok(())
    }

    #[test]
    fn replay_matches_all_runtime_traces_and_gradients_including_saturation() -> TokenResult<()> {
        let (mut model, mut rule) = setup()?;
        let tokens: Vec<_> = (0..127).map(|i| (i + i / 3) % 8).collect();
        let seeds = vec![vec![0.025; 16]; 7];
        for scale in [0.0, 0.65, 1.0] {
            rule.scale = scale;
            // Stride one records the original runtime result after every tick.
            let dense = FastTape::record_strided(&mut model, rule, &tokens, Some(1))?;
            let tape = FastTape::record(&mut model, rule, &tokens)?;
            assert_eq!(dense.origin, tape.origin);
            assert!(!(tokens.len() * K).is_multiple_of(tape.stride));
            if scale == 1.0 {
                for clip in [-0.9, 0.9] {
                    assert!(dense.checkpoints.iter().any(|row| row.contains(&clip)));
                }
            }
            for (block, s) in tape.checkpoints.iter().enumerate() {
                let t = (block * tape.stride).min(tokens.len() * K);
                same_bits(s, &dense.checkpoints[t]);
                if t < tokens.len() * K {
                    let len = tape.stride.min(tokens.len() * K - t) - 1;
                    let mut interior = vec![vec![0.; s.len()]; len];
                    tape.replay_interior(&model, rule, block, &mut interior);
                    for (i, row) in interior.iter().enumerate() {
                        same_bits(row, &dense.checkpoints[t + i + 1]);
                    }
                }
            }
            same_gradients(
                &backward(&model, &dense, rule, &tokens, &seeds),
                &backward(&model, &tape, rule, &tokens, &seeds),
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "release profile of the Fast tape, run with --ignored --nocapture"]
    fn profile_fast_tape() -> TokenResult<()> {
        use std::time::Instant;
        let size = ModelSize {
            neurons: 128,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: 1040,
            vocabulary_size: 8,
        };
        let mut model = TokenModel::from_size_with_seed(size, 12201)?.into_model();
        let (_, rule) = setup()?;
        let tokens: Vec<_> = (0..512).map(|i| (i + i / 3) % 8).collect();
        let seeds = vec![vec![0.0078125; 128]; tokens.len()];
        let mut reference = None;
        for rep in 0..6 {
            for dense in [rep % 2 == 0, rep % 2 == 1] {
                let start = Instant::now();
                let tape = if dense {
                    FastTape::record_strided(&mut model, rule, &tokens, Some(1))?
                } else {
                    FastTape::record(&mut model, rule, &tokens)?
                };
                let forward = start.elapsed();
                let batch = backward(&model, &tape, rule, &tokens, &seeds);
                let elapsed = start.elapsed();
                if let Some(first) = &reference {
                    same_gradients(first, &batch);
                } else {
                    reference = Some(batch);
                }
                // Numeric payload live in backward only. Excludes Vec headers,
                // allocator overhead, model, batch, tokens and readout seeds.
                let edges = model.execution.edges();
                let (n, e) = (edges.rows(), edges.len());
                let traces = (tape.checkpoints.len() + tape.stride - 1) * e * size_of::<f32>();
                let indices = tape
                    .origin
                    .iter()
                    .map(|row| size_of_val(row.as_slice()))
                    .sum::<usize>();
                let adjoints = n * (2 * size_of::<f32>() + size_of::<(u32, f32)>());
                let state = indices + tape.outputs.len() * n * size_of::<f32>() + adjoints;
                let bytes = traces + state + (n + e) * size_of::<f32>();
                println!(
                    "rep={rep} dense={dense} n={n} e={e} indices={indices} traces={traces} adjoints={adjoints} bytes={bytes} forward={forward:?} total={elapsed:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn diagnostic_rescaling_matches_every_state_with_delayed_adjoint_contributions()
    -> TokenResult<()> {
        let (_, rule) = setup()?;
        let mut m = NeuralTokenModel::from_size(32, 8, 7, Default::default())?;
        m.initialize_slow_state(nerva::core::continuous::SlowState {
            retention: 0.93,
            input_gain: 0.1,
            coupling: 2.,
        })?;
        let tokens = [0, 5, 4, 0, 3, 7, 1];
        let tape = FastTape::record(&mut m.inner, rule, &tokens)?;
        assert!(tape.checkpoints.iter().flatten().any(|a| a.abs() > 1e-6));
        let capture = |factor: f32| {
            let last = tokens.len() * K;
            let seeds = [vec![0.75 * factor; 32]];
            let mut batch = Batch::new(m.execution().edges().len(), 0, 32);
            let mut unit = 1. / f64::from(factor);
            let mut values = Vec::new();
            let mut scales = Vec::new();
            let released = ReleaseAdjoints::new(32, tokens.len(), &seeds, K);
            tape.reverse::<true>(&m.inner, rule, &tokens, released, &mut batch, |tick, g| {
                let mut save = |v: &[f32]| values.extend(v.iter().map(|&x| f64::from(x) * unit));
                match g {
                    horizon::Gradient::Scale(k) => {
                        unit *= k;
                        scales.push(last - tick);
                    }
                    horizon::Gradient::Carried { trace, slow } => {
                        save(trace);
                        save(slow.unwrap());
                    }
                    horizon::Gradient::Activity(h) | horizon::Gradient::Current(h) => save(h),
                }
            });
            (values, scales)
        };
        let (baseline, unchanged) = capture(1.);
        let (large, scales) = capture((1_u64 << 60) as f32);
        assert!(unchanged.is_empty());
        assert!(scales.first().is_some_and(|&x| x > 0));
        assert_eq!(baseline, large);
        Ok(())
    }

    #[test]
    fn slow_cell_matches_direct_suffix_perturbations_with_local_writes() -> TokenResult<()> {
        use nerva::core::{continuous::SlowState, gated::UpdateGate};
        let (_, mut rule) = setup()?;
        // Keep subthreshold round-off outside the discrete detector.
        rule.threshold = 0.02;
        rule.release_fraction = 0.35;
        let tokens = vec![0, 4, 0, 1, 6];
        let mut seeds = vec![vec![0.; 32]; 2];
        seeds[0][0] = 0.7;
        seeds[1][11] = -0.3;
        let values = [0.85, 0.15, -0.6];
        for gated in [false, true] {
            let build = |[retention, input_gain, coupling]: [f32; 3]| -> TokenResult<_> {
                let mut m = NeuralTokenModel::from_size(32, 8, 7, Default::default())?;
                m.initialize_slow_state(SlowState {
                    retention,
                    input_gain,
                    coupling,
                })?;
                if gated {
                    m.initialize_update_gate(UpdateGate {
                        recurrent: -0.8,
                        input: 1.6,
                        bias: -0.3,
                    })?;
                }
                Ok(m)
            };
            assert!(build([-0.01, 0.1, 1.]).is_err());
            assert!(build([0.85, f32::NAN, 0.]).is_err());
            let mut model = build(values)?;
            let tape = FastTape::record(&mut model.inner, rule, &tokens)?;
            assert!(tape.checkpoints.iter().flatten().any(|a| a.abs() > 1e-6));
            let g = backward(&model.inner, &tape, rule, &tokens, &seeds);
            for (i, &analytic) in g.slow.iter().enumerate() {
                assert!(analytic.abs() > 1e-6);
                let mut result = None;
                for h in [1e-3, 5e-4, 2.5e-4, 1e-4, 5e-5, 2e-5, 1e-5] {
                    let loss = |sign: f32| -> TokenResult<_> {
                        let mut p = values;
                        p[i] += h * sign;
                        let mut m = build(p)?;
                        let run = FastTape::record(&mut m.inner, rule, &tokens)?;
                        if run.origin != tape.origin {
                            return Ok(None);
                        }
                        let value =
                            run.outputs[run.outputs.len() - 1 - m.ticks_per_token() as usize][0];
                        Ok(Some(
                            f64::from(value) * f64::from(0.7f32)
                                - f64::from(run.outputs.last().unwrap()[11]) * f64::from(0.3f32),
                        ))
                    };
                    if let (Some(a), Some(b)) = (loss(1f32)?, loss(-1f32)?) {
                        result = Some(((a - b) / (2. * f64::from(h))) as f32);
                        break;
                    }
                }
                let numeric =
                    result.unwrap_or_else(|| panic!("no unchanged release sequence {gated} {i}"));
                eprintln!("gate={gated} slow {i}: {analytic} vs {numeric}");
                assert!(
                    (numeric - analytic).abs() < 0.01 * analytic.abs() + 1e-5,
                    "gate={gated} slow {i}: {analytic} vs {numeric}"
                );
            }
            let mut extrema = Batch::new(
                model.execution().edges().len(),
                model.inner.host_parameters(),
                32,
            );
            for (g, want) in [(-50., 1.), (50., 0.)] {
                extrema.slow[0] = g;
                let params = model.inner.updated_continuous_params(
                    model.execution().continuous_params().unwrap(),
                    &extrema,
                    1.,
                )?;
                assert_eq!(params.slow.unwrap().retention, want);
            }
        }
        Ok(())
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
        model.use_phase_scheduler(PhaseScheduler::new(Default::default())?);
        assert!(model.train_activity_batch(rule, &inputs, &seeds).is_err());
        model.phase = None;
        model.set_synaptic_read_gate(Some(crate::SynapticReadGate::new([0.; 5])?));
        assert!(model.train_activity_batch(rule, &inputs, &seeds).is_err());
        assert_eq!(model.execution.state(), &state);
        assert_eq!(model.execution.synaptic_trace(), trace);
        assert_eq!(model.graph_optimizer.steps(), 0);
        Ok(())
    }
}
