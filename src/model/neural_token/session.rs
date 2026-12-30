//! One direct input pulse per token and an uninterrupted local write clock.
use super::*;
#[cfg(feature = "cuda")]
use nerva::compute::cuda::{CudaActivityStream, CudaActivityStreamConfig};

#[cfg(feature = "cuda")]
impl TokenStep {
    pub(in crate::model) fn direct_observation(features: Vec<f32>, temperature: f32) -> Self {
        Self {
            logits: features.iter().map(|x| x / temperature).collect(),
            features,
            steps: 0,
            spikes: 0,
        }
    }
}

enum DirectStream<'a> {
    Iterative(EventStream<'a>),
    #[cfg(feature = "cuda")]
    Resident {
        inputs: &'a [NeuronId],
        temperature: f32,
        state: CudaActivityStream<'a>,
    },
}

/// Persistent token session. Observation draws no ticks and writing the
/// selected token back reuses the same stream and local release history.
pub struct NeuralTokenSession<'a> {
    stream: DirectStream<'a>,
    period: u32,
}

/// A reusable, in-process branch point for counterfactual predictions.
/// It is tied to the originating session. An external sampling RNG must
/// be saved separately if the caller needs to reproduce sampled tokens.
pub struct NeuralTokenPoint(DirectPoint);

enum DirectPoint {
    Iterative(Box<EventPoint>),
    #[cfg(feature = "cuda")]
    Resident(nerva::compute::cuda::CudaActivityPoint),
}

impl NeuralTokenPoint {
    /// Extra array payload allocated on the device, if any.
    pub fn device_bytes(&self) -> Option<usize> {
        match &self.0 {
            DirectPoint::Iterative(_) => None,
            #[cfg(feature = "cuda")]
            DirectPoint::Resident(point) => Some(point.device_bytes()),
        }
    }
}

impl NeuralTokenModel {
    /// Attach to the current graph and keep this session for the entire prompt
    /// and continuation. The graph retains its state on drop.
    pub fn session(&mut self, rule: ActivityTrace) -> TokenResult<NeuralTokenSession<'_>> {
        Ok(NeuralTokenSession {
            period: self.ticks_per_token(),
            stream: DirectStream::Iterative(self.activity_stream(&[1.], rule)?),
        })
    }

    /// Start an independent sequence from rest on the GPU. The host supplies
    /// only the graph, ports and long-term parameters. Live state belongs to
    /// the device session and is discarded on drop.
    #[cfg(feature = "cuda")]
    pub fn cuda_session<'a>(
        &'a self,
        device: &'a CudaCompute,
        rule: ActivityTrace,
    ) -> TokenResult<NeuralTokenSession<'a>> {
        let state = device.activity_stream(
            self.execution(),
            CudaActivityStreamConfig {
                amplitude: self.input_amplitude(),
                observe: self.output_ids(),
                release: rule.validate()?,
                gate: rule.gate,
                write_scale: rule.scale,
            },
        )?;
        Ok(NeuralTokenSession {
            period: self.ticks_per_token(),
            stream: DirectStream::Resident {
                inputs: self.input_ids(),
                temperature: self.temperature(),
                state,
            },
        })
    }
}

impl NeuralTokenSession<'_> {
    /// Capture the current neural trajectory without a tick or a readout.
    /// The normal generation path never keeps these points automatically.
    pub fn point(&self) -> TokenResult<NeuralTokenPoint> {
        let point = match &self.stream {
            DirectStream::Iterative(s) => DirectPoint::Iterative(Box::new(s.point()?)),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => DirectPoint::Resident(state.point()?),
        };
        Ok(NeuralTokenPoint(point))
    }

    /// Restore one of this session's diagnostic branch points.
    pub fn restore_point(&mut self, point: &NeuralTokenPoint) -> TokenResult<()> {
        match (&mut self.stream, &point.0) {
            (DirectStream::Iterative(s), DirectPoint::Iterative(p)) => s.restore_point(p),
            #[cfg(feature = "cuda")]
            (DirectStream::Resident { state, .. }, DirectPoint::Resident(p)) => {
                Ok(state.restore_point(p)?)
            }
            #[cfg(feature = "cuda")]
            _ => Err("incompatible neural session backend".into()),
        }
    }

    /// Diagnostic substitution at the current tick. The mask follows
    /// `execution().neuron_ids()` exactly, including hidden and port cells.
    /// Keep presynaptic release state, pending pulses and synaptic traces
    /// of the running branch. Restore a common starting point for both
    /// branches in this session to align physical time as well as tokens.
    pub fn copy_cells_from(
        &mut self,
        donor: &NeuralTokenPoint,
        selected: &[bool],
    ) -> TokenResult<()> {
        match (&mut self.stream, &donor.0) {
            (DirectStream::Iterative(s), DirectPoint::Iterative(p)) => {
                let mut mixed = s.point()?;
                mixed.copy_cells_from(p, selected)?;
                s.restore_point(&mixed)
            }
            #[cfg(feature = "cuda")]
            (DirectStream::Resident { state, .. }, DirectPoint::Resident(p)) => {
                Ok(state.copy_cells_from(p, selected)?)
            }
            #[cfg(feature = "cuda")]
            _ => Err("incompatible neural session backend".into()),
        }
    }

    /// Deliver the entire pulse without downloading any logits. Use this
    /// for processing a prompt whose intermediate predictions are unused.
    pub fn advance_token(&mut self, token: usize) -> TokenResult<()> {
        self.advance(token, true)
    }

    /// Diagnostic ablation for one token. All physical ticks, local
    /// detections and release histories run normally. Existing synaptic
    /// traces continue to affect transmission but cannot be changed.
    pub fn advance_without_trace_writes(&mut self, token: usize) -> TokenResult<()> {
        self.advance(token, false)
    }

    fn advance(&mut self, token: usize, write: bool) -> TokenResult<()> {
        match &mut self.stream {
            DirectStream::Iterative(stream) => {
                for _ in 0..self.period {
                    if write {
                        stream.tick(Some(token))?;
                    } else {
                        stream.tick_without_trace_writes(token)?;
                    }
                }
            }
            #[cfg(feature = "cuda")]
            DirectStream::Resident { inputs, state, .. } => {
                let &id = inputs
                    .get(token)
                    .ok_or(nerva::ports::NeuronPortError::InvalidInputIndex(token))?;
                // This stream consumes one physical drive row per tick. The
                // iterative pulse kernel above spans the same drive rows.
                for _ in 0..self.period {
                    if write {
                        state.tick(Some(id))?;
                    } else {
                        state.tick_without_trace_writes(Some(id))?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn push_token(&mut self, token: usize) -> TokenResult<TokenStep> {
        self.advance_token(token)?;
        let mut step = self.observe()?;
        step.steps = self.period;
        Ok(step)
    }

    pub fn tick_without_input(&mut self) -> TokenResult<()> {
        match &mut self.stream {
            DirectStream::Iterative(stream) => stream.tick(None),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => Ok(state.tick(None)?),
        }
    }

    /// Start an independent prompt, preserving the uploaded graph.
    pub fn reset_sequence(&mut self) -> TokenResult<()> {
        match &mut self.stream {
            DirectStream::Iterative(stream) => stream.reset_sequence(),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => Ok(state.reset()?),
        }
    }

    /// Clear local synaptic traces for a controlled intervention, leaving
    /// activity, the release history and the current clock unchanged.
    pub fn clear_synaptic_trace(&mut self) -> TokenResult<()> {
        match &mut self.stream {
            DirectStream::Iterative(stream) => stream.clear_synaptic_trace(),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => state.clear_synaptic_trace()?,
        }
        Ok(())
    }

    /// Diagnostic intervention that preserves synaptic traces and elapsed
    /// time, clearing cellular activity and local release detector history.
    pub fn reset_activity_keep_trace(&mut self) -> TokenResult<()> {
        match &mut self.stream {
            DirectStream::Iterative(stream) => stream.reset_activity_keep_trace(),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => Ok(state.reset_activity_keep_trace()?),
        }
    }

    /// Diagnostic intervention between two aligned histories of the same
    /// graph. Exchange only transient edge gains. The caller supplies two
    /// identically parameterized sessions and controls their inputs. The
    /// runtime checks edge identities, clock alignment and backend.
    pub fn exchange_synaptic_traces(
        &mut self,
        other: &mut NeuralTokenSession<'_>,
    ) -> TokenResult<()> {
        if self.period != other.period || self.ticks() != other.ticks() {
            return Err("trace exchange requires aligned neural ticks".into());
        }
        match (&mut self.stream, &mut other.stream) {
            (DirectStream::Iterative(x), DirectStream::Iterative(y)) => {
                x.exchange_synaptic_traces(y)
            }
            #[cfg(feature = "cuda")]
            (DirectStream::Resident { state: x, .. }, DirectStream::Resident { state: y, .. }) => {
                Ok(x.exchange_synaptic_traces(y)?)
            }
            #[cfg(feature = "cuda")]
            _ => Err("trace exchange requires matching backends".into()),
        }
    }

    /// Fixed payload of the resident CUDA graph and transient buffers,
    /// excluding driver allocations and host memory.
    pub fn device_bytes(&self) -> Option<usize> {
        match &self.stream {
            DirectStream::Iterative(_) => None,
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => Some(state.device_bytes()),
        }
    }

    pub fn ticks(&self) -> u64 {
        match &self.stream {
            DirectStream::Iterative(stream) => stream.ticks(),
            #[cfg(feature = "cuda")]
            DirectStream::Resident { state, .. } => state.ticks(),
        }
    }

    pub fn observe(&self) -> TokenResult<TokenStep> {
        match &self.stream {
            DirectStream::Iterative(stream) => stream.observe(),
            #[cfg(feature = "cuda")]
            DirectStream::Resident {
                state, temperature, ..
            } => Ok(TokenStep::direct_observation(
                state.observe()?,
                *temperature,
            )),
        }
    }

    pub fn probabilities(&self) -> TokenResult<Vec<f32>> {
        let (mut probabilities, _, sum) = softmax_exponentials(&self.observe()?.logits);
        for probability in &mut probabilities {
            *probability /= sum;
        }
        Ok(probabilities)
    }

    /// Choose a token and apply it as the next input on the same trajectory.
    pub fn greedy_next(&mut self) -> TokenResult<usize> {
        let observed = self.observe()?;
        let token = observed
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .ok_or("missing output cells")?;
        self.advance_token(token)?;
        Ok(token)
    }
}
#[cfg(test)]
mod tests {
    use super::super::tests::rule;
    use super::*;

    fn trained() -> TokenResult<NeuralTokenModel> {
        let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        model.enable_trainable_cell_biases()?;
        model.set_trainable_cell_memory(|id| 0.45 + (id.get() % 3) as f32 * 0.2)?;
        for _ in 0..4 {
            model.train_activity_language(rule()?, &[vec![0, 4, 1, 3, 5], vec![5, 6, 4, 2, 0]])?;
        }
        model.reset_state()?;
        model.clear_synaptic_trace();
        Ok(model)
    }

    fn check_branch(session: &mut NeuralTokenSession<'_>) -> TokenResult<()> {
        for token in [2, 0, 1, 4, 7] {
            session.advance_token(token)?;
        }
        session.tick_without_input()?;
        let initial = session.observe()?;
        let point = session.point()?;
        assert_eq!(
            point.device_bytes().is_some(),
            session.device_bytes().is_some()
        );
        let mut expected = Vec::new();
        for pass in 0..3 {
            if pass != 0 {
                session.clear_synaptic_trace()?;
                session.reset_sequence()?;
                session.advance_token(3)?;
                session.restore_point(&point)?;
            }
            assert_eq!(session.ticks(), 21);
            assert_eq!(session.observe()?, initial);
            for (i, t) in [5, 1, 0, 2, 3, 5, 7, 0].into_iter().enumerate() {
                let step = session.push_token(t)?;
                if pass == 0 {
                    expected.push(step);
                } else {
                    assert_eq!(expected[i], step);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn point_restores_silent_ticks_delayed_releases_and_native_logits() -> TokenResult<()> {
        let mut a = trained()?;
        let mut b = trained()?;
        let mut other = b.session(rule()?)?;
        for delayed in [true, false] {
            let mut session = a.session(ActivityTrace { delayed, ..rule()? })?;
            session.reset_sequence()?;
            check_branch(&mut session)?;
            let before = other.observe()?;
            assert!(other.restore_point(&session.point()?).is_err());
            assert_eq!(before, other.observe()?);
            assert_eq!(other.ticks(), 0);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_point_restores_the_original_session_only() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let a = trained()?;
        let mut b = trained()?;
        let mut gpu = a.cuda_session(&device, rule()?)?;
        check_branch(&mut gpu)?;
        let mut cpu = b.session(rule()?)?;
        let before = gpu.observe()?;
        assert!(cpu.restore_point(&gpu.point()?).is_err());
        assert!(gpu.restore_point(&cpu.point()?).is_err());
        assert_eq!(gpu.observe()?, before);
        assert_eq!(cpu.ticks(), 0);
        Ok(())
    }

    fn cell_substitutions(s: &mut NeuralTokenSession<'_>) -> TokenResult<Vec<Vec<f32>>> {
        s.reset_sequence()?;
        let initial = s.point()?;
        for id in [5, 6, 4, 2, 0, 3, 5, 6, 2, 0] {
            s.advance_token(id)?;
        }
        let a = s.point()?;
        let x = s.observe()?;
        // Both branches must begin at one physical instant. A new
        // sequence clears responses but keeps CPU simulation time.
        s.restore_point(&initial)?;
        for id in [4, 4, 4, 2, 1, 0, 7, 4, 1, 3] {
            s.advance_token(id)?;
        }
        let b = s.point()?;
        let y = s.observe()?;
        assert_ne!(x, y);
        assert!(s.copy_cells_from(&initial, &[true; 64]).is_err());
        assert!(s.copy_cells_from(&a, &[true; 63]).is_err());
        assert_eq!(s.observe()?, y);

        let mut results = Vec::new();
        for mask in 0..16 {
            s.restore_point(&a)?;
            let selected: [bool; 64] = std::array::from_fn(|j| mask & (1 << (j % 4)) != 0);
            s.copy_cells_from(&b, &selected)?;
            assert_eq!(s.ticks(), 40);
            let current = s.observe()?;
            if mask == 0 {
                assert_eq!(current, x);
            }
            if mask == 15 {
                assert_eq!(current, y);
            }
            let mut probe = current.logits;
            for id in [1, 5, 3, 7, 5, 3, 6] {
                probe.extend(s.push_token(id)?.logits);
            }
            results.push(probe);
        }
        s.restore_point(&b)?;
        assert_eq!(s.observe()?, y);
        Ok(results)
    }

    #[test]
    fn cell_substitution_is_local_and_preserves_time() -> TokenResult<()> {
        let mut model = trained()?;
        cell_substitutions(&mut model.session(rule()?)?)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_cell_substitutions_match_cpu_continuations() -> TokenResult<()> {
        let mut model = trained()?;
        let device = CudaCompute::new(0)?;
        let gpu = cell_substitutions(&mut model.cuda_session(&device, rule()?)?)?;
        let cpu = cell_substitutions(&mut model.session(rule()?)?)?;
        for (x, y) in gpu.iter().flatten().zip(cpu.iter().flatten()) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        Ok(())
    }

    fn interventions(session: &mut NeuralTokenSession<'_>) -> TokenResult<Vec<Vec<f32>>> {
        let mut results = Vec::new();
        for (cells, traces) in [(false, false), (true, false), (false, true), (true, true)] {
            session.reset_sequence()?;
            for id in [5, 6, 4, 2, 0, 3, 5, 6, 2, 0] {
                session.advance_token(id)?;
            }
            if traces {
                let current = session.observe()?;
                session.clear_synaptic_trace()?;
                assert_eq!(current, session.observe()?);
            }
            if cells {
                session.reset_activity_keep_trace()?;
                assert_eq!(session.observe()?.features, vec![0.; 8]);
            }
            assert_eq!(session.ticks(), 40);
            for id in [5, 6, 4] {
                session.advance_token(id)?;
            }
            results.push(session.observe()?.logits);
        }
        session.reset_sequence()?;
        for id in [5, 6, 4] {
            session.advance_token(id)?;
        }
        assert_eq!(session.observe()?.logits, results[3]);
        assert_ne!(results[1], results[3]);
        assert_ne!(results[2], results[3]);
        assert_ne!(results[0], results[2]);
        Ok(results)
    }

    fn exchange(
        a: &mut NeuralTokenSession<'_>,
        b: &mut NeuralTokenSession<'_>,
    ) -> TokenResult<Vec<Vec<f32>>> {
        let mut results = Vec::new();
        for swaps in 0..=2 {
            a.reset_sequence()?;
            b.reset_sequence()?;
            for i in [5, 6, 4, 2, 0, 3, 5, 6, 2, 0] {
                a.advance_token(i)?;
                assert!(a.exchange_synaptic_traces(b).is_err());
                b.advance_token((i + 1) % 8)?;
            }
            let old = (a.observe()?, b.observe()?);
            for _ in 0..swaps {
                a.exchange_synaptic_traces(b)?;
                assert_eq!((a.ticks(), b.ticks()), (40, 40));
                assert_eq!((a.observe()?, b.observe()?), old);
            }
            let mut probe = vec![];
            for id in [5, 6, 4] {
                probe.extend(a.push_token(id)?.logits);
                probe.extend(b.push_token(id)?.logits);
            }
            results.push(probe);
        }
        assert_eq!(results[0], results[2]);
        assert_ne!(results[0], results[1]);
        Ok(results)
    }

    fn windows(s: &mut NeuralTokenSession<'_>) -> TokenResult<Vec<Vec<f32>>> {
        let mut results = Vec::new();
        for mask in 0..16 {
            s.reset_sequence()?;
            assert!(s.advance_without_trace_writes(8).is_err());
            assert_eq!(s.ticks(), 0);
            let mut observed = Vec::new();
            for (i, token) in [5, 6, 4, 2, 0, 3, 5, 6, 2, 0, 3, 7].into_iter().enumerate() {
                if mask & (1 << (i / 3)) == 0 {
                    s.advance_without_trace_writes(token)?;
                } else {
                    s.advance_token(token)?;
                }
                assert_eq!(s.ticks(), 4 * (i as u64 + 1));
                observed.extend(s.observe()?.logits);
            }
            results.push(observed);
        }
        Ok(results)
    }

    #[test]
    fn temporary_write_ablation_preserves_the_past_and_reproduces_zero_scale() -> TokenResult<()> {
        let mut model = trained()?;
        let results = windows(&mut model.session(rule()?)?)?;
        let off = ActivityTrace {
            scale: 0.,
            ..rule()?
        };
        let control = windows(&mut model.session(off)?)?;
        assert!(control.iter().all(|r| r == &results[0]));
        for i in 0..8 {
            assert_eq!(results[i][..72], results[i + 8][..72]);
        }
        assert_ne!(results[0], results[15]);
        assert_ne!(results[1][72..], results[0][72..]);
        assert_ne!(results[12][72..], results[0][72..]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_write_windows_match_cpu() -> TokenResult<()> {
        let mut model = trained()?;
        let device = CudaCompute::new(0)?;
        let gpu = windows(&mut model.cuda_session(&device, rule()?)?)?;
        let cpu = windows(&mut model.session(rule()?)?)?;
        for (x, y) in gpu.iter().flatten().zip(cpu.iter().flatten()) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        Ok(())
    }

    #[test]
    fn trace_exchange_changes_future_outputs_but_preserves_the_present() -> TokenResult<()> {
        let point = trained()?.inference_checkpoint()?;
        let mut a = NeuralTokenInference::from_checkpoint(&point)?;
        let mut b = NeuralTokenInference::from_checkpoint(&point)?;
        exchange(&mut a.session(rule()?)?, &mut b.session(rule()?)?)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_trace_exchange_matches_cpu_trajectory() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let point = trained()?.inference_checkpoint()?;
        let mut a = NeuralTokenInference::from_checkpoint(&point)?;
        let mut b = NeuralTokenInference::from_checkpoint(&point)?;
        let gpu = exchange(
            &mut a.cuda_session(&device, rule()?)?,
            &mut b.cuda_session(&device, rule()?)?,
        )?;
        let cpu = exchange(&mut a.session(rule()?)?, &mut b.session(rule()?)?)?;
        for (x, y) in gpu.iter().flatten().zip(cpu.iter().flatten()) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        Ok(())
    }

    #[test]
    fn state_interventions_are_selective_and_preserve_time() -> TokenResult<()> {
        let mut model = trained()?;
        interventions(&mut model.session(rule()?)?)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_state_interventions_match_iterative_sessions() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let mut model = trained()?;
        let gpu = interventions(&mut model.cuda_session(&device, rule()?)?)?;
        let cpu = interventions(&mut model.session(rule()?)?)?;
        for (a, b) in cpu.iter().flatten().zip(gpu.iter().flatten()) {
            assert!((a - b).abs() < 2e-5, "{a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn reset_replays_a_prompt_after_silence_and_generation() -> TokenResult<()> {
        let mut model = trained()?;
        let mut session = model.session(rule()?)?;
        assert_eq!(session.device_bytes(), None);
        let mut previous = vec![];
        for _ in 0..3 {
            assert_eq!(session.ticks(), 0);
            let mut rng = SplitMix64::new(700);
            let mut steps = vec![];
            for id in [5, 6, 4, 2, 7] {
                session.advance_token(id)?;
                steps.push(session.observe()?);
            }
            session.tick_without_input()?;
            for _ in 0..4 {
                session.sample_next(1., 0.9, &mut rng)?;
                steps.push(session.observe()?);
            }
            assert_eq!(session.ticks(), 37);
            if !previous.is_empty() {
                assert_eq!(previous, steps);
            }
            previous = steps;
            session.reset_sequence()?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn resident_cuda_direct_output_matches_host_and_training_recording() -> TokenResult<()> {
        use nerva::compute::cuda::CudaActivityInput;
        let device = CudaCompute::new(0)?;
        let mut model = trained()?;
        let frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let before = frozen.execution().outputs().to_vec();
        let rule = rule()?;
        let mut gpu = frozen.cuda_session(&device, rule)?;
        let amplitude = model.input_amplitude();
        let mut host = model.session(rule)?;
        let bytes = gpu.device_bytes().unwrap();
        let ids: Vec<_> = (0..128).map(|i| (i * 3 + i / 17) % 8).collect();
        let drives: Vec<_> = ids.iter().map(|&x| Some(frozen.input_ids()[x])).collect();
        let tape = device.record_activity(
            frozen.execution(),
            CudaActivityInput {
                periods: drives.len(),
                ticks_per_period: TICKS,
                drives: &drives,
                amplitude,
                observe: frozen.output_ids(),
                release: rule.validate()?,
                gate: rule.gate,
                write_scale: rule.scale,
            },
        )?;
        let mut max_error = 0f32;
        for (&id, observed) in ids.iter().zip(tape.observations().chunks_exact(8)) {
            let prediction = gpu.push_token(id)?;
            assert_eq!(prediction.features, observed);
            assert_eq!(prediction.steps, TICKS as u32);
            let expected = host.push_token(id)?;
            for (&x, y) in prediction.logits.iter().zip(expected.logits) {
                max_error = max_error.max((x - y).abs());
            }
        }
        assert!(max_error < 2e-5, "{max_error}");
        eprintln!("128 direct pulses, {bytes} device bytes, max CPU logit error {max_error:.9}");
        let last = gpu.observe()?;
        assert!(gpu.advance_token(8).is_err());
        assert_eq!(gpu.observe()?, last);
        assert_eq!(gpu.ticks(), 512);
        assert!((gpu.probabilities()?.iter().sum::<f32>() - 1.).abs() < 1e-6);
        for _ in 0..5 {
            host.tick_without_input()?;
            gpu.tick_without_input()?;
        }
        let mut rng = SplitMix64::new(700);
        let mut replay = rng.clone();
        assert_eq!(host.greedy_next()?, gpu.greedy_next()?);
        for _ in 0..8 {
            assert_eq!(
                host.sample_next(1., 0.9, &mut rng)?,
                gpu.sample_next(1., 0.9, &mut replay)?
            );
        }
        assert_eq!(gpu.ticks(), host.ticks());
        gpu.reset_sequence()?;
        assert_eq!(gpu.ticks(), 0);
        assert_eq!(gpu.observe()?.features, vec![0.; 8]);
        for id in ids {
            gpu.advance_token(id)?;
        }
        assert_eq!(gpu.observe()?, last);
        assert_eq!(gpu.device_bytes(), Some(bytes));
        assert_eq!(before, frozen.execution().outputs());
        Ok(())
    }
}
