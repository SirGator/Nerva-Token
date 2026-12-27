//! Persistent inference driven by a finite impulse response and a local clock.
use super::{IterativeExecution, NeuronId, SequenceModel, TokenModel, TokenResult, TokenStep};
use crate::SynapticWriteGate;
mod activity;
mod forecast;
pub use activity::ActivityTrace;
use activity::LocalWrites;
pub use forecast::ForecastMode;

/// Local plasticity on an independent clock. A period of one writes on every
/// transition, including silent ticks. Retention and damping apply per write.
#[derive(Clone, Copy, Debug)]
pub struct EventTrace {
    pub gate: SynapticWriteGate,
    pub period: u32,
    pub retention: f32,
    /// Scales the damped additive contribution before trace clipping.
    pub scale: f32,
}

type Drive = (NeuronId, f32);

enum Pending {
    Dense(Vec<Vec<Drive>>),
    // At most one new direct pulse per tick. The history and scratch row
    // are both bounded by the kernel length, independent of vocabulary.
    Direct {
        history: Vec<Option<Drive>>,
        row: Vec<Drive>,
    },
}

fn direct_pulse(
    history: &mut [Option<Drive>],
    row: &mut Vec<Drive>,
    slot: usize,
    kernel: &[f32],
    input: Option<Drive>,
) -> TokenResult<()> {
    let len = kernel.len();
    let at = |age| (slot + len - age) % len;
    // Only the new event's destination can overflow. Check the entire
    // remaining pulse, oldest contribution first, before committing it.
    if let Some((id, amplitude)) = input {
        for (lag, &gain) in kernel.iter().enumerate() {
            let mut sum = 0.;
            for age in (1..len - lag).rev() {
                if let Some((source, prior)) = history[at(age)]
                    && source == id
                {
                    sum += kernel[lag + age] * prior;
                }
            }
            if !(sum + gain * amplitude).is_finite() {
                return Err("event would overflow the pending drive".into());
            }
        }
    }
    history[slot] = input;
    row.clear();
    for age in (0..len).rev() {
        if let Some((id, amplitude)) = history[at(age)] {
            let value = kernel[age] * amplitude;
            if value != 0. {
                if let Some(existing) = row.iter_mut().find(|e| e.0 == id) {
                    existing.1 += value;
                } else {
                    row.push((id, value));
                }
            }
        }
    }
    Ok(())
}

/// One uninterrupted trajectory. Keep this object alive across input batches.
/// The pending stimulus, interval origin and phase belong to the stream.
/// Dropping it discards those, but retains graph state and time in the model.
pub struct EventStream<'a> {
    model: SequenceModel<'a>,
    lane: &'a mut IterativeExecution,
    trace: Option<EventTrace>,
    local: Option<LocalWrites>,
    kernel: Vec<f32>,
    // Scheduled amplitudes, never token IDs. Slots are reused after delivery.
    pending: Pending,
    slot: usize,
    origin: Vec<f32>,
    phase: u32,
    ticks: u64,
    old_read: bool,
}

impl TokenModel {
    /// Attach to the current persistent continuous graph without resetting it.
    /// Each input adds its drive at the current and subsequent ticks.
    /// The kernel is causal, finite and shared by all events. Its coefficients
    /// are nonnegative. The caller chooses their total area.
    pub fn event_stream(
        &mut self,
        kernel: &[f32],
        trace: Option<EventTrace>,
    ) -> TokenResult<EventStream<'_>> {
        let (model, lane) = self.sequence_parts();
        if lane.continuous_params().is_none() || !lane.config().persistent_state {
            return Err("event streams require persistent continuous cells".into());
        }
        if kernel.is_empty() || kernel.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("expected a finite nonnegative impulse response".into());
        }
        if let Some(t) = trace
            && (t.period == 0
                || !(0.0..=1.0).contains(&t.retention)
                || !(0.0..=1.0).contains(&t.scale))
        {
            return Err("invalid event trace cadence, retention or scale".into());
        }
        let pending = if model.is_direct() {
            Pending::Direct {
                history: vec![None; kernel.len()],
                row: Vec::with_capacity(kernel.len()),
            }
        } else {
            let row = model.input_ids.iter().map(|&id| (id, 0.0)).collect();
            Pending::Dense(vec![row; kernel.len()])
        };
        let origin = if trace.is_some() {
            lane.outputs().to_vec()
        } else {
            Vec::new()
        };
        let old_read = lane.synaptic_trace_read();
        if trace.is_some() {
            lane.set_synaptic_trace_read(true);
        }
        Ok(EventStream {
            model,
            lane,
            trace,
            local: None,
            kernel: kernel.to_vec(),
            pending,
            slot: 0,
            origin,
            phase: 0,
            ticks: 0,
            old_read,
        })
    }

    /// Begin a periodic stream partway through its first write interval.
    /// No time elapses and the initial reference is the current activity.
    pub fn event_stream_with_phase(
        &mut self,
        kernel: &[f32],
        trace: EventTrace,
        phase: u32,
    ) -> TokenResult<EventStream<'_>> {
        if phase >= trace.period {
            return Err("initial phase must be less than the write period".into());
        }
        let mut stream = self.event_stream(kernel, Some(trace))?;
        stream.phase = phase;
        Ok(stream)
    }

    /// Each source decides when to release its own outgoing edges. The local
    /// detector sees only its activity. Unreleased traces have no passive decay.
    pub fn activity_stream(
        &mut self,
        kernel: &[f32],
        rule: ActivityTrace,
    ) -> TokenResult<EventStream<'_>> {
        self.local_stream(kernel, rule, None)
    }

    /// Track a signed one-step motion prediction for each source. A source
    /// remembers the gain at its last qualifying peak until it releases.
    /// Keep this stream across input events to retain the forecast history.
    pub fn predictive_activity_stream(
        &mut self,
        kernel: &[f32],
        rule: ActivityTrace,
        mode: ForecastMode,
    ) -> TokenResult<EventStream<'_>> {
        if rule.delayed {
            return Err("predictive writes require immediate release".into());
        }
        self.local_stream(kernel, rule, Some(mode))
    }

    fn local_stream(
        &mut self,
        kernel: &[f32],
        rule: ActivityTrace,
        mode: Option<ForecastMode>,
    ) -> TokenResult<EventStream<'_>> {
        rule.validate()?;
        if !self.execution.write_depression().is_empty() {
            return Err("local timing cannot inherit active write depression".into());
        }
        let mut stream = self.event_stream(kernel, None)?;
        stream.origin = stream.lane.outputs().to_vec();
        stream.local = Some(LocalWrites::new(rule, stream.origin.len(), mode));
        stream.lane.set_synaptic_trace_read(true);
        Ok(stream)
    }
}

impl EventStream<'_> {
    /// Clear the transient synaptic trace and any associated write depression,
    /// as in [`TokenModel::clear_synaptic_trace`]. This diagnostic intervention
    /// leaves activity, time, pending inputs, detector and forecast history,
    /// and the trace read flag unchanged. Subsequent writes proceed normally.
    pub fn clear_synaptic_trace(&mut self) {
        self.lane.clear_synaptic_trace();
    }

    /// Unmirrored proposal at each source's last qualifying peak, initially
    /// 0.75. Includes sources not currently released. Only predictive streams
    /// maintain these diagnostics, including [`ForecastMode::Observe`].
    pub fn peak_write_gains(&self) -> Option<&[f32]> {
        self.local.as_ref()?.peak_gains()
    }

    /// Advance exactly one physical tick. None means no new impulse. Pending
    /// inputs, recurrent activity and the local write clock still advance.
    pub fn tick(&mut self, token: Option<usize>) -> TokenResult<()> {
        self.tick_observed(token, |_, _, _, _| {})
    }

    /// The observer receives edge index, previous trace, raw gated write and
    /// scaled additive change before clipping. It runs only on write ticks.
    pub fn tick_observed(
        &mut self,
        token: Option<usize>,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> TokenResult<()> {
        let len = self.kernel.len();
        match &mut self.pending {
            Pending::Direct { history, row } => {
                let input = token.map(|t| self.model.token_input(t)).transpose()?;
                direct_pulse(history, row, self.slot, &self.kernel, input.map(|v| v[0]))?;
                self.lane.tick_inference(row)?;
            }
            Pending::Dense(pending) => {
                if let Some(token) = token {
                    let input = self.model.token_input(token)?;
                    // Reject invalid events before adding any part of their pulse.
                    for (lag, &gain) in self.kernel.iter().enumerate() {
                        let row = &pending[(self.slot + lag) % len];
                        if row
                            .iter()
                            .zip(&input)
                            .any(|(out, x)| !(out.1 + gain * x.1).is_finite())
                        {
                            return Err("event would overflow the pending drive".into());
                        }
                    }
                    for (lag, &gain) in self.kernel.iter().enumerate() {
                        let row = &mut pending[(self.slot + lag) % len];
                        for (out, x) in row.iter_mut().zip(&input) {
                            out.1 += gain * x.1;
                        }
                    }
                }
                let row = &mut pending[self.slot];
                self.lane.tick_inference(row)?;
                for (_, amplitude) in row {
                    *amplitude = 0.0;
                }
            }
        }
        self.slot = (self.slot + 1) % len;
        self.ticks += 1;
        if let Some(local) = &mut self.local {
            local.advance(self.lane, &mut self.origin, observe)?;
        } else if let Some(t) = self.trace {
            self.phase += 1;
            if self.phase == t.period {
                self.lane.advance_gated_trace_observed(
                    &self.origin,
                    t.retention,
                    t.gate,
                    t.scale,
                    observe,
                )?;
                self.origin.copy_from_slice(self.lane.outputs());
                self.phase = 0;
            }
        }
        Ok(())
    }

    /// Project the present state. No steps or spikes are produced by reading.
    pub fn observe(&self) -> TokenResult<TokenStep> {
        self.model.project(self.lane.outputs(), 0, 0)
    }

    /// Return the normalized readout features of the current state without
    /// computing vocabulary logits. As with [Self::observe], time stands still.
    pub fn observe_features(&self) -> TokenResult<Vec<f32>> {
        let raw = self
            .model
            .gather_readout(std::iter::once(self.lane.outputs()));
        self.model.normalize_readout_rows(&raw)
    }

    /// Number of ticks since attaching, independent of the run controller.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Read-only access for diagnostics, including the simulation timestamp.
    pub fn execution(&self) -> &IterativeExecution {
        self.lane
    }

    /// Payload bytes of the extra pulse and write-clock buffers. Excludes
    /// vector headers, graph, weights, stack and temporary allocations.
    pub fn buffer_bytes(&self) -> usize {
        use std::mem::size_of_val;
        size_of_val(self.origin.as_slice())
            + size_of_val(self.kernel.as_slice())
            + self.local.as_ref().map_or(0, LocalWrites::buffer_bytes)
            + match &self.pending {
                Pending::Dense(pending) => pending
                    .iter()
                    .map(|row| size_of_val(row.as_slice()))
                    .sum::<usize>(),
                Pending::Direct { history, row } => {
                    size_of_val(history.as_slice()) + row.capacity() * std::mem::size_of::<Drive>()
                }
            }
    }
}

impl Drop for EventStream<'_> {
    fn drop(&mut self) {
        self.lane.set_synaptic_trace_read(self.old_read);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NeuralTokenConfig, NeuralTokenModel};

    #[test]
    fn direct_pulses_sum_before_delivery_and_reuse_bounded_storage() -> TokenResult<()> {
        let options = NeuralTokenConfig::default();
        let mut model = NeuralTokenModel::from_size(64, 8, 7, options)?;
        let mut reference = NeuralTokenModel::from_size(64, 8, 7, options)?;
        let kernel = [0.7, 0., 0.1, 0.2];
        let events = [
            Some(3),
            Some(3),
            None,
            Some(1),
            Some(1),
            Some(2),
            Some(1),
            None,
            None,
            None,
            None,
        ];
        let mut stream = model.inner.event_stream(&kernel, None)?;
        let bytes =
            kernel.len() * (size_of::<f32>() + size_of::<Option<Drive>>() + size_of::<Drive>());
        for (t, &event) in events.iter().enumerate() {
            let mut dense: Vec<_> = reference.input_ids().iter().map(|&id| (id, 0.)).collect();
            for lag in (0..=t.min(kernel.len() - 1)).rev() {
                if let Some(token) = events[t - lag] {
                    dense[token].1 += kernel[lag] * options.input_amplitude;
                }
            }
            reference.inner.execution.tick_inference(&dense)?;
            stream.tick(event)?;
            assert_eq!(stream.buffer_bytes(), bytes);
            assert_eq!(
                stream.execution().outputs(),
                reference.execution().outputs()
            );
            let step = stream.observe()?;
            assert_eq!(step.features, stream.observe_features()?);
            for (i, &row) in reference.inner.readout_rows.iter().enumerate() {
                assert_eq!(step.features[i], reference.execution().outputs()[row]);
                assert_eq!(step.logits[i], step.features[i] / options.temperature);
            }
        }
        Ok(())
    }

    #[test]
    fn direct_overflow_at_a_future_lag_rejects_the_whole_pulse() -> TokenResult<()> {
        let mut a = NeuralTokenModel::from_size(64, 8, 7, NeuralTokenConfig::default())?;
        let mut b = NeuralTokenModel::from_size(64, 8, 7, NeuralTokenConfig::default())?;
        let kernel = [0., 0.8 * f32::MAX, 0.8 * f32::MAX];
        let mut tested = a.inner.event_stream(&kernel, None)?;
        let mut control = b.inner.event_stream(&kernel, None)?;
        tested.tick(Some(3))?;
        control.tick(Some(3))?;
        assert!(tested.tick(Some(8)).is_err());
        assert!(tested.tick(Some(3)).is_err());
        assert_eq!(tested.ticks(), 1);
        for event in [Some(2), None, None, None] {
            tested.tick(event)?;
            control.tick(event)?;
            assert_eq!(tested.execution().state(), control.execution().state());
        }
        Ok(())
    }
}
