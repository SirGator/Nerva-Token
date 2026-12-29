//! Persistent inference driven by a finite impulse response and a local clock.
use super::{IterativeExecution, SequenceModel, TokenModel, TokenResult, TokenStep};
use crate::SynapticWriteGate;
mod activity;
mod forecast;
pub use activity::ActivityTrace;
use activity::LocalWrites;
pub use forecast::ForecastMode;
use nerva::ports::{NeuronDrive, SparseNeuronPulse};
use nerva::runtime::iterative::ContinuousTickPoint;
use std::sync::Arc;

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

#[derive(Clone)]
enum Pending {
    Dense {
        rows: Vec<Vec<NeuronDrive>>,
        kernel: Vec<f32>,
        slot: usize,
    },
    Direct(SparseNeuronPulse),
}

/// One uninterrupted trajectory. Keep this object alive across input batches.
/// The pending stimulus, interval origin and phase belong to the stream.
/// Dropping it discards those, but retains graph state and time in the model.
pub struct EventStream<'a> {
    owner: Arc<()>,
    model: SequenceModel<'a>,
    lane: &'a mut IterativeExecution,
    trace: Option<EventTrace>,
    local: Option<LocalWrites>,
    // Scheduled amplitudes, never token IDs. Slots are reused after delivery.
    pending: Pending,
    origin: Vec<f32>,
    phase: u32,
    ticks: u64,
    old_read: bool,
}

/// A diagnostic checkpoint within one live stream. Includes impulses still
/// in flight and release history. No token sequence or model copy is stored.
pub struct EventPoint {
    owner: Arc<()>,
    lane: ContinuousTickPoint,
    pending: Pending,
    local: Option<LocalWrites>,
    origin: Vec<f32>,
    phase: u32,
    ticks: u64,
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
        if let Some(t) = trace
            && (t.period == 0
                || !(0.0..=1.0).contains(&t.retention)
                || !(0.0..=1.0).contains(&t.scale))
        {
            return Err("invalid event trace cadence, retention or scale".into());
        }
        let pending = if model.is_direct() {
            Pending::Direct(SparseNeuronPulse::new(kernel)?)
        } else {
            if kernel.is_empty() || kernel.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err("expected a finite nonnegative impulse response".into());
            }
            let row = model.input_ids.iter().map(|&id| (id, 0.0)).collect();
            Pending::Dense {
                rows: vec![row; kernel.len()],
                kernel: kernel.to_vec(),
                slot: 0,
            }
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
            owner: Arc::new(()),
            model,
            lane,
            trace,
            local: None,
            pending,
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
        let release = rule.validate()?;
        if !self.execution.write_depression().is_empty() {
            return Err("local timing cannot inherit active write depression".into());
        }
        let mut stream = self.event_stream(kernel, None)?;
        stream.origin = stream.lane.outputs().to_vec();
        stream.local = Some(LocalWrites::new(rule, release, stream.origin.len(), mode));
        stream.lane.set_synaptic_trace_read(true);
        Ok(stream)
    }
}

impl EventStream<'_> {
    /// Mark a branch boundary at the current physical tick. This is
    /// optional and allocates only when explicitly requested.
    pub fn point(&self) -> TokenResult<EventPoint> {
        Ok(EventPoint {
            owner: Arc::clone(&self.owner),
            lane: self.lane.continuous_tick_point()?,
            pending: self.pending.clone(),
            local: self.local.clone(),
            origin: self.origin.clone(),
            phase: self.phase,
            ticks: self.ticks,
        })
    }

    /// Rewind this stream to its own branch point. The immutable input
    /// mapping, gate configuration and output ports stay in the stream.
    pub fn restore_point(&mut self, point: &EventPoint) -> TokenResult<()> {
        if !Arc::ptr_eq(&self.owner, &point.owner) {
            return Err("event point belongs to another stream".into());
        }
        self.lane.restore_continuous_tick_point(&point.lane)?;
        self.pending.clone_from(&point.pending);
        self.local.clone_from(&point.local);
        self.origin.clone_from(&point.origin);
        self.phase = point.phase;
        self.ticks = point.ticks;
        Ok(())
    }

    /// Restart at rest between independent sequences. This clears pending
    /// drive, local clocks, forecasts, recurrent activity and traces. Periodic
    /// writes start at phase zero. The physical clock remains monotone.
    pub fn reset_sequence(&mut self) -> TokenResult<()> {
        self.reset_activity_keep_trace()?;
        self.lane.clear_synaptic_trace();
        self.phase = 0;
        self.ticks = 0;
        Ok(())
    }

    /// Diagnostic intervention at the present time. Reset cell activity,
    /// pending impulses and local release histories while preserving the
    /// short-term synaptic trace, its read flag and the periodic clock.
    pub fn reset_activity_keep_trace(&mut self) -> TokenResult<()> {
        self.lane.reset()?;
        match &mut self.pending {
            Pending::Direct(pulse) => pulse.reset(),
            Pending::Dense { rows, slot, .. } => {
                for (_, drive) in rows.iter_mut().flatten() {
                    *drive = 0.;
                }
                *slot = 0;
            }
        }
        if let Some(local) = &mut self.local {
            local.reset();
        }
        if !self.origin.is_empty() {
            self.origin.copy_from_slice(self.lane.outputs());
        }
        Ok(())
    }

    /// Clear the transient synaptic trace and any associated write depression,
    /// as in [`TokenModel::clear_synaptic_trace`]. This diagnostic intervention
    /// leaves activity, time, pending inputs, detector and forecast history,
    /// and the trace read flag unchanged. Subsequent writes proceed normally.
    pub fn clear_synaptic_trace(&mut self) {
        self.lane.clear_synaptic_trace();
    }

    /// Control the contribution of the stored trace during a diagnostic
    /// stream. Local writes continue on their usual clock. Dropping the
    /// stream restores the read flag used before it was attached.
    pub fn set_synaptic_trace_read(&mut self, enabled: bool) {
        self.lane.set_synaptic_trace_read(enabled);
    }

    pub(super) fn exchange_synaptic_traces(
        &mut self,
        other: &mut EventStream<'_>,
    ) -> TokenResult<()> {
        self.lane.exchange_synaptic_traces(other.lane)?;
        Ok(())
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
        self.tick_recording(token, true, None, observe)
    }

    pub(super) fn tick_without_trace_writes(&mut self, token: usize) -> TokenResult<()> {
        if self.local.is_none() {
            return Err("diagnostic requires an activity-driven stream".into());
        }
        self.tick_recording(Some(token), false, None, |_, _, _, _| {})
    }

    /// Training may record the aggregated currents for gated-cell replay.
    /// No history is attached to the ongoing stream.
    pub(super) fn tick_recording(
        &mut self,
        token: Option<usize>,
        write: bool,
        currents: Option<&mut Vec<Vec<f32>>>,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> TokenResult<()> {
        self.step_with_drive(token, write, currents, observe, &[])
    }

    /// A silent CPU tick with a known external current on selected cells.
    /// This probes a single transition. Receptor impulses already in flight
    /// keep their normal timing, so the extra drives must be on other cells.
    pub fn tick_with_probe(&mut self, drives: &[NeuronDrive]) -> TokenResult<()> {
        if !matches!(self.pending, Pending::Direct(_))
            || drives.iter().enumerate().any(|(i, &(id, x))| {
                !x.is_finite()
                    || self.model.input_ids.contains(&id)
                    || self.lane.edges().row_of(id).is_none()
                    || drives[..i].iter().any(|d| d.0 == id)
            })
        {
            return Err("expected distinct finite probes outside the direct input ports".into());
        }
        self.step_with_drive(None, true, None, |_, _, _, _| {}, drives)
    }

    fn step_with_drive(
        &mut self,
        token: Option<usize>,
        write: bool,
        currents: Option<&mut Vec<Vec<f32>>>,
        observe: impl FnMut(usize, f32, f32, f32),
        drives: &[NeuronDrive],
    ) -> TokenResult<()> {
        let advance = |lane: &mut IterativeExecution, row: &[NeuronDrive]| -> TokenResult<()> {
            if let Some(tape) = currents {
                tape.push(lane.tick_with_currents(row)?);
            } else {
                lane.tick_inference(row)?;
            }
            Ok(())
        };
        match &mut self.pending {
            Pending::Direct(pulse) => {
                let input = token
                    .map(|t| self.model.direct_token_drive(t))
                    .transpose()?;
                pulse.try_tick(input, |row| {
                    if drives.is_empty() {
                        advance(self.lane, row)
                    } else {
                        advance(self.lane, &[row, drives].concat())
                    }
                })?;
            }
            Pending::Dense { rows, kernel, slot } => {
                let len = kernel.len();
                if let Some(token) = token {
                    let input = self.model.token_input(token)?;
                    // Reject invalid events before adding any part of their pulse.
                    for (lag, &gain) in kernel.iter().enumerate() {
                        let row = &rows[(*slot + lag) % len];
                        if row
                            .iter()
                            .zip(&input)
                            .any(|(out, x)| !(out.1 + gain * x.1).is_finite())
                        {
                            return Err("event would overflow the pending drive".into());
                        }
                    }
                    for (lag, &gain) in kernel.iter().enumerate() {
                        let row = &mut rows[(*slot + lag) % len];
                        for (out, x) in row.iter_mut().zip(&input) {
                            out.1 += gain * x.1;
                        }
                    }
                }
                let row = &mut rows[*slot];
                advance(self.lane, row)?;
                for (_, amplitude) in row {
                    *amplitude = 0.0;
                }
                *slot = (*slot + 1) % len;
            }
        }
        self.ticks += 1;
        if let Some(local) = &mut self.local {
            local.advance(self.lane, &mut self.origin, write, observe)?;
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
        self.model.readout_features(self.lane.outputs())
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
            + self.local.as_ref().map_or(0, LocalWrites::buffer_bytes)
            + match &self.pending {
                Pending::Dense { rows, kernel, .. } => {
                    size_of_val(kernel.as_slice())
                        + rows
                            .iter()
                            .map(|row| size_of_val(row.as_slice()))
                            .sum::<usize>()
                }
                Pending::Direct(pulse) => pulse.buffer_bytes(),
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
    fn points_include_unfinished_pulses_periodic_phase_and_forecast_state() -> TokenResult<()> {
        for predictive in [false, true] {
            let mut m = NeuralTokenModel::from_size(64, 8, 7, NeuralTokenConfig::default())?;
            let rule = ActivityTrace {
                gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
                scale: 0.65,
                peak_retention: 0.5,
                release_fraction: 0.5,
                delayed: false,
                threshold: 1e-5,
            };
            let kernel = [0.7, 0.1, 0.2];
            let mut stream = if predictive {
                m.inner
                    .predictive_activity_stream(&kernel, rule, ForecastMode::Predict)?
            } else {
                m.inner.event_stream_with_phase(
                    &kernel,
                    EventTrace {
                        gate: rule.gate,
                        period: 5,
                        retention: 0.95,
                        scale: rule.scale,
                    },
                    3,
                )?
            };
            for i in 0..16 {
                stream.tick(Some(i % 5))?;
            }
            let point = stream.point()?;
            let start = stream.execution().state().clone();
            let bytes = stream.buffer_bytes();
            let mut expected = vec![];
            for pass in 0..3 {
                if pass != 0 {
                    stream.reset_sequence()?;
                    stream.tick(Some(7))?;
                    stream.restore_point(&point)?;
                }
                assert_eq!(stream.ticks(), 16);
                assert_eq!(stream.execution().state(), &start);
                assert_eq!(stream.buffer_bytes(), bytes);
                for i in 0..30 {
                    stream.tick((i % 3 == 2).then_some(i % 8))?;
                    let record = (
                        stream.execution().state().clone(),
                        stream.execution().synaptic_trace().to_vec(),
                        stream.peak_write_gains().map(<[f32]>::to_vec),
                    );
                    if pass == 0 {
                        expected.push(record);
                    } else {
                        assert_eq!(record, expected[i]);
                    }
                }
            }
            assert!(expected.iter().any(|r| r.1.iter().any(|x| *x != 0.)));
        }
        Ok(())
    }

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
        let bytes = kernel.len()
            * (size_of::<f32>() + size_of::<Option<NeuronDrive>>() + size_of::<NeuronDrive>());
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
