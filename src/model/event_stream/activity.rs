//! H82. Locally timed writes after a change in a source's activity subsides.
use super::forecast::{Forecast, ForecastMode};
use super::{IterativeExecution, SynapticWriteGate, TokenResult};
use crate::WriteDamping;
use nerva::learning::{ActivityReleaseConfig, ActivityReleaseDetector};

/// Shared parameters for independent source detectors. Dynamics are evaluated
/// after each tick, even when no new input has arrived. Damping must be off.
#[derive(Clone, Copy, Debug)]
pub struct ActivityTrace {
    /// Local strength of the write at each released synapse.
    pub gate: SynapticWriteGate,
    /// Multiplier in [0, 1] applied before clipping.
    pub scale: f32,
    /// Decay of the peak absolute change per tick, in (0, 1].
    pub peak_retention: f32,
    /// Strictly positive minimum change for becoming ready to write.
    pub threshold: f32,
    /// Release when the change falls to this fraction of the peak, in (0, 1).
    pub release_fraction: f32,
    /// Diagnostic control. Apply the decision one tick later, using activity
    /// at execution time. For immediate, activity-driven writing use false.
    pub delayed: bool,
}

impl ActivityTrace {
    pub(in crate::model) fn validate(self) -> TokenResult<ActivityReleaseConfig> {
        if self.gate.damping() != WriteDamping::Off || !(0.0..=1.0).contains(&self.scale) {
            return Err("invalid source-local activity trace configuration".into());
        }
        Ok(ActivityReleaseConfig::new(
            self.peak_retention,
            self.threshold,
            self.release_fraction,
            self.delayed,
        )?)
    }
}

#[derive(Clone)]
pub(super) struct LocalWrites {
    rule: ActivityTrace,
    release: ActivityReleaseConfig,
    detectors: Vec<ActivityReleaseDetector>,
    selected: Vec<bool>,
    forecast: Option<Forecast>,
}

impl LocalWrites {
    pub(super) fn new(
        rule: ActivityTrace,
        release: ActivityReleaseConfig,
        rows: usize,
        mode: Option<ForecastMode>,
    ) -> Self {
        Self {
            rule,
            release,
            detectors: vec![ActivityReleaseDetector::default(); rows],
            selected: vec![false; rows],
            forecast: mode.map(|m| Forecast::new(m, rows)),
        }
    }

    pub(super) fn reset(&mut self) {
        self.detectors.fill(ActivityReleaseDetector::default());
        self.selected.fill(false);
        if let Some(forecast) = &mut self.forecast {
            forecast.reset();
        }
    }

    pub(super) fn peak_gains(&self) -> Option<&[f32]> {
        self.forecast.as_ref().map(|f| f.gains.as_slice())
    }

    pub(super) fn buffer_bytes(&self) -> usize {
        use std::mem::size_of_val;
        size_of_val(self.detectors.as_slice())
            + size_of_val(self.selected.as_slice())
            + self.forecast.as_ref().map_or(0, Forecast::buffer_bytes)
    }

    pub(super) fn advance(
        &mut self,
        lane: &mut IterativeExecution,
        origin: &mut [f32],
        write: bool,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> TokenResult<()> {
        let previous = lane.state().previous_outputs();
        let current = lane.outputs();
        for (i, d) in self.detectors.iter_mut().enumerate() {
            let movement = current[i] - previous[i];
            let sample = d.sample(movement.abs(), self.release);
            self.selected[i] = sample.released;
            if let Some(f) = &mut self.forecast {
                f.sample(i, movement, sample.at_peak, self.rule.scale);
            }
        }
        if self.selected.contains(&true) {
            if write {
                if let Some(f) = &self.forecast {
                    lane.advance_modulated_sources_observed(
                        origin,
                        &self.selected,
                        self.rule.gate,
                        &f.scales,
                        observe,
                    )?;
                } else {
                    lane.advance_gated_sources_observed(
                        origin,
                        &self.selected,
                        self.rule.gate,
                        self.rule.scale,
                        observe,
                    )?;
                }
            }
            for (i, selected) in self.selected.iter().enumerate() {
                if *selected {
                    origin[i] = lane.outputs()[i];
                }
            }
        }
        Ok(())
    }
}
