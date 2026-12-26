//! H82. Locally timed writes after a change in a source's activity subsides.
use super::forecast::{Forecast, ForecastMode};
use super::{IterativeExecution, SynapticWriteGate, TokenResult};
use crate::WriteDamping;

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
    pub(super) fn validate(self) -> TokenResult<()> {
        if self.gate.damping() != WriteDamping::Off
            || !(0.0..=1.0).contains(&self.scale)
            || !(self.peak_retention > 0. && self.peak_retention <= 1.)
            || !self.threshold.is_finite()
            || self.threshold <= 0.
            || !(self.release_fraction > 0. && self.release_fraction < 1.)
        {
            return Err("invalid source-local activity trace configuration".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Detector {
    peak: f32,
    armed: bool,
    pending: bool,
}

impl Detector {
    fn sample(&mut self, movement: f32, rule: &ActivityTrace) -> (bool, bool) {
        self.peak = movement.max(self.peak * rule.peak_retention);
        let release = self.armed && movement <= rule.release_fraction * self.peak;
        let maximum = !release && movement > rule.threshold && movement == self.peak;
        if release {
            self.armed = false;
        } else if maximum {
            self.armed = true;
        }
        let selected = if rule.delayed {
            std::mem::replace(&mut self.pending, release)
        } else {
            release
        };
        (selected, maximum)
    }
}

pub(super) struct LocalWrites {
    rule: ActivityTrace,
    detectors: Vec<Detector>,
    selected: Vec<bool>,
    forecast: Option<Forecast>,
}

impl LocalWrites {
    pub(super) fn new(rule: ActivityTrace, rows: usize, mode: Option<ForecastMode>) -> Self {
        Self {
            rule,
            detectors: vec![Detector::default(); rows],
            selected: vec![false; rows],
            forecast: mode.map(|m| Forecast::new(m, rows)),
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
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> TokenResult<()> {
        let previous = lane.state().previous_outputs();
        let current = lane.outputs();
        for (i, d) in self.detectors.iter_mut().enumerate() {
            let movement = current[i] - previous[i];
            let (selected, maximum) = d.sample(movement.abs(), &self.rule);
            self.selected[i] = selected;
            if let Some(f) = &mut self.forecast {
                f.sample(i, movement, maximum, self.rule.scale);
            }
        }
        if self.selected.contains(&true) {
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
            for (i, selected) in self.selected.iter().enumerate() {
                if *selected {
                    origin[i] = lane.outputs()[i];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(delayed: bool) -> ActivityTrace {
        ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.]).unwrap(),
            peak_retention: 0.875,
            threshold: 0.001,
            release_fraction: 0.5,
            scale: 0.5,
            delayed,
        }
    }

    #[test]
    fn quiet_is_not_a_clock_and_sustained_movement_does_not_repeat_writes() {
        for delayed in [false, true] {
            let rule = rule(delayed);
            let mut d = Detector::default();
            for x in [0., 0., 0.001, 0., 0.9, 0.9, 0.8] {
                assert!(!d.sample(x, &rule).0);
            }
            assert_eq!(d.sample(0., &rule).0, !delayed);
            assert_eq!(d.sample(0., &rule).0, delayed);
            for _ in 0..100 {
                assert!(!d.sample(0., &rule).0);
            }
        }
    }

    #[test]
    fn peak_can_prevent_rearming_on_a_small_fluctuation() {
        let mut d = Detector::default();
        let hits = [1., 0.25, 0.05, 0., 1., 0.].map(|x| d.sample(x, &rule(false)).0);
        assert_eq!(hits, [false, true, false, false, false, true]);
    }
}
