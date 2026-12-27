//! H83. Signed motion forecast for each source, independent of input timing.
use std::mem::size_of_val;

/// How the prediction made before a movement affects the next local write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForecastMode {
    /// Increase plasticity relative to neutral for unexpected directions.
    Predict,
    /// Control with reversed expectation, learned from the same signed data.
    Mirror,
    /// Estimate gains without changing any write. For paired diagnostics.
    Observe,
}

#[derive(Clone, Copy, Default)]
struct Motion {
    last: f64,
    cross: f64,
    energy: f64,
}

impl Motion {
    /// One-step weighted least squares through the origin. Use only old
    /// statistics for the prediction, then incorporate the new observation.
    fn sample(&mut self, movement: f32) -> f32 {
        const RETENTION: f64 = 15. / 16.;
        let prediction = self.last * (self.cross / (self.energy + 1e-10)).clamp(-1., 1.);
        let d = f64::from(movement);
        let contrast =
            ((d - prediction).abs() - (d + prediction).abs()) / (d.abs() + prediction.abs() + 1e-5);
        self.cross = RETENTION * self.cross + self.last * d;
        self.energy = RETENTION * self.energy + self.last * self.last;
        self.last = d;
        (0.75 + 0.25 * contrast) as f32
    }
}

#[derive(Clone)]
pub(super) struct Forecast {
    mode: ForecastMode,
    motion: Vec<Motion>,
    pub(super) gains: Vec<f32>,
    pub(super) scales: Vec<f32>,
}

impl Forecast {
    pub(super) fn new(mode: ForecastMode, rows: usize) -> Self {
        Self {
            mode,
            motion: vec![Motion::default(); rows],
            gains: vec![0.75; rows],
            scales: vec![0.; rows],
        }
    }

    pub(super) fn reset(&mut self) {
        self.motion.fill(Motion::default());
        self.gains.fill(0.75);
        self.scales.fill(0.);
    }

    pub(super) fn buffer_bytes(&self) -> usize {
        size_of_val(self.motion.as_slice())
            + size_of_val(self.gains.as_slice())
            + size_of_val(self.scales.as_slice())
    }

    pub(super) fn sample(&mut self, i: usize, movement: f32, maximum: bool, scale: f32) {
        let q = self.motion[i].sample(movement);
        // Use the last qualifying peak, not the quieter release step.
        if maximum {
            self.gains[i] = q;
            self.scales[i] = scale
                * match self.mode {
                    ForecastMode::Predict => q,
                    ForecastMode::Mirror => 1.5 - q,
                    ForecastMode::Observe => 1.,
                };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surprise_depends_on_direction_at_fixed_movement_and_on_past_only() {
        for sign in [1., -1.] {
            let mut m = Motion::default();
            assert_eq!(m.sample(0.1), 0.75);
            assert_eq!(m.sample(sign * 0.1), 0.75);
            // After one observed transition, the predicted next change is
            // positive for both a constant and an alternating trajectory.
            let mut opposite = m;
            let expected = m.sample(0.1);
            let surprise = opposite.sample(-0.1);
            assert!((0.5..0.501).contains(&expected));
            assert!((0.999..=1.).contains(&surprise));
            assert!((expected + surprise - 1.5).abs() < 1e-6);
        }
    }

    #[test]
    fn quiet_ticks_keep_the_peak_gain_and_still_train_the_forecast() {
        let mut f = Forecast::new(ForecastMode::Predict, 1);
        for d in [0.2, 0.2, -0.2] {
            f.sample(0, d, true, 0.5);
        }
        let peak = f.gains[0];
        assert!(peak > 0.99);
        f.sample(0, 0., false, 0.5);
        assert_eq!(f.gains[0], peak);
        assert_eq!(f.scales[0], 0.5 * peak);
        f.sample(0, -0.2, true, 0.5);
        assert_eq!(f.gains[0], 0.75);
    }
}
