//! H82. Compare periodic and local writing under the same neuron clock.
use super::{Arm, Config, EventStream, EventTrace, Lane, TokenModel, TokenResult};
use nerva_token::{ActivityTrace, ForecastMode, SynapticWriteGate, TransmissionDynamics};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    End,
    Half,
    Local,
    Late,
    Fast,
    Predict,
    Mirror,
    Observe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Condition {
    pub(super) overlap: bool,
    pub(super) inhibition: bool,
    pub(super) mode: Mode,
}

impl Condition {
    pub(super) fn cell(index: usize) -> TokenResult<Self> {
        use Mode::*;
        let mode = match index {
            0..=7 if index.is_multiple_of(2) => End,
            0..=7 => Local,
            8 => Half,
            9 => Late,
            10 => Fast,
            _ => return Err("H82 cell must be in 0..=10".into()),
        };
        Ok(Self {
            mode,
            overlap: (4..8).contains(&index),
            inhibition: matches!(index, 2 | 3 | 6 | 7),
        })
    }

    pub(super) fn drive(self) -> Arm {
        if self.overlap { Arm::E } else { Arm::B }
    }

    pub(super) fn stream<'a>(
        self,
        model: &'a mut TokenModel,
        cfg: Config,
        kernel: &[f32],
    ) -> TokenResult<EventStream<'a>> {
        if model.config().steps != 4 {
            return Err("H82 expects four ticks per event".into());
        }
        match self.mode {
            Mode::End | Mode::Half => {
                let rule = EventTrace {
                    gate: cfg.gate,
                    retention: 1.,
                    scale: cfg.scale,
                    period: 4,
                };
                let offset = if self.mode == Mode::Half { 2 } else { 0 };
                model.event_stream_with_phase(kernel, rule, offset)
            }
            mode => {
                let rule = ActivityTrace {
                    gate: cfg.gate,
                    scale: cfg.scale,
                    delayed: self.mode == Mode::Late,
                    peak_retention: if matches!(mode, Mode::Local | Mode::Late) {
                        0.875
                    } else {
                        0.5
                    },
                    threshold: 1e-5,
                    release_fraction: 0.5,
                };
                let forecast = match mode {
                    Mode::Predict => ForecastMode::Predict,
                    Mode::Mirror => ForecastMode::Mirror,
                    Mode::Observe => ForecastMode::Observe,
                    _ => return model.activity_stream(kernel, rule),
                };
                model.predictive_activity_stream(kernel, rule, forecast)
            }
        }
    }

    // Only the two unlabeled calibration groups determine the gain. The
    // baseline is always evaluated without additional inhibition.
    pub(super) fn calibrate(
        self,
        model: &mut TokenModel,
        gate: SynapticWriteGate,
        windows: &[Vec<Vec<usize>>; 2],
    ) -> TokenResult<Config> {
        let baseline = Self::cell(0)?;
        let mut cfg = Config {
            arm: Arm::Timing(baseline),
            gate,
            scale: 0.5,
            threshold: 0.,
        };
        model.set_transmission_dynamics(None)?;
        if self == baseline {
            return Ok(cfg);
        }
        let target = measure(model, cfg, windows)?;
        if self.inhibition {
            model.set_transmission_dynamics(Some(TransmissionDynamics::new([0.5, 0., 0., 0.])?))?;
        }
        cfg.arm = Arm::Timing(self);
        for _ in 0..6 {
            let actual = measure(model, cfg, windows)?;
            let ratio = 0.5 * (actual[0] / target[0] + actual[1] / target[1]);
            if !ratio.is_finite() || ratio <= 0. {
                return Err("missing or nonfinite calibration exposure".into());
            }
            cfg.scale = (f64::from(cfg.scale) / ratio).min(1.) as f32;
        }
        Ok(cfg)
    }
}

fn measure(
    model: &mut TokenModel,
    cfg: Config,
    groups: &[Vec<Vec<usize>>; 2],
) -> TokenResult<[f64; 2]> {
    let mut totals = [0.; 2];
    for (group, sum) in groups.iter().zip(&mut totals) {
        for inputs in group {
            let mut lane = Lane::new(model, cfg)?;
            for &token in inputs {
                *sum += lane.event(token)?.write;
            }
        }
    }
    Ok(totals)
}

#[test]
fn unique_design_cells_have_matched_stimulus_area() -> TokenResult<()> {
    let mut seen = Vec::new();
    for i in 0..11 {
        let c = Condition::cell(i)?;
        assert!(!seen.contains(&c));
        assert_eq!(c.drive().kernel(4).iter().sum::<f32>(), 4.);
        seen.push(c);
    }
    assert!(Condition::cell(11).is_err());
    Ok(())
}
