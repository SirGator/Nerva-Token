//! H75–H81. One event clock for the recall, trajectory and text controls.
#[cfg(feature = "checkpoint")]
#[path = "trajectory/books.rs"]
mod books;
#[path = "trajectory/recall.rs"]
mod recall;
#[path = "trajectory/timing.rs"]
mod timing;

use nerva::runtime::iterative::{HaltingMode, IterativeExecution};
use nerva_token::{EventStream, EventTrace, SynapticWriteGate, TokenModel, TokenResult};

const RETENTION: f32 = 0.9995;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    A,
    B,
    C,
    D,
    E,
    F,
    Timing(timing::Condition),
}

impl Arm {
    const ALL: [Self; 6] = [Self::A, Self::B, Self::C, Self::D, Self::E, Self::F];

    fn kernel(self, k: usize) -> Vec<f32> {
        match self {
            Self::Timing(condition) => condition.drive().kernel(k),
            Self::D => vec![k as f32 / k.div_ceil(2) as f32; k.div_ceil(2)],
            Self::E => {
                let mut pulse = vec![0.5; k + k / 2];
                pulse[k / 2..k].fill(1.0);
                pulse
            }
            _ => vec![1.0; k],
        }
    }
}

#[derive(Clone, Copy)]
struct Config {
    arm: Arm,
    gate: SynapticWriteGate,
    scale: f32,
    threshold: f32,
}

// A lane is unique on the stack. Avoid an extra heap allocation per trial.
#[allow(clippy::large_enum_variant)]
enum Runner<'a> {
    Reference(&'a mut TokenModel),
    Stream(EventStream<'a>),
}

struct Lane<'a> {
    runner: Runner<'a>,
    cfg: Config,
    k: u32,
}

struct Observation {
    #[cfg(feature = "checkpoint")]
    logits: Vec<f32>,
    activity: Vec<f32>,
    early: bool,
    delta: f32,
    write: f64,
    phases: [usize; 4],
    changed: usize,
}

fn realized(retention: f32, trace: f32, change: f32) -> f64 {
    let base = retention * trace;
    (f64::from((base + change).clamp(-0.9, 0.9)) - f64::from(base)).abs()
}

impl<'a> Lane<'a> {
    fn new(model: &'a mut TokenModel, cfg: Config) -> TokenResult<Self> {
        let kernel = cfg.arm.kernel(model.config().steps as usize);
        Self::with_kernel(model, cfg, &kernel)
    }

    fn with_kernel(model: &'a mut TokenModel, cfg: Config, kernel: &[f32]) -> TokenResult<Self> {
        let k = model.config().steps;
        let halting = model.execution().config().halting;
        if k < 2
            || halting.mode != HaltingMode::Fixed
            || halting.max_steps != k
            || model
                .execution()
                .continuous_params()
                .is_none_or(|p| p.noise.is_some())
        {
            return Err(
                "experiment requires a deterministic continuous model with fixed K >= 2".into(),
            );
        }
        // Only between independent trials. No graph resets within a stream.
        model.reset_state()?;
        model.clear_synaptic_trace();
        let runner = if cfg.arm == Arm::A {
            Runner::Reference(model)
        } else if let Arm::Timing(condition) = cfg.arm {
            Runner::Stream(condition.stream(model, cfg, kernel)?)
        } else {
            let rule = EventTrace {
                gate: cfg.gate,
                scale: cfg.scale,
                period: if cfg.arm == Arm::B { k } else { 1 },
                retention: Self::retention(cfg.arm, k),
            };
            Runner::Stream(model.event_stream(kernel, Some(rule))?)
        };
        Ok(Self { runner, cfg, k })
    }

    fn retention(arm: Arm, k: u32) -> f32 {
        if matches!(arm, Arm::Timing(_)) {
            1.0
        } else if matches!(arm, Arm::A | Arm::B) {
            RETENTION
        } else {
            RETENTION.powf(1.0 / k as f32)
        }
    }

    fn graph(&self) -> &IterativeExecution {
        match &self.runner {
            Runner::Reference(model) => model.execution(),
            Runner::Stream(stream) => stream.execution(),
        }
    }

    fn event(&mut self, token: usize) -> TokenResult<Observation> {
        let mut write = 0.0;
        let mut delta = 0.0;
        let mut early = false;
        let mut phases = [0; 4];
        let mut changed = 0;
        let retention = Self::retention(self.cfg.arm, self.k);
        let collect = |total: &mut f64, old: f32, change: f32| {
            *total += realized(retention, old, change);
        };
        let (step, activity) = match &mut self.runner {
            Runner::Reference(model) => {
                let step = model.forward_with_gated_trace_observed(
                    token,
                    retention,
                    self.cfg.gate,
                    |_, old, _, change| collect(&mut write, old, change),
                )?;
                assert_eq!(step.steps, self.k);
                (step, model.execution().outputs().to_vec())
            }
            Runner::Stream(stream) => {
                let mut selected = None;
                for i in 1..=self.k {
                    let input = (i == 1).then_some(token);
                    if matches!(self.cfg.arm, Arm::Timing(_)) {
                        stream.tick_observed(input, |_, old, _, delta| {
                            let amount = realized(1.0, old, delta);
                            phases[i as usize - 1] += 1;
                            changed += usize::from(amount != 0.);
                            write += amount;
                        })?;
                    } else {
                        stream.tick_observed(input, |_, old, _, change| {
                            collect(&mut write, old, change)
                        })?;
                    }
                    if i == self.k - 1 {
                        delta = stream.execution().state().max_output_delta();
                        early = self.cfg.arm == Arm::F && delta <= self.cfg.threshold;
                    }
                    if (i == self.k && !early) || (i == self.k - 1 && early) {
                        selected = Some((stream.observe()?, stream.execution().outputs().to_vec()));
                    }
                }
                selected.expect("one observation within the fixed window")
            }
        };
        if !write.is_finite() || !step.logits.iter().all(|v| v.is_finite()) {
            return Err("non-finite trajectory".into());
        }
        Ok(Observation {
            #[cfg(feature = "checkpoint")]
            logits: step.logits,
            activity,
            early,
            delta,
            write,
            phases,
            changed,
        })
    }
}

/// Fit one scalar per drive schedule without a target label. F reuses C's
/// dynamics and observes at most once per event, including calibration.
fn calibrate(
    model: &mut TokenModel,
    arm: Arm,
    tokens: &[usize],
    gate: SynapticWriteGate,
) -> TokenResult<Config> {
    if tokens.len() != 128 {
        return Err("expected 128 calibration inputs".into());
    }
    fit_scale(model, arm, gate, &[vec![tokens]], 0, 3)
}

// Each group contributes one relative error. Each sequence starts fresh.
fn fit_scale(
    model: &mut TokenModel,
    arm: Arm,
    gate: SynapticWriteGate,
    groups: &[Vec<&[usize]>],
    warm: usize,
    rounds: usize,
) -> TokenResult<Config> {
    let mut cfg = Config {
        arm: Arm::A,
        gate,
        scale: 1.0,
        threshold: 0.0,
    };
    if matches!(arm, Arm::A | Arm::B) {
        return Ok(Config { arm, ..cfg });
    }
    let k = model.config().steps;
    let mut sample = |cfg| -> TokenResult<(Vec<f64>, Vec<f32>)> {
        let mut amounts = Vec::new();
        let mut deltas = Vec::new();
        for group in groups {
            let mut amount = 0.;
            for &tokens in group {
                let mut lane = Lane::new(model, cfg)?;
                for (i, &token) in tokens.iter().enumerate() {
                    let obs = lane.event(token)?;
                    if i >= warm {
                        amount += obs.write;
                        deltas.push(obs.delta);
                    }
                }
            }
            if amount <= 0. {
                return Err("no realized writing during calibration".into());
            }
            amounts.push(amount);
        }
        Ok((amounts, deltas))
    };
    let target = sample(cfg)?.0;
    cfg.arm = if arm == Arm::F { Arm::C } else { arm };
    cfg.scale = 1.0 / k as f32;
    for _ in 0..rounds {
        let actual = sample(cfg)?.0;
        let relative =
            actual.iter().zip(&target).map(|(a, t)| a / t).sum::<f64>() / target.len() as f64;
        cfg.scale = (f64::from(cfg.scale) / relative).min(1.0) as f32;
    }
    let (_, mut deltas) = sample(cfg)?;
    deltas.sort_by(f32::total_cmp);
    cfg.threshold = deltas[(deltas.len() - 1) / 2].midpoint(deltas[deltas.len() / 2]);
    Ok(Config { arm, ..cfg })
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, seed] if cmd == "reactivate" => recall::decode::reactivation::run(seed.parse()?),
        [cmd, seed, arm] if cmd == "reactivate-drive" => recall::decode::reactivation::drive::run(seed.parse()?, arm),
        [cmd, seed] if cmd == "forecast" => recall::forecast::run(seed.parse()?),
        [cmd, seed] if cmd == "forecast-probe" => recall::forecast::probe(seed.parse()?),
        [cmd, seed] if cmd == "forecast-decode" => recall::decode::run(seed.parse()?),
        [cmd, seed] if cmd == "forecast-intervene" => recall::decode::intervention::run(seed.parse()?),
        [cmd, seed, cell] if cmd == "local" => recall::run_local(seed.parse()?, cell.parse()?),
        [cmd, seed, cell] if cmd == "spacing" || cmd == "readout" => {
            recall::spacing::run(seed.parse()?, cell.parse()?, cmd == "readout")
        }
        [cmd, seed] if cmd == "recall" || cmd == "recall-matched" => recall::run(seed.parse()?,cmd=="recall-matched"),
        [cmd, seed] if cmd == "cost" => recall::cost(seed.parse()?),
        #[cfg(feature = "checkpoint")]
        [cmd, archive, corpus, seed] if cmd == "fit" => books::fit(archive,corpus,seed.parse()?),
        #[cfg(feature = "checkpoint")]
        [cmd, archive, path, seed, book] if cmd == "books" || cmd=="books-matched" => {
            books::books(archive, path, seed.parse()?, book.parse()?,cmd=="books-matched")
        }
        _ => {
            Err("expected reactivate SEED, reactivate-drive SEED ARM, forecast[-probe|-decode|-intervene] SEED, local|spacing|readout SEED CELL, recall[-matched] SEED, cost SEED, books[-matched] MODEL FILE SEED BOOK or fit MODEL CORPUS SEED (text commands require checkpoint)".into())
        }
    }
}

#[test]
fn profiles_have_identical_total_area() {
    for k in 2..20 {
        for arm in Arm::ALL {
            assert!((arm.kernel(k).iter().sum::<f32>() - k as f32).abs() < 1e-5);
        }
    }
}
