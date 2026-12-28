//! Measure activity-driven writes in the real free trajectory. No events
//! from conditional scoring of a missed token enter these measurements.
use super::*;
use nerva_token::{ActivityTrace, SynapticWriteGate};

const REF: &str = "0.65/9/8";

pub(super) struct Meter {
    groups: Vec<usize>,
    changes: [u64; 6],
}

impl Meter {
    pub(super) fn new(stream: &EventStream<'_>) -> Self {
        let lane = stream.execution();
        let edges = lane.edges();
        let groups = edges
            .synapse_ids()
            .iter()
            .zip(edges.sources())
            .map(|(&id, &pre)| {
                let sign = usize::from(
                    lane.network()
                        .neuron(NeuronId(u64::from(pre)))
                        .unwrap()
                        .polarity()
                        == Polarity::Inhibitory,
                );
                if id.get() >= FIRST {
                    4 + sign
                } else if pre < WIDTH as u32 {
                    0
                } else if pre < (2 * WIDTH) as u32 {
                    1
                } else {
                    2 + sign
                }
            })
            .collect();
        Self {
            groups,
            changes: [0; 6],
        }
    }
    pub(super) fn add(&mut self, edge: usize, change: f32) {
        self.changes[self.groups[edge]] += u64::from(change.abs() >= 0.00001);
    }
    pub(super) fn row(&mut self, step: usize, stream: &EventStream<'_>) -> String {
        if !matches!(step, 1 | 4 | 16 | 64 | 256 | 512 | 1024 | 2048) {
            return "\t".to_owned();
        }
        self.snapshot(stream)
    }
    pub(super) fn snapshot(&mut self, stream: &EventStream<'_>) -> String {
        let trace = stream.execution().synaptic_trace();
        assert!(trace.is_empty() || trace.len() == self.groups.len());
        let mut stats = [(0usize, 0f64, 0f32, 0usize, 0usize); 6];
        for (i, &j) in self.groups.iter().enumerate() {
            let u = trace.get(i).copied().unwrap_or_default().abs();
            let (n, sum, peak, strong, clipped) = &mut stats[j];
            *n += 1;
            *sum += f64::from(u);
            *peak = (*peak).max(u);
            *strong += usize::from(u >= 0.01);
            *clipped += usize::from(u == 0.9);
        }
        let text = stats
            .into_iter()
            .zip(self.changes)
            .map(|((n, sum, max, sat, clip), changes)| {
                format!("{n},{sum},{max},{sat},{clip},{changes}")
            })
            .collect::<Vec<_>>()
            .join("|");
        self.changes.fill(0);
        format!("\t{text}")
    }
}

fn rule(name: &str) -> TokenResult<ActivityTrace> {
    let group = name
        .split('/')
        .map(str::parse::<f32>)
        .collect::<Result<Vec<_>, _>>()?;
    let [alpha, m, a] = group[..] else {
        return Err("expected SCALE/MAGNITUDE/AGREEMENT".into());
    };
    if ![0.65, 0.13, 0.026].contains(&alpha)
        || ![9., 0., -4., -12.].contains(&m)
        || ![8., -8.].contains(&a)
    {
        return Err("invalid trace profile".into());
    }
    Ok(ActivityTrace {
        scale: alpha,
        gate: SynapticWriteGate::new([-0.5, 12., m, a])?,
        ..trace()?
    })
}

fn study(net: &Development, setting: &str, rounds: usize, clear: bool) -> TokenResult<()> {
    let mut model = net.model(None)?;
    let mut stream = model.activity_stream(&[1.], rule(setting)?)?;
    let mut meter = Meter::new(&stream);
    Run {
        cfg: net.cfg,
        arm: setting,
        gap: 0,
        reset_after_cue: false,
        clear,
        rounds,
    }
    .play(&mut stream, Some(&mut meter))
}

pub(in super::super) fn run(args: &[String]) -> TokenResult<()> {
    let [mode, s, d, tail @ ..] = args else {
        return Err("expected traces MODE SEED SHIFT ...".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    match (mode.as_str(), tail) {
        ("replay", []) if (15888..=15907).contains(&seed) => {
            println!("{COLUMNS}\ttraces");
            study(&train(seed, shift)?, REF, 16, false)
        }
        ("development", []) if (15908..=15913).contains(&seed) => {
            let net = train(seed, shift)?;
            println!("{COLUMNS}\ttraces");
            for scale in [0.65, 0.13, 0.026] {
                for magnitude in [9, 0, -4, -12] {
                    for agreement in [8, -8] {
                        study(&net, &format!("{scale}/{magnitude}/{agreement}"), 16, false)?;
                    }
                }
            }
            Ok(())
        }
        ("test", [name]) if (15914..=15933).contains(&seed) => {
            let net = train(seed, shift)?;
            rule(name)?;
            println!("{COLUMNS}\ttraces");
            let mut profiles = BTreeSet::new();
            let (alpha, coeffs) = name.split_once('/').unwrap();
            for label in [
                name.clone(),
                REF.into(),
                format!("{alpha}/9/8"),
                format!("0.65/{coeffs}"),
            ] {
                if profiles.insert(label.clone()) {
                    study(&net, &label, 16, false)?;
                }
            }
            study(&net, name, 16, true)
        }
        ("long", [name]) if (15914..=15933).contains(&seed) => {
            println!("{COLUMNS}\ttraces");
            study(&train(seed, shift)?, name, 128, false)
        }
        _ => Err("invalid local trace experiment".into()),
    }
}

use std::collections::BTreeSet;

#[test]
fn profiles_preserve_the_old_detector_and_reject_invalid_settings() -> TokenResult<()> {
    let old = trace()?;
    let replay = rule(REF)?;
    assert_eq!(replay.gate.coefficients(), old.gate.coefficients());
    assert_eq!(replay.scale, old.scale);
    let next = rule("0.13/-12/-8")?;
    assert_eq!(next.gate.coefficients(), [-0.5, 12., -12., -8.]);
    assert_eq!(next.scale, crate::damped_trace()?.scale);
    assert_eq!(
        next.gate.coefficients(),
        crate::damped_trace()?.gate.coefficients()
    );
    assert_eq!(next.peak_retention, old.peak_retention);
    assert_eq!(next.release_fraction, old.release_fraction);
    assert_eq!(next.threshold, old.threshold);
    assert_eq!(next.delayed, old.delayed);
    for invalid in ["NaN/9/8", "0.13/-12", "0.13/9/0", "0.13/18/8", "0.13/9/8/1"] {
        assert!(rule(invalid).is_err());
    }
    Ok(())
}

#[test]
fn monitoring_preserves_state_and_counts_only_the_requested_interval() -> TokenResult<()> {
    let net = stability::Profile::parse(PROFILE)?.build(15888, 1)?;
    let mut a = net.model(None)?;
    let mut b = net.model(None)?;
    let mut observed = a.activity_stream(&[1.], rule(REF)?)?;
    let mut control = b.activity_stream(&[1.], trace()?)?;
    let mut meter = Meter::new(&observed);
    for i in [0, 3, 1, 4] {
        advance(&mut observed, Some(i), T, false, Some(&mut meter))?;
        advance(&mut control, Some(i), T, false, None)?;
    }
    assert_eq!(
        control.execution().outputs(),
        observed.execution().outputs()
    );
    assert_eq!(
        control.execution().synaptic_trace(),
        observed.execution().synaptic_trace()
    );
    let saved = meter.changes;
    assert!(saved.iter().sum::<u64>() > 0);
    assert_eq!(meter.row(2, &observed), "\t");
    assert_eq!(saved, meter.changes);
    let row = meter.row(4, &observed);
    assert_eq!(row.split('|').count(), 6);
    let edges: usize = row
        .trim()
        .split('|')
        .map(|s| s.split(',').next().unwrap().parse::<usize>().unwrap())
        .sum();
    assert_eq!(edges, observed.execution().edges().sources().len());
    assert_eq!(meter.changes, [0; 6]);
    Ok(())
}
