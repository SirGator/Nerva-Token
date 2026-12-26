//! Delayed recall, a correction and a paired causal perturbation.
use super::*;
use nerva_token::{ModelSize, SplitMix64};
use std::mem::size_of_val;
#[path = "../compare/copy_data.rs"]
mod copy_data;
const VALUES: usize = copy_data::VOCABULARY - 1;
// This benchmark only needs the original affine head, not its activity normalizer.
#[allow(dead_code)]
#[path = "../key_value_recall/edge_readout.rs"]
mod readout;
use readout::Head;
#[path = "decode.rs"]
pub(super) mod decode;
#[path = "forecast.rs"]
pub(super) mod forecast;
#[path = "spacing.rs"]
pub(super) mod spacing;

const MARKER: usize = 7;

fn graph(seed: u64) -> TokenResult<TokenModel> {
    let size = ModelSize {
        neurons: 128,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: 1040,
        vocabulary_size: 8,
    };
    Ok(TokenModel::from_size_with_seed(size, seed)?.into_model())
}

fn noise(seed: u64, periodic: bool) -> Vec<usize> {
    let mut random = SplitMix64::new(seed);
    let mut out = Vec::new();
    for _ in 0..16 {
        let mut keys = [3, 4, 6, 5];
        if periodic {
            keys.rotate_left((seed % 4) as usize);
        } else {
            for i in (1..4).rev() {
                keys.swap(i, (random.next_u64() % (i as u64 + 1)) as usize);
            }
        }
        out.extend(keys);
    }
    out
}

fn bindings(payload: &[usize], first: usize) -> [usize; 8] {
    std::array::from_fn(|i| {
        let key = (first + i / 2) % 4;
        if i % 2 == 0 {
            VALUES + key
        } else {
            payload[key]
        }
    })
}

fn calibration(data: &[Vec<usize>]) -> Vec<usize> {
    let mut seq = Vec::new();
    for (i, payload) in data[54..66].iter().enumerate() {
        seq.extend(bindings(payload, i % 4));
    }
    seq.extend(&noise(10199, false)[..32]);
    seq
}

// Compare states at the same physical time immediately before the probe.
// No state snapshots are used by the head or to initialize any future run.
struct Snapshot {
    h: Vec<f32>,
    s: Vec<f32>,
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64)
        .sqrt()
}

#[derive(Default)]
struct Cost {
    events: usize,
    early: usize,
    write: f64,
    phases: [usize; 4],
    changed: usize,
}

fn probe(
    model: &mut TokenModel,
    cfg: Config,
    prefix: &[usize],
    key: usize,
    cost: &mut Cost,
    snapshot: bool,
) -> TokenResult<(Vec<f32>, Option<Snapshot>)> {
    let mut lane = Lane::new(model, cfg)?;
    let mut feed = |lane: &mut Lane<'_>, token| -> TokenResult<Vec<f32>> {
        let obs = lane.event(token)?;
        cost.events += 1;
        cost.early += usize::from(obs.early);
        cost.write += obs.write;
        for (sum, count) in cost.phases.iter_mut().zip(obs.phases) {
            *sum += count;
        }
        cost.changed += obs.changed;
        Ok(obs.activity)
    };
    for &token in prefix {
        feed(&mut lane, token)?;
    }
    let state = snapshot.then(|| Snapshot {
        h: lane.graph().outputs().to_vec(),
        s: lane.graph().synaptic_trace().to_vec(),
    });
    feed(&mut lane, MARKER)?;
    Ok((feed(&mut lane, key)?, state))
}

struct Case {
    prefix: Vec<usize>,
    replacement: usize,
}

impl Case {
    fn new(payload: &[usize], first: usize, filler: &[usize], alternative: usize) -> Self {
        let inputs = bindings(payload, first);
        let replacement = (inputs[1] + 1 + alternative % 2) % VALUES;
        let mut prefix = inputs.to_vec();
        prefix.extend(filler);
        Self {
            prefix,
            replacement,
        }
    }

    fn responses(
        &self,
        model: &mut TokenModel,
        cfg: Config,
        cost: &mut Cost,
        diagnose: bool,
    ) -> TokenResult<(Vec<Vec<f32>>, Option<Snapshot>)> {
        let p = &self.prefix;
        let (a, state) = probe(model, cfg, p, p[0], cost, diagnose)?;
        let b = probe(model, cfg, p, p[2], cost, false)?.0;
        let mut corrected = p.clone();
        corrected.extend([p[0], self.replacement]);
        let c = probe(model, cfg, &corrected, p[0], cost, false)?.0;
        let d = probe(model, cfg, &corrected, p[2], cost, false)?.0;
        Ok((vec![a, b, c, d], state))
    }

    fn targets(&self) -> [usize; 4] {
        [
            self.prefix[1],
            self.prefix[3],
            self.replacement,
            self.prefix[3],
        ]
    }
}

fn train(model: &mut TokenModel, cfg: Config, data: &[Vec<usize>]) -> TokenResult<Head> {
    train_schedule(model, cfg, data, Schedule::Regular)
}

#[derive(Clone, Copy)]
enum Schedule {
    Regular,
    Formula,
    Balanced,
}

impl Schedule {
    fn varies(self, i: usize, first: usize) -> bool {
        match self {
            Self::Regular => false,
            Self::Formula => (i / 4 + first).is_multiple_of(2),
            Self::Balanced => (i / 4 + first / 2).is_multiple_of(2),
        }
    }
}

fn train_schedule(
    model: &mut TokenModel,
    cfg: Config,
    data: &[Vec<usize>],
    schedule: Schedule,
) -> TokenResult<Head> {
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    for (i, payload) in data[..54].iter().enumerate() {
        for first in 0..4 {
            let filler = noise(10400 + (4 * i + first) as u64, (i + first) % 2 == 1);
            for delay in [0, 16, 64] {
                let case = Case::new(payload, first, &filler[..delay], (i / 2 + first) % 2);
                if delay == 64 && schedule.varies(i, first) {
                    rows.extend(spacing::training_rows(
                        model,
                        cfg,
                        &case,
                        11300 + (4 * i + first) as u64,
                    )?);
                } else {
                    rows.extend(case.responses(model, cfg, &mut Cost::default(), false)?.0);
                }
                targets.extend(case.targets());
            }
        }
    }
    assert_eq!(rows.len(), 2592);
    Head::fit(&rows, &targets)
}

#[derive(Default)]
struct Results {
    trials: usize,
    kept: usize,
    corrected: usize,
    spared: usize,
    all: usize,
    distinct: usize,
    h: f64,
    s: f64,
    cost: Cost,
}

impl Results {
    fn measure(
        &mut self,
        model: &mut TokenModel,
        cfg: Config,
        head: &Head,
        case: &Case,
    ) -> TokenResult<()> {
        let (rows, state) = case.responses(model, cfg, &mut self.cost, true)?;
        let labels = case.targets();
        let hits: [bool; 4] = std::array::from_fn(|i| head.predict(&rows[i]) == labels[i]);
        self.trials += 1;
        self.kept += usize::from(hits[0] && hits[1]);
        self.corrected += usize::from(hits[2]);
        self.spared += usize::from(hits[1] && hits[3]);
        self.all += usize::from(hits.iter().all(|&ok| ok));

        let mut other = case.prefix.clone();
        other[1] = case.replacement;
        let (row, changed) = probe(model, cfg, &other, other[0], &mut Cost::default(), true)?;
        let (a, b) = (state.unwrap(), changed.unwrap());
        self.h += rms(&a.h, &b.h);
        self.s += rms(&a.s, &b.s);
        self.distinct += usize::from(hits[0] && head.predict(&row) == other[1]);
        Ok(())
    }

    fn print(&self, seed: u64, cfg: Config, kind: &str, delay: usize) {
        let n = self.trials;
        let cost = &self.cost;
        assert_eq!(cost.events, n * (4 * (8 + delay + 2) + 4));
        println!(
            "{seed}\t{:?}\t{kind}\t{delay}\t{n}\t{}\t{}\t{}\t{}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            cfg.arm,
            self.kept,
            self.corrected,
            self.spared,
            self.all,
            self.distinct,
            self.h / n as f64,
            self.s / n as f64,
            cost.events,
            cost.early,
            cost.write,
            cfg.scale,
            cfg.threshold
        );
    }
}

fn setup(seed: u64) -> TokenResult<(TokenModel, Vec<Vec<usize>>, SynapticWriteGate)> {
    let gate = SynapticWriteGate::new([-0.5, 12., 9., 8.])?;
    Ok((graph(seed)?, copy_data::shuffled_copy_sequences(0), gate))
}

fn matched_calibration(data: &[Vec<usize>]) -> [Vec<Vec<usize>>; 2] {
    [false, true].map(|periodic| {
        data[54..66]
            .iter()
            .enumerate()
            .map(|(i, payload)| {
                let mut seq = bindings(payload, i % 4).to_vec();
                seq.extend(noise(10302 + (i % 2) as u64, periodic));
                seq.extend([MARKER, seq[0]]);
                seq
            })
            .collect()
    })
}

pub(super) fn run(seed: u64, matched: bool) -> TokenResult<()> {
    let (mut model, data, gate) = setup(seed)?;
    println!(
        "seed\tarm\tkind\tdelay\ttrials\tkept\tcorrected\tspared\tall\tpairs\tdistinct\th_rms\ts_rms\tevents\tearly\twrite\tscale\tthreshold"
    );
    for arm in Arm::ALL {
        let cfg = if matched {
            let windows = matched_calibration(&data);
            let groups = windows
                .each_ref()
                .map(|g| g.iter().map(Vec::as_slice).collect());
            fit_scale(&mut model, arm, gate, &groups, 0, 6)?
        } else {
            calibrate(&mut model, arm, &calibration(&data), gate)?
        };
        let head = train(&mut model, cfg, &data)?;
        for (kind, delay) in [
            ("Immediate", 0),
            ("Mixed", 16),
            ("Periodic", 16),
            ("Mixed", 64),
            ("Periodic", 64),
        ] {
            let r = evaluate(&mut model, cfg, &data, &head, kind, delay)?;
            r.print(seed, cfg, kind, delay);
        }
    }
    Ok(())
}

fn evaluate(
    model: &mut TokenModel,
    cfg: Config,
    data: &[Vec<usize>],
    head: &Head,
    kind: &str,
    delay: usize,
) -> TokenResult<Results> {
    let mut r = Results::default();
    for index in 0..if delay == 0 { 1 } else { 2 } {
        let filler = noise(10200 + index, kind == "Periodic");
        for (i, payload) in data[66..].iter().enumerate() {
            for first in 0..4 {
                let case = Case::new(payload, first, &filler[..delay], i + first + index as usize);
                r.measure(model, cfg, head, &case)?;
            }
        }
    }
    Ok(r)
}

pub(super) fn run_local(seed: u64, cell: usize) -> TokenResult<()> {
    let condition = timing::Condition::cell(cell)?;
    let (mut model, data, gate) = setup(seed)?;
    let cfg = condition.calibrate(&mut model, gate, &matched_calibration(&data))?;
    let head = train(&mut model, cfg, &data)?;
    let pulse = if condition.overlap { "Overlap" } else { "Rect" };
    let inhibit = u8::from(condition.inhibition);
    let mode = condition.mode;
    println!(
        "seed\tpulse\tinhibit\tmode\tkind\tdelay\ttrials\tkept\tcorrected\tspared\tall\tdistinct\th_rms\ts_rms\tevents\tp1\tp2\tp3\tp4\tchanged\twrite\tscale"
    );
    for (kind, delay) in [("Immediate", 0), ("Mixed", 64), ("Periodic", 64)] {
        let r = evaluate(&mut model, cfg, &data, &head, kind, delay)?;
        let n = r.trials;
        let [p1, p2, p3, p4] = r.cost.phases;
        println!(
            "{seed}\t{pulse}\t{inhibit}\t{mode:?}\t{kind}\t{delay}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{p1}\t{p2}\t{p3}\t{p4}\t{}\t{}\t{}",
            r.kept,
            r.corrected,
            r.spared,
            r.all,
            r.distinct,
            r.h / n as f64,
            r.s / n as f64,
            r.cost.events,
            r.cost.changed,
            r.cost.write,
            cfg.scale
        );
    }
    Ok(())
}

fn state_bytes(lane: &Lane<'_>) -> usize {
    let g = lane.graph();
    let buffers = match &lane.runner {
        Runner::Stream(stream) => stream.buffer_bytes(),
        Runner::Reference(_) => 0,
    };
    buffers
        + size_of_val(g.outputs())
        + size_of_val(g.state().previous_outputs())
        + size_of_val(g.gates())
        + size_of_val(g.slow_states())
        + size_of_val(g.synaptic_trace())
        + size_of_val(g.write_depression())
}

pub(super) fn cost(seed: u64) -> TokenResult<()> {
    use std::{hint::black_box, time::Instant};
    let (mut model, data, gate) = setup(seed)?;
    let inputs = calibration(&data);
    let mut configs = Vec::new();
    for arm in Arm::ALL {
        configs.push(calibrate(&mut model, arm, &inputs, gate)?);
    }
    println!("seed\tarm\trepeat\tevents\tticks\twrites\tstate_bytes\tus");
    for repeat in 0..6 {
        configs.rotate_left(1);
        for &cfg in &configs {
            let mut lane = Lane::new(&mut model, cfg)?;
            for &x in &inputs {
                black_box(lane.event(x)?);
            }
            let bytes = state_bytes(&lane);
            let start = Instant::now();
            let n = 1024;
            for &token in inputs.iter().cycle().take(n) {
                black_box(lane.event(token)?);
            }
            let us = start.elapsed().as_micros();
            assert_eq!(bytes, state_bytes(&lane));
            let writes = n
                * lane.graph().edges().len()
                * if matches!(cfg.arm, Arm::A | Arm::B) {
                    1
                } else {
                    4
                };
            println!(
                "{seed}\t{:?}\t{repeat}\t{n}\t{}\t{writes}\t{bytes}\t{us}",
                cfg.arm,
                4 * n
            );
        }
    }
    Ok(())
}

#[test]
fn paired_cases_change_only_the_first_value_and_preserve_the_other_key() {
    let case = Case::new(&[2, 0, 1, 1], 3, &noise(10200, true)[..16], 0);
    assert_eq!(case.targets(), [1, 2, 2, 2]);
    assert_eq!(case.prefix.len(), 24);
    assert_eq!(&case.prefix[..4], &[6, 1, 3, 2]);
    assert_eq!(
        calibration(&copy_data::shuffled_copy_sequences(0)).len(),
        128
    );
}
