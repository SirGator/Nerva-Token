//! Separate signal loss in the core from failures at the learned output.
use super::*;
use nerva::runtime::iterative::logistic;

const INPUTS: [u32; 3] = [7, 12, 17];
const INHIBITION: [u32; 3] = [7, 12, 17];
const PERIODS: [u32; 4] = [4, 5, 6, 8];
const K: usize = N - 2 * WIDTH;
const REST: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct Profile {
    input: u32,
    e: u32,
    i: u32,
    ticks: u32,
    feedback: u32,
}

impl Profile {
    pub(super) fn parse(text: &str) -> TokenResult<Self> {
        let fields = text
            .split('/')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let [input, e, i, ticks, feedback] = fields[..] else {
            return Err("expected INPUT/E/I/TICKS/FEEDBACK".into());
        };
        if !INPUTS.contains(&input)
            || !(1..=7).contains(&e)
            || !INHIBITION.contains(&i)
            || !PERIODS.contains(&ticks)
            || ![1, e].contains(&feedback)
        {
            return Err("invalid regional gain profile".into());
        }
        Ok(Self {
            input,
            e,
            i,
            ticks,
            feedback,
        })
    }
    pub(super) fn build(self, seed: u64, shift: usize) -> TokenResult<Development> {
        if shift > 1 {
            return Err("invalid shift".into());
        }
        let mut local = mixing::Setting::core(self.e, self.i, self.ticks).regional(
            seed,
            shift,
            0.003,
            self.input,
            self.feedback,
        )?;
        local.use_release = true;
        local.paired_gain = 0.5;
        Ok(local)
    }
}

/// Four responses from rest, plus all sixteen with a complete prior sentence.
/// The previous sentence is forced only for this passive measurement.
fn signals(net: &Development, archive: Option<(&str, &str)>) -> TokenResult<Vec<Vec<f32>>> {
    let mut model = net.model(None)?;
    let mut stream = model.activity_stream(&[1.], trace()?)?;
    let inputs = cases(net.cfg.shift);
    let mut out = Vec::with_capacity(20);
    for first in 0..=REST {
        stream.reset_sequence()?;
        if first != REST {
            for &id in &inputs[first] {
                for _ in 0..net.ticks {
                    stream.tick(Some(id))?;
                }
            }
        }
        let point = stream.point()?;
        for (j, prompt) in inputs.iter().enumerate() {
            stream.restore_point(&point)?;
            for &id in &prompt[..2] {
                for _ in 0..net.ticks {
                    stream.tick(Some(id))?;
                }
            }
            let x = &stream.execution().state().previous_outputs()[2 * WIDTH..];
            assert_eq!(x.len(), K);
            out.push(x.to_vec());
            if let Some((profile, phase)) = archive {
                let v = x.iter().map(f32::to_string).collect::<Vec<_>>().join(",");
                println!(
                    "{profile}\t{}\t{}\t{phase}\t{first}\t{j}\t{}\t-\t{v}",
                    net.cfg.seed,
                    net.cfg.shift,
                    stream.ticks()
                );
            }
        }
    }
    Ok(out)
}

fn metrics(values: &[Vec<f32>]) -> [f64; 7] {
    assert_eq!(values.len(), 20);
    let mut totals = [0_f64; 7];
    for k in 0..K {
        let mut rows = [[0.0; 4]; 5];
        for (n, row) in rows.iter_mut().enumerate() {
            for j in 0..4 {
                let x = values[4 * n + j][k];
                row[j] = f64::from(x * logistic(-2. + 16. * x));
                totals[if n == REST { 3 } else { 4 }] += f64::from(x.abs() > 0.95);
            }
            let avg = row.iter().sum::<f64>() / 4.;
            totals[if n == REST { 5 } else { 6 }] +=
                row.iter().map(|u| (u - avg).powi(2)).sum::<f64>();
        }
        let mixed = |r: [f64; 4]| ((r[0] - r[1] - r[2] + r[3]) / 4.).powi(2);
        totals[0] += mixed(rows[REST]);
        totals[1] += mixed(std::array::from_fn(|j| {
            rows[..4].iter().map(|r| r[j]).sum::<f64>() / 4.
        }));
        for row in &rows[..4] {
            for (u, v) in row.iter().zip(rows[REST]) {
                totals[2] += (u - v).powi(2);
            }
        }
    }
    for (n, divisor) in [1, 1, 16, 4, 16, 4, 16].into_iter().enumerate() {
        totals[n] /= (K * divisor) as f64;
        if !matches!(n, 3 | 4) {
            totals[n] = totals[n].sqrt();
        }
    }
    totals
}

fn screen(seed: u64) -> TokenResult<()> {
    println!("seed\tprofile\tm0\tm1\th\tsat0\tsat1\tsd0\tsd1");
    for input in INPUTS {
        for e in 1..=7 {
            for i in INHIBITION {
                for ticks in PERIODS {
                    let p = Profile {
                        input,
                        e,
                        i,
                        ticks,
                        feedback: e,
                    };
                    let raw = signals(&p.build(seed, 0)?, None)?;
                    let line = metrics(&raw)
                        .iter()
                        .map(f64::to_string)
                        .collect::<Vec<_>>()
                        .join("\t");
                    println!("{seed}\t{input}/{e}/{i}/{ticks}/{e}\t{line}");
                }
            }
        }
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [cmd, seed, tail @ ..] = args else {
        return Err("expected stability MODE SEED ...".into());
    };
    let seed = seed.parse::<u64>()?;
    match (cmd.as_str(), tail) {
        ("screen", []) if (15862..=15867).contains(&seed) => screen(seed),
        ("check", [name]) if (15862..=15867).contains(&seed) => {
            println!("profile\t{}", continuity::COLUMNS);
            signals(
                &Profile::parse(name)?.build(seed, 0)?,
                Some((name, "before")),
            )?;
            Ok(())
        }
        ("train", [d, name, mode])
            if ((15868..=15887).contains(&seed)
                || ((15842..=15861).contains(&seed) && name == "7/7/17/6/7"))
                && matches!(mode.as_str(), "controls" | "single") =>
        {
            let mut net = Profile::parse(name)?.build(seed, d.parse()?)?;
            println!("profile\t{}", continuity::COLUMNS);
            signals(&net, Some((name, "before")))?;
            for n in 0..1024 {
                net.scheduled_epoch(n, 32)?;
            }
            signals(&net, Some((name, "after")))?;
            let arms = if mode == "controls" {
                &continuity::CONDITIONS[..]
            } else {
                &continuity::CONDITIONS[..2]
            };
            continuity::evaluate_arms(&net, arms, &format!("{name}\t"))
        }
        _ => Err("invalid stability run".into()),
    }
}

#[test]
fn response_metrics_distinguish_history_from_lost_contrast() {
    // All four histories give the same four new responses as rest.
    let mut samples = vec![vec![0.; K]; 20];
    for i in 0..5 {
        for j in [0, 3] {
            samples[4 * i + j].fill(0.5);
        }
    }
    let [m0, m1, h, _, _, sd0, sd1] = metrics(&samples);
    assert_eq!(h, 0.);
    assert_eq!(m0, m1);
    // The two RMS reductions add 246 and 984 terms respectively.
    // Check both against the analytical value up to rounding of the sums.
    let expected = 0.25 * f64::from(logistic(6.));
    for v in [m0, sd0, sd1] {
        assert!((v - expected).abs() <= 1e-13);
    }
    // The second set is now saturated and insensitive to the new input.
    for sample in &mut samples[..16] {
        sample.fill(0.98);
    }
    let [ma, mb, h, sa, sb, _, sd] = metrics(&samples);
    assert_eq!(ma, m0);
    assert_eq!((mb, sa, sb, sd), (0., 0., 1., 0.));
    assert!(h > m0);
}

#[test]
fn regional_direct_transfer_retains_every_port_and_original_trajectory() -> TokenResult<()> {
    let old = release::build(15862, 1, "u/0.5/0.5/0.003")?;
    let new = Profile::parse("7/7/17/6/7")?.build(15862, 1)?;
    assert_eq!(signals(&old, None)?, signals(&new, None)?);
    let alternative = Profile::parse("17/1/17/4/1")?.build(15862, 1)?;
    assert_eq!(new.input, alternative.input);
    assert_eq!(new.output, alternative.output);
    assert_eq!(new.graph.synapse_count(), alternative.graph.synapse_count());
    assert!(Profile::parse("17/1/17/4/0").is_err());
    Ok(())
}
