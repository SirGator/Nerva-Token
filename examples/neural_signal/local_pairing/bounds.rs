//! Guard the local trace increment against amplification at fixed evidence.
//! Summaries retain all free token identities and witnesses at the extrema.
use super::*;
use nerva::compute::CudaCompute;
use nerva_token::{ActivityTrace, SynapticWriteGate};

fn candidates() -> impl Iterator<Item = (String, ActivityTrace)> {
    [0, 4, 8, 12].into_iter().flat_map(|g| {
        [2, 4, 6, 8, 12, 20].map(move |d| {
            let k = (g + d) as f32;
            let rule = ActivityTrace {
                scale: 0.032 / k,
                gate: SynapticWriteGate::new([-0.5, g as f32, 0., -k]).unwrap(),
                ..trace().unwrap()
            };
            (format!("{g}-{d}"), rule)
        })
    })
}

struct Block {
    host: String,
    device: String,
    smallest: f64,
    example: usize,
    logits: String,
    max_diff: f64,
    position: usize,
    left: String,
    right: String,
}

impl Block {
    fn new() -> Self {
        Self {
            host: String::new(),
            device: String::new(),
            smallest: f64::INFINITY,
            example: 0,
            logits: String::new(),
            max_diff: -1.,
            position: 0,
            left: String::new(),
            right: String::new(),
        }
    }
    fn observe(
        &mut self,
        index: usize,
        target: usize,
        z: &[f32],
        cuda: Option<&[f32]>,
        common: bool,
    ) {
        if index % 2 == 0 {
            let alternative = z
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != target)
                .map(|(_, x)| *x)
                .reduce(f32::max)
                .unwrap();
            let gap = f64::from(z[target]) - f64::from(alternative);
            if gap < self.smallest {
                self.smallest = gap;
                self.example = index / 2;
                self.logits = values(z);
            }
        }
        if let Some(y) = cuda
            && common
        {
            let dist = z
                .iter()
                .zip(y)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .fold(0., f64::max);
            if dist > self.max_diff {
                self.max_diff = dist;
                self.position = index;
                self.left = values(z);
                self.right = values(y);
            }
        }
    }
}

fn choose(scores: &[f32], line: &mut String) -> usize {
    let pick = winner(scores);
    line.push(char::from(b'0' + pick as u8));
    if pick == scores.len() {
        scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    } else {
        pick
    }
}

fn measure(
    net: &Development,
    name: &str,
    rule: ActivityTrace,
    n: usize,
    cuda: Option<&CudaCompute>,
) -> TokenResult<()> {
    let mut model = net.model(None)?;
    let gpu_model = cuda.map(|_| net.model(None)).transpose()?;
    let mut gpu = cuda
        .zip(gpu_model.as_ref())
        .map(|(device, m)| m.cuda_session(device, rule))
        .transpose()?;
    let bytes = gpu
        .as_ref()
        .and_then(|x| x.device_bytes())
        .unwrap_or_default();
    let mut cpu = model.activity_stream(&[1.], rule)?;
    let mut meter = traces::Meter::new(&cpu);
    let mut rng = SplitMix64::new(900000 + net.cfg.seed);
    let words = cases(net.cfg.shift);
    let mut common = true;
    let mut data = Block::new();
    for i in 0..n {
        let ids = &words[(rng.next_u64() >> 62) as usize];
        for &id in &ids[..2] {
            advance(&mut cpu, Some(id), T, false, Some(&mut meter))?;
            if let Some(g) = &mut gpu {
                g.advance_token(id)?;
            }
        }
        for (j, &target) in ids[2..].iter().enumerate() {
            let z = cpu.observe()?.logits;
            let y = gpu.as_ref().map(|g| g.observe()).transpose()?;
            data.observe(
                i * 2 + j,
                target,
                &z,
                y.as_ref().map(|s| s.logits.as_slice()),
                common,
            );
            let host = choose(&z, &mut data.host);
            advance(&mut cpu, Some(host), T, false, Some(&mut meter))?;
            if let (Some(g), Some(y)) = (&mut gpu, y) {
                let dev = choose(&y.logits, &mut data.device);
                common &= host == dev;
                g.advance_token(dev)?;
            }
        }
        let step = i + 1;
        if step == 64 || step % 256 == 0 {
            if let Some(g) = &gpu {
                assert_eq!(cpu.ticks(), g.ticks());
            }
            println!(
                "{}\t{}\t{name}\t{step}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{bytes}{}",
                net.cfg.seed,
                net.cfg.shift,
                cpu.ticks(),
                data.host,
                data.device,
                data.smallest,
                data.example,
                data.logits,
                data.max_diff,
                data.position,
                data.left,
                data.right,
                u8::from(common),
                meter.snapshot(&cpu)
            );
            data = Block::new();
        }
    }
    Ok(())
}

pub(in super::super) fn run(args: &[String]) -> TokenResult<()> {
    let [stage, s, d, tail @ ..] = args else {
        return Err("expected bounds STAGE SEED SHIFT ...".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    let (count, device, profiles) = match (stage.as_str(), tail) {
        ("screen", []) if (15954..=15959).contains(&seed) => {
            (256, None, candidates().collect::<Vec<_>>())
        }
        ("extend", [list]) if (15954..=15959).contains(&seed) => {
            let chosen = list
                .split(',')
                .map(|a| candidates().find(|(k, _)| k == a).ok_or("unknown setting"))
                .collect::<Result<Vec<_>, _>>()?;
            (2048, None, chosen)
        }
        ("test", [list, gpu]) if (15960..=15979).contains(&seed) => {
            let selected = candidates()
                .find(|(k, _)| k == list)
                .ok_or("unknown setting")?;
            (
                8192,
                Some(CudaCompute::new(gpu.parse()?)?),
                vec![selected, ("damped".to_owned(), crate::damped_trace()?)],
            )
        }
        _ => return Err("invalid stage or seed".into()),
    };
    let net = train(seed, shift)?;
    println!(
        "seed\tshift\tprofile\tstep\tticks\tcpu\tgpu\tmargin\texample\tlogits\tdelta\tposition\tleft\tright\tcommon\tdevice_bytes\ttraces"
    );
    for (name, rule) in profiles {
        measure(&net, &name, rule, count, device.as_ref())?;
    }
    Ok(())
}

#[test]
fn signed_profiles_satisfy_the_local_bound_and_ties_are_visible() {
    let selected = candidates().find(|(k, _)| k == "12-4").unwrap().1;
    let live = crate::signed_trace().unwrap();
    assert_eq!(live.scale, selected.scale);
    assert_eq!(live.gate.coefficients(), selected.gate.coefficients());
    assert_eq!(candidates().count(), 24);
    for (_, rule) in candidates() {
        let [_, _, m, a] = rule.gate.coefficients();
        assert!(a < 0. && m == 0. && 0.225 * f64::from(rule.scale) * f64::from(-a) <= 0.008);
    }
    let mut log = String::new();
    assert_eq!(choose(&[0., 1., 0., 1., 0.], &mut log), 3);
    assert_eq!(log, "5");
}
