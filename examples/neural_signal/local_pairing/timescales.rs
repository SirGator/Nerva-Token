//! Different return coefficients within a polarity, with a matched mean.
use super::*;

const PRIMARY: &str = "4/steep/both";
const BASE: f32 = 0.3;

fn factors(net: &Development, mode: &str, repeat: u64) -> Vec<f32> {
    let mut values = vec![BASE; N];
    for (label, sign, offset) in [
        ("e", Polarity::Excitatory, 0x8ed73678424259e1),
        ("i", Polarity::Inhibitory, 0x4bcf98236751dea1),
    ] {
        if mode != "both" && mode != label {
            continue;
        }
        let mut rng = SplitMix64::new(net.cfg.seed ^ offset ^ (repeat << 32));
        let mut group: Vec<_> = (2 * WIDTH..N)
            .filter(|&i| net.graph.neuron(NeuronId(i as u64)).unwrap().polarity() == sign)
            .collect();
        for n in (1..group.len()).rev() {
            let swap = rng.next_u64() as usize % (n + 1);
            group.swap(n, swap);
        }
        for triad in group.chunks_exact(3) {
            values[triad[0]] = 0.9;
            values[triad[1]] = 0.;
            values[triad[2]] = 0.;
        }
    }
    values
}

fn initial(cfg: Config, arm: &str) -> TokenResult<Development> {
    let parts = arm.split('/').collect::<Vec<_>>();
    let [
        t @ ("3" | "4"),
        profile,
        mode @ ("flat" | "e" | "i" | "both"),
    ] = parts[..]
    else {
        return Err("expected TICKS/PROFILE/GROUP".into());
    };
    let p = match profile {
        "steep" => Profile::parse("mix2/3/1/17/1/1/1")?,
        "uniform" => Profile::parse("mix2/3/3/3/3/0/0")?,
        _ => return Err("invalid regional profile".into()),
    };
    let mut net = p.initial(cfg)?;
    net.ticks = t.parse()?;
    if mode != "flat" {
        net.cell_memory = Some(factors(&net, mode, 0));
    }
    Ok(net)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected timescales SEED SHIFT TICKS/PROFILE/GROUP [save FILE]".into());
    };
    let cfg = config(s, d)?;
    let file = match opts {
        [] if (16292..=16311).contains(&cfg.seed) => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid timescales split or mode".into()),
    };
    let controls = arm == PRIMARY && file.is_none();
    let (mut net, random) = develop(cfg.seed, Exposure::Mixed(2), controls, || initial(cfg, arm))?;
    if let Some(path) = file {
        return crate::words::save(path.as_ref(), &net.model(None)?, &vocabulary());
    }
    output(&net, random, arm, true)?;
    if controls {
        for k in 1..=4 {
            net.cell_memory = Some(factors(&net, "both", k));
            evaluate(cfg, net.model(None)?, &format!("redraw-{k}"), true)?;
        }
    }
    Ok(())
}

#[test]
fn matched_means_both_signs_and_fixed_ports() -> TokenResult<()> {
    let cfg = config("16292", "3")?;
    let net = initial(cfg, PRIMARY)?;
    let old = net.cell_memory.as_ref().unwrap();
    let second = factors(&net, "both", 1);
    let model = net.model(None)?;
    assert_ne!(*old, second);
    for mode in ["e", "i", "both"] {
        let v = factors(&net, mode, 0);
        assert!(v[..2 * WIDTH].iter().all(|&x| x == BASE));
        for sign in [Polarity::Excitatory, Polarity::Inhibitory] {
            let mut observed = Vec::new();
            for (i, &value) in v.iter().enumerate().skip(2 * WIDTH) {
                let id = NeuronId(i as u64);
                if net.graph.neuron(id).unwrap().polarity() != sign {
                    continue;
                }
                let active = mode == "both" || (mode == "e") == (sign == Polarity::Excitatory);
                assert_eq!(value, if active { old[i] } else { BASE });
                let offset = model
                    .execution()
                    .continuous_memory_offsets()
                    .get(&id)
                    .copied()
                    .unwrap_or_default();
                assert!((BASE + offset - old[i]).abs() < 1e-6);
                observed.push(value);
            }
            let average = observed.iter().copied().sum::<f32>() / observed.len() as f32;
            assert!((average - BASE).abs() < 1e-6);
        }
    }
    Ok(())
}
