//! Test the same complementary source selection used in the spiking model.
//! Interventions affect only real graph edges; outputs remain direct.
use super::*;

const GAIN: f32 = 1. / 16.;

fn learn(seed: u64, shift: usize, group: usize, gain: f32) -> TokenResult<Development> {
    let mut net = Setting::parse("60/50/1")?.build(seed, shift)?;
    let none = [None; WIDTH];
    for epoch in 0..1024 {
        net.pause = SCHEDULE[epoch % SCHEDULE.len()];
        if group == 1 {
            net.scheduled_epoch(epoch, 32)?;
        } else if epoch < 32 * CAPACITY && epoch.is_multiple_of(32 * group) {
            net.group_epoch(group, gain)?;
        } else {
            net.epoch(0, Some(&none))?;
        }
    }
    Ok(net)
}

fn order(seed: u64) -> Vec<usize> {
    let mut cases = (0..16).cycle().take(256).collect::<Vec<_>>();
    let mut rng = SplitMix64::new(910000 + seed);
    for n in (1..cases.len()).rev() {
        let i = (rng.next_u64() % (n as u64 + 1)) as usize;
        cases.swap(i, n);
    }
    cases
}

fn contacts(model: &NeuralTokenModel) -> String {
    let g = model.execution().network();
    g.synapses()
        .filter(|e| e.id().get() >= FIRST)
        .map(|e| {
            let sign = if g.neuron(e.pre()).unwrap().polarity() == Polarity::Excitatory {
                "E"
            } else {
                "I"
            };
            format!(
                "{}:{}:{}:{sign}:{}:{}",
                e.id().get() - FIRST,
                e.pre().get(),
                e.post().get(),
                e.weight().get(),
                u8::from(e.is_enabled())
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn evaluate(cfg: Config, model: NeuralTokenModel, arm: &str) -> TokenResult<()> {
    measure(cfg, model, arm, false)
}

pub(super) fn measure(
    cfg: Config,
    mut model: NeuralTokenModel,
    arm: &str,
    clear: bool,
) -> TokenResult<()> {
    let edges = contacts(&model);
    let mut stream = model.activity_stream(&[1.], crate::signed_trace()?)?;
    let inputs = cases(cfg.shift);
    let mut order_log = String::new();
    let mut choices = String::new();
    'sequence: for code in order(cfg.seed) {
        let case = &inputs[code / 4];
        order_log.push(char::from_digit(code as u32, 16).unwrap());
        advance(&mut stream, Some(case[0]), T, clear, None)?;
        advance(&mut stream, None, GAPS[code % 4], clear, None)?;
        advance(&mut stream, Some(case[1]), T, clear, None)?;
        for _ in 0..2 {
            let y = winner(&stream.observe()?.logits);
            choices.push(char::from(b'0' + y as u8));
            if y == WIDTH {
                break 'sequence;
            }
            advance(&mut stream, Some(y), T, clear, None)?;
        }
    }
    println!(
        "{}\t{}\t{arm}\t{order_log}\t{choices}\t{}\t{edges}",
        cfg.seed,
        cfg.shift,
        stream.ticks()
    );
    Ok(())
}

pub(in super::super::super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d] = args else {
        return Err("expected complementary SEED SHIFT".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    if !(16006..=16025).contains(&seed) || shift > 1 {
        return Err("invalid transfer split".into());
    }
    println!("seed\tshift\tarm\torder\tchoices\tticks\tedges");
    for (arm, group, gain) in [
        ("single", 1, 0.),
        ("plain-4", 4, 0.),
        ("local-4", 4, GAIN),
        ("plain-16", 16, 0.),
        ("local-16", 16, GAIN),
    ] {
        let net = learn(seed, shift, group, gain)?;
        evaluate(net.cfg, net.model(None)?, arm)?;
        if arm == "local-16" {
            for (name, p) in [
                ("block-e", Polarity::Excitatory),
                ("block-i", Polarity::Inhibitory),
            ] {
                evaluate(net.cfg, net.model(Some(p))?, name)?;
            }
            for i in 0..4 {
                let (g, _) = transfer::permute(&net, i)?;
                evaluate(net.cfg, net.with_graph(g)?, &format!("permuted-{i}"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn paired_singletons_match_and_many_never_exceed_capacity() -> TokenResult<()> {
    let original = Setting::parse("60/50/1")?;
    let mut a = original.build(15980, 1)?;
    let mut b = original.build(15980, 1)?;
    for n in 0..4 {
        a.pause = SCHEDULE[n];
        b.pause = a.pause;
        a.epoch(0, None)?;
        b.group_epoch(1, GAIN)?;
        assert_eq!(contacts(&a.model(None)?), contacts(&b.model(None)?));
        assert_eq!(a.offsets, b.offsets);
    }
    b.group_epoch(CAPACITY, GAIN)?;
    b.group_epoch(CAPACITY, GAIN)?;
    assert!(
        b.pools
            .iter()
            .all(|p| p.iter().filter(|p| p.edge.is_some()).count() <= CAPACITY)
    );
    let mut counts = [0; 16];
    for k in order(15980) {
        counts[k] += 1;
    }
    assert_eq!(counts, [16; 16]);
    Ok(())
}
