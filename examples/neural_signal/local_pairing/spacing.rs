//! Leave the same contact update active between opportunities for growth.
use super::*;

#[derive(Clone, Copy)]
struct Setting {
    interval: usize,
    paired: f32,
    mean: f32,
}
impl Setting {
    fn new(interval: &str, c: &str, a: &str) -> TokenResult<Self> {
        let interval = interval.parse()?;
        let paired = c.parse()?;
        let mean = a.parse()?;
        if ![1, 2, 4, 8, 12, 16].contains(&interval)
            || ![0.5, 1.].contains(&paired)
            || ![0., 0.1, 0.25, 0.5].contains(&mean)
        {
            return Err("invalid growth parameters".into());
        }
        Ok(Self {
            interval,
            paired,
            mean,
        })
    }

    fn name(self) -> String {
        format!("{}/{}/{}", self.interval, self.paired, self.mean)
    }

    fn start(self, cfg: Config) -> TokenResult<Development> {
        let mut net = learning(cfg, N - 2 * WIDTH, self.paired)?;
        net.scale = Some(self.mean);
        Ok(net)
    }

    fn train(self, cfg: Config, controls: bool) -> TokenResult<(Development, Option<Development>)> {
        let mut local = self.start(cfg)?;
        let mut random = if controls {
            Some(self.start(cfg)?)
        } else {
            None
        };
        for n in 0..LONG {
            let signs = advance(&mut local, n, self.interval)?;
            if let Some(other) = random.as_mut() {
                assert_eq!(other.epoch(0, Some(&signs))?, signs);
            }
        }
        Ok((local, random))
    }
}

fn advance(net: &mut Development, n: usize, interval: usize) -> TokenResult<Vec<Option<Polarity>>> {
    // An empty proposal schedule keeps every observation and weight update.
    if n.is_multiple_of(interval) {
        net.epoch(0, None)
    } else {
        net.epoch(0, Some(&[None; WIDTH]))
    }
}

fn report(cfg: Config, name: &str, model: NeuralTokenModel, test: bool) -> TokenResult<()> {
    let mut counts = [0usize; 4];
    let net = model.execution().network();
    for syn in net.synapses().filter(|s| s.id().get() >= FIRST) {
        let sign = usize::from(net.neuron(syn.pre()).unwrap().polarity() == Polarity::Inhibitory);
        counts[sign] += 1;
        counts[sign + 2] += usize::from(syn.is_enabled() && syn.weight() != Weight::ZERO);
    }
    let extra = counts.iter().map(|n| format!("\t{n}")).collect::<String>();
    measure(cfg, name, model, test, &extra)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, interval, c, a, mode, tail @ ..] = args else {
        return Err(
            "expected spacing SEED SHIFT INTERVAL GAIN MEAN (grid|single|controls|save FILE)"
                .into(),
        );
    };
    let cfg = config(s, d)?;
    let setting = Setting::new(interval, c, a)?;
    match (mode.as_str(), tail) {
        ("grid", []) if (15721..=15725).contains(&cfg.seed) => {}
        ("single" | "controls", []) if (15726..=15745).contains(&cfg.seed) => {}
        ("save", [file]) => {
            let (net, _) = setting.train(cfg, false)?;
            return crate::words::save(file.as_ref(), &net.model(None)?, &vocabulary());
        }
        _ => return Err("invalid timing study mode or seed".into()),
    }
    let (mut local, random) = setting.train(cfg, mode == "controls")?;
    println!(
        "seed\tshift\tarm\tunseen\trow\tmodal\ttarget\tfirst\tsecond\tthird\te\ti\tlive_e\tlive_i"
    );
    report(cfg, &setting.name(), local.model(None)?, mode != "grid")?;
    if let Some(random) = random {
        report(cfg, "random", random.model(None)?, true)?;
        report(cfg, "no-write", local.model(None)?, true)?;
        report(
            cfg,
            "block-e",
            local.model(Some(Polarity::Excitatory))?,
            true,
        )?;
        report(
            cfg,
            "block-i",
            local.model(Some(Polarity::Inhibitory))?,
            true,
        )?;
        for i in 0..4 {
            let (graph, _) = permute(&local, i)?;
            report(
                cfg,
                &format!("permuted-{i}"),
                local.with_graph(graph)?,
                true,
            )?;
        }
        local.offsets.fill(0.);
        report(cfg, "zeroed", local.model(None)?, true)?;
    }
    Ok(())
}

#[test]
fn skipped_birth_still_updates_existing_weights_and_intrinsic_currents() -> TokenResult<()> {
    let params = Setting::new("4", "1", "0.5")?;
    let mut net = params.start(config("15721", "0")?)?;
    assert!(advance(&mut net, 0, 4)?.iter().any(Option::is_some));
    let weights = |n: &Development| {
        n.graph
            .synapses()
            .filter(|s| s.id().get() >= FIRST)
            .map(|s| (s.id(), s.weight()))
            .collect::<Vec<_>>()
    };
    let old = weights(&net);
    let bias = net.offsets.clone();
    for n in 1..4 {
        assert!(advance(&mut net, n, 4)?.iter().all(Option::is_none));
    }
    let next = weights(&net);
    assert_eq!(next.len(), old.len());
    assert!(old.iter().zip(&next).all(|(a, b)| a.0 == b.0));
    assert_ne!(old, next);
    assert_ne!(bias, net.offsets);
    assert!(advance(&mut net, 4, 4)?.iter().any(Option::is_some));
    assert!(weights(&net).len() > old.len());
    assert!(Setting::new("0", "1", "0.5").is_err());
    Ok(())
}
