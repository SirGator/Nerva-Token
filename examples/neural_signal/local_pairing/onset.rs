//! Test the first sentence from rest independently of long unassisted
//! trajectories. No held-out pair is supplied during profile selection.
use super::*;
#[path = "balance.rs"]
mod balance;
#[path = "flow.rs"]
mod flow;
#[path = "ranking.rs"]
mod ranking;

#[derive(Clone, Copy)]
enum Exposure {
    Fixed(usize),
    Mixed(usize),
    Early,
    Late,
}

impl Exposure {
    fn parse(name: &str) -> TokenResult<Self> {
        Ok(match name {
            "early" => Self::Early,
            "late" => Self::Late,
            "mix1" => Self::Mixed(1),
            "mix2" => Self::Mixed(2),
            "mix4" => Self::Mixed(4),
            "1" | "4" | "8" | "12" | "24" => Self::Fixed(name.parse()?),
            _ => return Err("unknown exposure".into()),
        })
    }

    fn width(self, n: usize) -> usize {
        let single = match self {
            Self::Fixed(k) => return k,
            Self::Mixed(k) => (n + n / 8) % 8 < k,
            Self::Early => n < 64,
            Self::Late => n >= 64,
        };
        if single { 1 } else { 24 }
    }
}

fn fit(cfg: Config, arm: &str, controls: bool) -> TokenResult<(Development, Option<Development>)> {
    let (name, rule) = arm.split_once('-').ok_or("expected GROUP-signed|old")?;
    let schedule = Exposure::parse(name)?;
    let init = || -> TokenResult<Development> {
        let mut net = learning(cfg, N - 2 * WIDTH, 1.)?;
        net.scale = Some(0.5);
        net.writing = match rule {
            "signed" => crate::signed_trace()?,
            "old" => trace()?,
            _ => return Err("unknown training rule".into()),
        };
        Ok(net)
    };
    develop(cfg.seed, schedule, controls, init)
}

fn develop(
    seed: u64,
    schedule: Exposure,
    controls: bool,
    init: impl Fn() -> TokenResult<Development>,
) -> TokenResult<(Development, Option<Development>)> {
    let mut net = init()?;
    let mut random = controls.then(init).transpose()?;
    let mut rng = SplitMix64::new(920000 + seed);
    let mut other_rng = SplitMix64::new(920000 + seed);
    for n in 0..LONG {
        net.history = History::Window(std::num::NonZeroUsize::new(schedule.width(n)).unwrap());
        net.shuffle_rows(&mut rng);
        let signs = net.scheduled_epoch(n, 4)?;
        if let Some(other) = &mut random {
            other.history = net.history;
            other.shuffle_rows(&mut other_rng);
            assert_eq!(other.epoch(0, Some(&signs))?, signs);
        }
    }
    Ok((net, random))
}

fn evaluate(cfg: Config, model: NeuralTokenModel, arm: &str, held: bool) -> TokenResult<()> {
    evaluate_after(cfg, model, arm, held, 0)
}

fn evaluate_after(
    cfg: Config,
    model: NeuralTokenModel,
    arm: &str,
    held: bool,
    quiet: u32,
) -> TokenResult<()> {
    println!("{}", measurements(cfg, model, arm, held, quiet)?);
    Ok(())
}

fn measurements(
    cfg: Config,
    model: NeuralTokenModel,
    arm: &str,
    held: bool,
    quiet: u32,
) -> TokenResult<String> {
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    measure_frozen(cfg, &mut frozen, arm, held, quiet)
}

fn measure_frozen(
    cfg: Config,
    frozen: &mut NeuralTokenInference,
    arm: &str,
    held: bool,
    quiet: u32,
) -> TokenResult<String> {
    let mut session = frozen.session(crate::signed_trace()?)?;
    let free = shuffled(940000 + cfg.seed, 8);
    let paired = free.iter().map(|x| x + 8).collect::<Vec<_>>();
    let mut log = String::new();
    for (codes, cold) in [
        ((0..8).collect::<Vec<_>>(), true),
        ((8..16).collect(), true),
        (free, false),
        (paired, false),
        (order(cfg.seed), false),
    ] {
        let (tasks, events, ticks) = trajectory(
            &mut session,
            cfg.seed,
            &codes,
            held,
            cold,
            arm == "no-write",
            quiet,
        )?;
        log.push_str(&format!("\t{tasks}\t{events}\t{ticks}"));
    }
    drop(session);
    Ok(format!(
        "{}\t{}\t{arm}\t{}{log}\t{}",
        cfg.seed,
        cfg.shift,
        u8::from(held),
        trainer::graph_contacts(frozen.execution().network())
    ))
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [cmd, tail @ ..] = args {
        match cmd.as_str() {
            "flow" => return flow::run(tail),
            "balance" => return balance::run(tail),
            "ranking" => return ranking::run(tail),
            _ => {}
        }
    }
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected onset SEED SHIFT GROUP-signed|old [controls|save FILE]".into());
    };
    let cfg = config(s, d)?;
    let held = (16118..=16137).contains(&cfg.seed);
    let controls = matches!(opts,[flag] if flag=="controls");
    let file = match opts {
        [] if (16112..=16117).contains(&cfg.seed) || held => None,
        [_] if controls && held => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid onset split or mode".into()),
    };
    let (net, random) = fit(cfg, arm, controls)?;
    if let Some(path) = file {
        return crate::words::save(path.as_ref(), &net.model(None)?, &vocabulary());
    }
    output(&net, random, arm, held)
}

fn header() {
    println!("{}", fields());
}

fn fields() -> String {
    let header = ["single", "pair", "free", "given", "mixed"]
        .iter()
        .map(|v| format!("\t{v}_order\t{v}_events\t{v}_ticks"))
        .collect::<String>();
    format!("seed\tshift\tarm\theld{header}\tedges")
}

fn output(
    net: &Development,
    random: Option<Development>,
    arm: &str,
    held: bool,
) -> TokenResult<()> {
    let cfg = net.cfg;
    header();
    evaluate(cfg, net.model(None)?, arm, held)?;
    if let Some(other) = random {
        evaluate(cfg, other.model(None)?, "random", true)?;
        evaluate(cfg, net.model(None)?, "no-write", true)?;
        evaluate(cfg, net.model(Some(Polarity::Excitatory))?, "block-e", true)?;
        evaluate(cfg, net.model(Some(Polarity::Inhibitory))?, "block-i", true)?;
        for i in 0..4 {
            let (g, _) = permute(net, i)?;
            evaluate(cfg, net.with_graph(g)?, &format!("permuted-{i}"), true)?;
        }
    }
    Ok(())
}

#[test]
fn the_group_schedule_is_balanced_and_the_modal_split_disjoint() -> TokenResult<()> {
    for k in [1, 2, 4] {
        let p = Exposure::parse(&format!("mix{k}"))?;
        assert_eq!((0..256).filter(|&n| p.width(n) == 1).count(), 32 * k);
        assert_eq!(
            (0..64).step_by(4).filter(|&n| p.width(n) == 1).count(),
            2 * k
        );
    }
    for seed in 16112..=16137 {
        let cfg = config(&seed.to_string(), "0")?;
        let rows = sentences(cfg, false);
        for i in 0..8 {
            assert_eq!(
                rows.iter().find(|r| r[0] == i).unwrap()[1],
                modal(seed, i, false)
            );
            assert_ne!(modal(seed, i, false), modal(seed, i, true));
        }
    }
    Ok(())
}
