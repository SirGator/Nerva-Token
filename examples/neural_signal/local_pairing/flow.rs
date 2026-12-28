//! Change existing outgoing gains per source region. No extra inference
//! state, token code, task mask or output transformation.
use super::*;
#[path = "duration.rs"]
mod duration;
#[path = "joint.rs"]
mod joint;
#[path = "level.rs"]
mod level;
#[path = "rest.rs"]
mod rest;
#[path = "timescales.rs"]
mod timescales;
use nerva::runtime::iterative::RoutingConfig;

#[derive(Clone, Copy)]
struct Profile {
    schedule: Exposure,
    gains: [u32; 4],
    steep: bool,
    released: bool,
}

impl Profile {
    fn parse(name: &str) -> TokenResult<Self> {
        let v = name.split('/').collect::<Vec<_>>();
        let [
            course @ ("24" | "mix2"),
            input @ ("3" | "17"),
            e @ ("1" | "3"),
            i @ ("3" | "17"),
            feedback @ ("1" | "3"),
            gate @ ("0" | "1"),
            signal @ ("0" | "1"),
        ] = v[..]
        else {
            return Err("expected COURSE/INPUT/E/I/FEEDBACK/GATE/SIGNAL".into());
        };
        Ok(Self {
            schedule: Exposure::parse(course)?,
            gains: [input.parse()?, e.parse()?, i.parse()?, feedback.parse()?],
            steep: gate == "1",
            released: signal == "1",
        })
    }

    fn initial(self, cfg: Config) -> TokenResult<Development> {
        let mut net = learning(Config { gain: 1, ..cfg }, N - 2 * WIDTH, 1.)?;
        let [input, e, i, feedback] = self.gains;
        net.scale_regions(input, e, i, feedback)?;
        if self.steep {
            net.routing = RoutingConfig::soft(-2., 16.);
        }
        net.use_release = self.released;
        net.scale = Some(0.5);
        Ok(net)
    }
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [cmd, tail @ ..] = args {
        match cmd.as_str() {
            "rest" => return rest::run(tail),
            "timescales" => return timescales::run(tail),
            "level" => return level::run(tail),
            "joint" => return joint::run(tail),
            "duration" => return duration::run(tail),
            _ => {}
        }
    }
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected flow SEED SHIFT PROFILE [controls|save FILE]".into());
    };
    let cfg = config(s, d)?;
    let profile = Profile::parse(arm)?;
    let screen = (16138..=16143).contains(&cfg.seed) && profile.steep == profile.released;
    let held = (16144..=16163).contains(&cfg.seed);
    let controls = matches!(opts,[flag] if flag=="controls");
    let file = match opts {
        [] if held || screen => None,
        [_] if controls && held => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid flow split or mode".into()),
    };
    let (net, random) = develop(cfg.seed, profile.schedule, controls, || {
        profile.initial(cfg)
    })?;
    if let Some(path) = file {
        return crate::words::save(path.as_ref(), &net.model(None)?, &vocabulary());
    }
    output(&net, random, arm, held)
}

#[test]
fn uniform_seed_reproduces_the_original_graph_and_first_growth() -> TokenResult<()> {
    let cfg = config("16138", "3")?;
    let mut original = learning(cfg, N - 2 * WIDTH, 1.)?;
    original.scale = Some(0.5);
    let mut same = Profile::parse("24/3/3/3/3/0/0")?.initial(cfg)?;
    for s in original.graph.synapses() {
        let other = same.graph.synapse(s.id()).unwrap();
        assert_eq!(
            (s.pre(), s.post(), s.weight()),
            (other.pre(), other.post(), other.weight())
        );
    }
    for net in [&mut original, &mut same] {
        net.history = History::Full;
        net.scheduled_epoch(0, 4)?;
    }
    assert_eq!(original.offsets, same.offsets);
    assert_eq!(
        trainer::contacts(&original.model(None)?),
        trainer::contacts(&same.model(None)?)
    );
    assert!(same.scale_regions(3, 3, 3, 3).is_err());
    Ok(())
}
