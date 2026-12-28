//! Same stimulus duration during local learning and autoregressive inference.
use super::*;
#[path = "contrast.rs"]
mod contrast;

fn timing(arm: &str) -> TokenResult<(Profile, u32)> {
    let (ticks, profile) = arm.split_once('-').ok_or("expected TICKS-PROFILE")?;
    let ticks = ticks.parse()?;
    let (_, setting) = profile.split_once('/').ok_or("missing profile")?;
    if !(3..=6).contains(&ticks)
        || !matches!(setting, "3/3/3/3/0/0" | "3/1/3/3/0/0" | "3/1/17/1/1/1")
    {
        return Err("unplanned duration or profile".into());
    }
    Ok((Profile::parse(profile)?, ticks))
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [cmd, tail @ ..] = args
        && cmd == "contrast"
    {
        return contrast::run(tail);
    }
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected duration SEED SHIFT TICKS-PROFILE [controls|save FILE]".into());
    };
    let cfg = config(s, d)?;
    let (profile, ticks) = timing(arm)?;
    let held = (16252..=16271).contains(&cfg.seed);
    let controls = matches!(opts, [flag] if flag=="controls");
    let file = match opts {
        [] if (16246..=16251).contains(&cfg.seed) || held => None,
        [_] if controls && held => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid duration split or mode".into()),
    };
    let (net, random) = develop(cfg.seed, profile.schedule, controls, || {
        let mut net = profile.initial(cfg)?;
        net.ticks = ticks;
        Ok(net)
    })?;
    if let Some(path) = file {
        return crate::words::save(path.as_ref(), &net.model(None)?, &vocabulary());
    }
    output(&net, random, arm, held)
}

#[test]
fn the_exported_graph_drives_each_receptor_for_the_trained_duration() -> TokenResult<()> {
    for s in [
        "2-24/3/3/3/3/0/0",
        "7-mix2/3/1/17/1/1/1",
        "4-24/3/3/3/3/0/1",
    ] {
        assert!(timing(s).is_err());
    }
    for t in 3..=6 {
        let (p, steps) = timing(&format!("{t}-mix2/3/1/3/3/0/0"))?;
        let mut net = p.initial(config("16246", "0")?)?;
        net.ticks = steps;
        net.scheduled_epoch(0, 4)?;
        let state = net.model(None)?.inference_checkpoint()?;
        let mut frozen = NeuralTokenInference::from_checkpoint(&state)?;
        let mut session = frozen.session(crate::signed_trace()?)?;
        let (_, _, elapsed) = trajectory(&mut session, 16246, &[8], false, false, false, 0)?;
        assert!(elapsed >= 2 * t && elapsed <= 4 * t && elapsed % t == 0);
    }
    Ok(())
}
