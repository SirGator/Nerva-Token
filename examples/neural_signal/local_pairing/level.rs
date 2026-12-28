//! Only prospective contacts retain part of the mean activity.
//! Already grown links and intrinsic current still use their original rules.
use super::*;

fn initial(cfg: Config, arm: &str) -> TokenResult<Development> {
    let (profile, code) = arm.split_once('/').ok_or("expected PROFILE/DIVISOR")?;
    let profile = match profile {
        "uniform" => "mix2/3/3/3/3/0/0",
        "steep" => "mix2/3/1/17/1/1/1",
        _ => return Err("invalid level profile".into()),
    };
    let mut net = Profile::parse(profile)?.initial(cfg)?;
    net.recruitment_level = match code.parse::<u32>()? {
        0 => 0.,
        d @ (1 | 2 | 4 | 8 | 16 | 32 | 64 | 256) => 1. / d as f32,
        _ => return Err("invalid level divisor".into()),
    };
    Ok(net)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected level SEED SHIFT PROFILE/DIVISOR [controls|save FILE]".into());
    };
    let cfg = config(s, d)?;
    let held = (16318..=16337).contains(&cfg.seed);
    let controls = matches!(opts,[flag] if flag=="controls");
    let file = match opts {
        [] if (16312..=16317).contains(&cfg.seed) || held => None,
        [_] if controls && held => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid level split or mode".into()),
    };
    let (net, random) = develop(cfg.seed, Exposure::Mixed(2), controls, || initial(cfg, arm))?;
    if let Some(path) = file {
        return crate::words::save(path.as_ref(), &net.model(None)?, &vocabulary());
    }
    output(&net, random, arm, held)
}

#[test]
fn level_only_affects_source_recruitment() -> TokenResult<()> {
    let cfg = config("16312", "0")?;
    let mut zero = initial(cfg, "uniform/0")?;
    let mut raw = initial(cfg, "uniform/1")?;
    let mut natural = initial(cfg, "uniform/1")?;
    zero.epoch(0, None)?;
    raw.matched_epoch(&zero)?;
    natural.epoch(0, None)?;
    assert_eq!(zero.offsets, raw.offsets);
    assert_eq!(
        trainer::contacts(&zero.model(None)?),
        trainer::contacts(&raw.model(None)?)
    );
    assert_ne!(
        trainer::contacts(&zero.model(None)?),
        trainer::contacts(&natural.model(None)?)
    );
    Ok(())
}
