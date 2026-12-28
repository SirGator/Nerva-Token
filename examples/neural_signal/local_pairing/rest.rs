//! Evolve the same trained graph from silence before the first stimulus.
//! Neither a word nor a desired response is supplied on these ticks.
use super::*;

const STARTS: [u32; 10] = [0, 1, 2, 3, 4, 6, 9, 12, 24, 48];

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm] = args else {
        return Err("expected rest SEED SHIFT PROFILE".into());
    };
    let cfg = config(s, d)?;
    let held = (16226..=16245).contains(&cfg.seed);
    let Some((_, pattern)) = arm.split_once('/') else {
        return Err("missing regional profile".into());
    };
    if (!held && !(16220..=16225).contains(&cfg.seed))
        || !matches!(pattern, "3/3/3/3/0/0" | "3/1/3/3/0/0" | "3/1/17/1/1/1")
    {
        return Err("unplanned starting profile or split".into());
    }
    let profile = Profile::parse(arm)?;
    let (net, _) = develop(cfg.seed, profile.schedule, false, || profile.initial(cfg))?;
    header();
    for quiet in STARTS {
        evaluate_after(
            net.cfg,
            net.model(None)?,
            &format!("{arm}-{quiet}"),
            held,
            quiet,
        )?;
    }
    Ok(())
}

#[test]
fn quiet_time_only_advances_at_an_actual_restart() -> TokenResult<()> {
    let cfg = config("16220", "0")?;
    let profile = Profile::parse("24/3/1/17/1/1/1")?;
    let mut net = profile.initial(cfg)?;
    for _ in 0..5 {
        net.epoch(0, None)?;
    }
    let model = net.model(None)?;
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut session = frozen.session(crate::signed_trace()?)?;
    for quiet in [0, 2, 9] {
        let (_, cold, t1) = trajectory(&mut session, cfg.seed, &[8, 9], false, true, false, quiet)?;
        let (_, live, t2) =
            trajectory(&mut session, cfg.seed, &[8, 9], false, false, false, quiet)?;
        assert_eq!(&cold[..4], &live[..4]);
        assert_eq!(t1, 24 + 2 * u64::from(quiet));
        assert_eq!(t2, 24 + u64::from(quiet));
    }
    Ok(())
}
