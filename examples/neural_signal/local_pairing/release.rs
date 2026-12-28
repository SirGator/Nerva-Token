//! Compare local learning from a source activity with its gated release.
//! This does not switch off routing or traces in the forward dynamics.
use super::*;

pub(super) fn build(seed: u64, shift: usize, profile: &str) -> TokenResult<Development> {
    let parts = profile.split('/').collect::<Vec<_>>();
    let [mode, c, a, rate] = parts.as_slice() else {
        return Err("expected SOURCE/C/A/RATE".into());
    };
    let (c, a, rate) = (c.parse::<f32>()?, a.parse::<f32>()?, rate.parse::<f32>()?);
    if shift > 1
        || !matches!(*mode, "x" | "u")
        || ![(1., 0.5), (0.5, 0.5), (0.25, 0.25), (1., 1.)].contains(&(c, a))
        || ![0.003, 0.012, 0.03].contains(&rate)
    {
        return Err("invalid learning profile".into());
    }
    let mut net = mixing::Setting::parse("7/17/3/6")?.with_rate(seed, shift, rate)?;
    net.use_release = *mode == "u";
    net.paired_gain = c;
    net.scale = Some(a);
    Ok(net)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, profile, mode, limit] = args else {
        return Err("expected release SEED SHIFT PROFILE MODE EPOCHS".into());
    };
    let (seed, shift, limit) = (
        s.parse::<u64>()?,
        d.parse::<usize>()?,
        limit.parse::<usize>()?,
    );
    let sweep = mode == "curve";
    if !(sweep && limit == 1024 && (15796..=15801).contains(&seed)
        || matches!(mode.as_str(), "controls" | "single")
            && [64, 256, 1024].contains(&limit)
            && (15802..=15821).contains(&seed))
    {
        return Err("invalid release run".into());
    }
    let mut local = build(seed, shift, profile)?;
    let mut random = (mode == "controls")
        .then(|| build(seed, shift, profile))
        .transpose()?;
    header();
    for n in 0..limit {
        let birth = local.scheduled_epoch(n, 4)?;
        if let Some(other) = &mut random {
            assert_eq!(other.epoch(0, Some(&birth))?, birth);
        } else if (sweep && [64, 256, 1024].contains(&(n + 1))) || n + 1 == limit {
            evaluate(
                local.cfg,
                &format!("{profile}/{}", n + 1),
                local.model(None)?,
                &[],
            )?;
        }
    }
    if let Some(other) = random {
        controls(local, other)?;
    }
    Ok(())
}

#[test]
fn same_graph_and_observations_only_scores_change() -> TokenResult<()> {
    let x = build(15796, 0, "x/1/0.5/0.003")?;
    let u = build(15796, 0, "u/1/0.5/0.003")?;
    let mut before = Vec::new();
    let mut other = Vec::new();
    x.model(None)?.inference_checkpoint()?.write(&mut before)?;
    u.model(None)?.inference_checkpoint()?.write(&mut other)?;
    assert!(before == other);
    let raw = x.collect(0)?;
    let gated = u.collect(0)?;
    let scores = |a: &super::super::trainer::Window| {
        x.pools[0]
            .iter()
            .zip(&a.contacts[0])
            .map(|(p, e)| x.rule.score(p.sign, e.evidence()).unwrap())
            .collect::<Vec<_>>()
    };
    assert_ne!(scores(&raw), scores(&gated));
    assert!(build(15796, 1, "u/1/0.5/NaN").is_err());
    Ok(())
}
