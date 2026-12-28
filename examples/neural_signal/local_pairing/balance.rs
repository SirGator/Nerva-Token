//! Separate the paired response gain at contacts from the setpoint gain
//! for intrinsic currents. No coefficient depends on a word or position.
use super::*;

#[derive(Clone, Copy)]
struct Profile {
    schedule: Exposure,
    paired: f32,
    mean: f32,
}

impl Profile {
    fn parse(name: &str) -> TokenResult<Self> {
        let v = name.split('/').collect::<Vec<_>>();
        let [
            course @ ("4" | "8" | "24" | "mix2"),
            c @ ("0.5" | "1"),
            a @ ("0" | "0.125" | "0.25" | "0.5" | "1"),
        ] = v[..]
        else {
            return Err("expected COURSE/PAIRED/MEAN".into());
        };
        Ok(Self {
            schedule: Exposure::parse(course)?,
            paired: c.parse()?,
            mean: a.parse()?,
        })
    }

    fn initial(self, cfg: Config) -> TokenResult<Development> {
        let mut net = learning(cfg, N - 2 * WIDTH, self.paired)?;
        net.scale = Some(self.mean);
        Ok(net)
    }
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected balance SEED SHIFT PROFILE [controls|save FILE]".into());
    };
    let cfg = config(s, d)?;
    let profile = Profile::parse(arm)?;
    let screen = (16174..=16179).contains(&cfg.seed);
    let held = (16180..=16199).contains(&cfg.seed);
    let controls = matches!(opts,[flag] if flag=="controls");
    let file = match opts {
        [] if held || screen => None,
        [_] if controls && held => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid current study split or mode".into()),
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
fn the_current_setpoint_does_not_change_the_first_contact_evidence() -> TokenResult<()> {
    let cfg = config("16174", "3")?;
    let mut a = Profile::parse("24/1/0")?.initial(cfg)?;
    let mut b = Profile::parse("24/1/0.5")?.initial(cfg)?;
    let mut c = Profile::parse("24/0.5/0.5")?.initial(cfg)?;
    for model in [&mut a, &mut b, &mut c] {
        model.history = History::Full;
    }
    assert_eq!(a.collect(0)?.contacts, b.collect(0)?.contacts);
    assert_ne!(b.collect(0)?.contacts, c.collect(0)?.contacts);
    for model in [&mut a, &mut b, &mut c] {
        model.scheduled_epoch(0, 4)?;
    }
    assert_ne!(a.offsets, b.offsets);
    assert_eq!(b.offsets, c.offsets);
    assert_eq!(
        trainer::contacts(&a.model(None)?),
        trainer::contacts(&b.model(None)?)
    );
    Ok(())
}
