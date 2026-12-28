//! Exposure schedules are deliberately external to the learning rule.
//! Input/output identities, the learner and number of pairs stay fixed.
use super::*;
use complementary::measure;
use trainer::History;
#[path = "imprint.rs"]
mod imprint;

struct Plan<'a> {
    setting: Setting,
    history: History,
    timing: &'a str,
    signed: bool,
}

impl<'a> Plan<'a> {
    fn parse(name: &'a str) -> TokenResult<Self> {
        let fields = name.split('-').collect::<Vec<_>>();
        let [
            cells @ ("60/50" | "75/30" | "75/50" | "90/30"),
            reset @ ("reset" | "carry"),
            timing @ ("all" | "rotate" | "cue"),
            writing @ ("signed" | "old"),
        ] = fields[..]
        else {
            return Err("expected CELLS-reset|carry-all|rotate|cue-signed|old".into());
        };
        Ok(Self {
            setting: Setting::parse(&format!("{cells}/1"))?,
            history: if reset == "carry" {
                History::Full
            } else {
                History::Reset
            },
            timing,
            signed: writing == "signed",
        })
    }

    fn schedule(&self, n: usize) -> Vec<Vec<u32>> {
        let gap = SCHEDULE[n % SCHEDULE.len()];
        (0..4)
            .map(|row| {
                let mut pauses = vec![0; 3];
                match self.timing {
                    "all" => pauses.fill(gap),
                    "rotate" => pauses[(n / SCHEDULE.len() + row) % 3] = gap,
                    "cue" => pauses[0] = gap,
                    _ => unreachable!(),
                }
                pauses
            })
            .collect()
    }

    fn fit(&self, seed: u64, shift: usize) -> TokenResult<Development> {
        let mut net = self.setting.build(seed, shift)?;
        net.history = self.history;
        if self.signed {
            net.writing = crate::signed_trace()?;
        }
        let mut rng = SplitMix64::new(920000 + seed);
        for n in 0..1024 {
            net.shuffle_rows(&mut rng);
            net.spacing = Some(self.schedule(n));
            net.scheduled_epoch(n, 32)?;
        }
        Ok(net)
    }
}

pub(in super::super::super) fn run(args: &[String]) -> TokenResult<()> {
    if let [cmd, tail @ ..] = args {
        match cmd.as_str() {
            "boundary" => return boundary(tail),
            "imprint" => return imprint::run(tail),
            _ => {}
        }
    }
    let [s, d, name, opts @ ..] = args else {
        return Err("expected context SEED SHIFT PLAN [controls]".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    let controls = matches!(opts,[c] if c=="controls");
    let plan = Plan::parse(name)?;
    if shift > 1
        || !(16026..=16051).contains(&seed)
        || (seed < 16032 && (!plan.signed || controls))
        || (!opts.is_empty() && !controls)
    {
        return Err("invalid history split".into());
    }
    let trained = plan.fit(seed, shift)?;
    println!("seed\tshift\tarm\torder\tchoices\tticks\tedges");
    measure(trained.cfg, trained.model(None)?, name, false)?;
    if controls {
        measure(trained.cfg, trained.model(None)?, "clear", true)?;
        for (arm, sign) in [
            ("block-e", Polarity::Excitatory),
            ("block-i", Polarity::Inhibitory),
        ] {
            measure(trained.cfg, trained.model(Some(sign))?, arm, false)?;
        }
        for i in 0..4 {
            let (g, _) = transfer::permute(&trained, i)?;
            measure(
                trained.cfg,
                trained.with_graph(g)?,
                &format!("permuted-{i}"),
                false,
            )?;
        }
    }
    Ok(())
}

#[test]
fn the_clock_and_restart_change_neither_pair_count_nor_ports() -> TokenResult<()> {
    let setup = Plan::parse("60/50-carry-rotate-signed")?;
    let mut net = setup.setting.build(16026, 0)?;
    net.spacing = Some(setup.schedule(1));
    net.shuffle_rows(&mut SplitMix64::new(42));
    let before = net.collect(0)?;
    net.history = History::Full;
    let after = net.collect(0)?;
    assert_ne!(before.contacts, after.contacts);
    for w in [before, after] {
        assert!(
            w.contacts
                .iter()
                .flatten()
                .all(|e| e.evidence().samples() == 12)
        );
    }
    net.spacing.as_mut().unwrap()[0].pop();
    assert!(net.collect(0).is_err());
    let schedule = |name| -> TokenResult<u32> {
        let p = Plan::parse(name)?;
        Ok((0..1024).flat_map(|n| p.schedule(n)).flatten().sum())
    };
    assert_eq!(schedule("60/50-carry-cue-signed")?, 8192);
    assert_eq!(schedule("60/50-carry-rotate-signed")?, 8192);
    assert_eq!(schedule("60/50-carry-all-old")?, 24576);
    Ok(())
}

fn boundary(args: &[String]) -> TokenResult<()> {
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected boundary SEED SHIFT ARM [save FILE]".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    let save = match opts {
        [] if (16052..=16071).contains(&seed) => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid training history run".into()),
    };
    if shift > 1 {
        return Err("invalid dictionary".into());
    }
    let mut plan = Plan::parse("75/50-carry-all-signed")?;
    plan.history = match arm.as_str() {
        "full" => History::Full,
        "activity" => History::Activity,
        "trace" => History::Trace,
        "reset" => History::Reset,
        "erase" => History::Erase,
        _ => return Err("unknown training intervention".into()),
    };
    let trained = plan.fit(seed, shift)?;
    if let Some(file) = save {
        return crate::words::save(
            file.as_ref(),
            &trained.model(None)?,
            &SYMBOLS.map(str::to_string),
        );
    }
    println!("seed\tshift\tarm\torder\tchoices\tticks\tedges");
    measure(trained.cfg, trained.model(None)?, arm, false)?;
    measure(
        trained.cfg,
        trained.model(None)?,
        &format!("{arm}-clear"),
        true,
    )
}

#[test]
fn history_changes_only_after_the_first_complete_sentence() -> TokenResult<()> {
    let cfg = Plan::parse("75/50-carry-all-signed")?;
    let mut net = cfg.setting.build(16052, 1)?;
    net.writing = crate::signed_trace()?;
    net.spacing = Some(cfg.schedule(1));
    let mut windows = Vec::new();
    for history in [
        History::Full,
        History::Reset,
        History::Activity,
        History::Trace,
        History::Erase,
    ] {
        net.history = history;
        let w = net.collect(0)?;
        assert!(
            w.contacts
                .iter()
                .flatten()
                .all(|e| e.evidence().samples() == 12)
        );
        assert_eq!(net.collect(0)?.contacts, w.contacts);
        for old in &windows {
            assert_ne!(old, &w.contacts);
        }
        windows.push(w.contacts);
    }
    let mut model = net.model(None)?;
    let mut stream = model.activity_stream(&[1.], net.writing)?;
    for intervention in [
        History::Activity,
        History::Trace,
        History::Full,
        History::Erase,
        History::Reset,
    ] {
        stream.tick(Some(0))?;
        intervention.before(&mut stream, 0)?;
        assert_eq!(stream.ticks(), 0);
        assert!(stream.execution().outputs().iter().all(|&x| x == 0.));
    }
    Ok(())
}
