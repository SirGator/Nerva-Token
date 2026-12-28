//! Exposure schedules are deliberately external to the learning rule.
//! Input/output identities, the learner and number of pairs stay fixed.
use super::*;
use complementary::measure;

struct Plan<'a> {
    setting: Setting,
    carry: bool,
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
            carry: reset == "carry",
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
        net.carry = self.carry;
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
    net.carry = true;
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
