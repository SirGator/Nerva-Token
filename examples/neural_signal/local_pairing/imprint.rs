//! Cross contact birth histories with independent local updates.
use super::*;

struct Trial {
    net: Development,
    order: SplitMix64,
    births: String,
}

impl Trial {
    fn new(plan: &Plan<'_>, seed: u64, shift: usize, history: History) -> TokenResult<Self> {
        let mut net = plan.setting.build(seed, shift)?;
        net.writing = crate::signed_trace()?;
        net.history = history;
        Ok(Self {
            net,
            order: SplitMix64::new(920000 + seed),
            births: String::new(),
        })
    }

    fn prepare(&mut self, schedule: Vec<Vec<u32>>) {
        self.net.shuffle_rows(&mut self.order);
        self.net.spacing = Some(schedule);
    }

    fn record(&mut self, n: usize, signs: &[Option<Polarity>]) {
        if n.is_multiple_of(32) {
            for sign in signs {
                self.births.push(match sign {
                    None => '-',
                    Some(Polarity::Excitatory) => 'E',
                    Some(Polarity::Inhibitory) => 'I',
                });
            }
        }
    }
}

fn crossed(seed: u64, shift: usize, epochs: usize) -> TokenResult<[Trial; 6]> {
    let plan = Plan::parse("75/50-carry-all-signed")?;
    let make = |h| Trial::new(&plan, seed, shift, h);
    let mut arms = [
        make(History::Full)?,
        make(History::Reset)?,
        make(History::Reset)?,
        make(History::Full)?,
        make(History::Full)?,
        make(History::Reset)?,
    ];
    for n in 0..epochs {
        for trial in &mut arms {
            trial.prepare(plan.schedule(n));
        }
        let [ff, rr, fr, rf, random_f, random_r] = &mut arms;
        let f = ff.net.scheduled_epoch(n, 32)?;
        let r = rr.net.scheduled_epoch(n, 32)?;
        fr.net.matched_epoch(&ff.net)?;
        rf.net.matched_epoch(&rr.net)?;
        for trial in [random_f, random_r] {
            assert_eq!(trial.net.epoch(0, Some(&f))?, f);
            trial.record(n, &f);
        }
        for trial in [ff, fr] {
            trial.record(n, &f);
        }
        for trial in [rr, rf] {
            trial.record(n, &r);
        }
    }
    Ok(arms)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d] = args else {
        return Err("expected imprint SEED SHIFT".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    if !(16092..=16111).contains(&seed) || shift > 1 {
        return Err("invalid crossing".into());
    }
    println!("births\tseed\tshift\tarm\torder\tchoices\tticks\tedges");
    for (arm, trial) in ["FF", "RR", "FR", "RF", "random-F", "random-R"]
        .into_iter()
        .zip(crossed(seed, shift, 1024)?)
    {
        print!("{}\t", trial.births);
        measure(trial.net.cfg, trial.net.model(None)?, arm, false)?;
    }
    Ok(())
}

#[test]
fn matching_transfers_only_the_new_sources() -> TokenResult<()> {
    let [ff, rr, fr, rf, rnd1, rnd2] = crossed(16092, 0, 34)?;
    for (a, b) in [(&ff, &fr), (&rr, &rf), (&rnd1, &rnd2)] {
        assert_eq!(a.births, b.births);
        assert_ne!(a.net.offsets, b.net.offsets);
        let mut changed = false;
        for e in a.net.graph.synapses().filter(|s| s.id().get() >= FIRST) {
            let other = b.net.graph.synapse(e.id()).unwrap();
            assert_eq!((e.pre(), e.post()), (other.pre(), other.post()));
            changed |= e.weight() != other.weight();
        }
        assert!(changed);
    }
    assert_eq!(ff.births, rnd1.births);
    let plan = Plan::parse("75/50-carry-all-signed")?;
    let mut lagged = Trial::new(&plan, 16092, 0, History::Full)?;
    assert!(lagged.net.matched_epoch(&ff.net).is_err());
    Ok(())
}
