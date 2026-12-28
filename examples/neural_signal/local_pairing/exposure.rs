//! Exact binary32 observations at actual growth epochs. Histories are
//! stratified by the external auditor after training, never by the learner.
use super::*;
use std::fmt::Write;

fn bits(xs: impl Iterator<Item = f32>) -> String {
    let mut dst = String::new();
    for x in xs {
        assert!(x.is_finite());
        write!(dst, "{:08x}", x.to_bits()).unwrap();
    }
    dst
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d] = args else {
        return Err("expected exposure SEED SHIFT".into());
    };
    let cfg = config(s, d)?;
    if !(16164..=16173).contains(&cfg.seed) {
        return Err("invalid measurement split".into());
    }
    let mut net = learning(cfg, N - 2 * WIDTH, 1.)?;
    net.scale = Some(0.5);
    net.history = History::Full;
    let signs = (2 * WIDTH..N)
        .map(
            |id| match net.graph.neuron(NeuronId(id as u64)).unwrap().polarity() {
                Polarity::Excitatory => 'E',
                Polarity::Inhibitory => 'I',
            },
        )
        .collect::<String>();
    let mut rng = SplitMix64::new(920000 + cfg.seed);
    println!("seed\tshift\tepoch\tsigns\tx\tfree\tpaired\tselected");
    for n in 0..LONG {
        net.shuffle_rows(&mut rng);
        if !n.is_multiple_of(4)
            || net
                .pools
                .iter()
                .all(|pool| pool.iter().filter(|p| p.edge.is_some()).count() == CAPACITY)
        {
            assert!(net.scheduled_epoch(n, 4)?.iter().all(Option::is_none));
            continue;
        }
        let measured = net.capture()?;
        let before = net.pools.clone();
        let signs_new = net.scheduled_epoch(n, 4)?;
        let mut births = Vec::new();
        for ((pool, now), sign) in before.iter().zip(&net.pools).zip(signs_new) {
            let mut delta = pool
                .iter()
                .zip(now)
                .filter(|(p, q)| p.edge.is_none() && q.edge.is_some());
            let birth = delta.next().map(|(_, q)| q);
            assert!(delta.next().is_none());
            assert_eq!(birth.map(|p| p.sign), sign);
            births.push(
                birth
                    .map(|p| p.source.get().to_string())
                    .unwrap_or_else(|| "-".into()),
            );
        }
        let x = bits(measured.x[2 * WIDTH..].iter().flatten().copied());
        let f = bits(measured.responses.iter().flatten().map(|p| p.0));
        let z = bits(measured.responses.iter().flatten().map(|p| p.1));
        println!(
            "{}\t{}\t{n}\t{signs}\t{x}\t{f}\t{z}\t{}",
            cfg.seed,
            cfg.shift,
            births.join(",")
        );
    }
    Ok(())
}

#[test]
fn observing_an_epoch_never_changes_born_edges_or_weights() -> TokenResult<()> {
    let cfg = config("16164", "0")?;
    let make = || learning(cfg, N - 2 * WIDTH, 1.);
    let (mut measured, mut other) = (make()?, make()?);
    measured.history = History::Full;
    other.history = History::Full;
    for _ in 0..2 {
        let w = measured.capture()?;
        assert_eq!(
            bits(w.x[2 * WIDTH..].iter().flatten().copied()).len(),
            (N - 2 * WIDTH) * 72 * 8
        );
        assert_eq!(measured.epoch(0, None)?, other.epoch(0, None)?);
        assert_eq!(measured.offsets, other.offsets);
        assert_eq!(
            trainer::contacts(&measured.model(None)?),
            trainer::contacts(&other.model(None)?)
        );
    }
    Ok(())
}
