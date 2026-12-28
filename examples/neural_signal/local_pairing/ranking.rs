//! Causal follow-up to the offline reranking of actual birth windows.
use super::*;

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm] = args else {
        return Err("expected ranking SEED SHIFT CONDITION".into());
    };
    let cfg = config(s, d)?;
    if !(16200..=16219).contains(&cfg.seed) {
        return Err("unplanned ranking split".into());
    }
    let split = match arm.as_str() {
        "pooled" => None,
        "first" => Some((0, false, false)),
        "middle" => Some((12, false, false)),
        "first-both" => Some((0, true, false)),
        "middle-both" => Some((12, true, false)),
        "first-i" => Some((0, false, true)),
        _ => return Err("unknown centering intervention".into()),
    };
    let mut net = learning(cfg, N - 2 * WIDTH, 1.)?;
    net.scale = Some(0.5);
    net.history = History::Full;
    let mut rng = SplitMix64::new(920000 + cfg.seed);
    for n in 0..LONG {
        net.shuffle_rows(&mut rng);
        if n.is_multiple_of(4)
            && let Some((sentence, both, only_i)) = split
            && net
                .pools
                .iter()
                .any(|pool| pool.iter().filter(|p| p.edge.is_some()).count() < CAPACITY)
        {
            let start = 3 * sentence;
            net.split_epoch(start..start + 3, both, only_i)?;
        } else {
            net.scheduled_epoch(n, 4)?;
        }
    }
    output(&net, None, arm, true)
}

#[test]
fn using_one_group_replays_the_old_rule_including_weight_and_cell_updates() -> TokenResult<()> {
    let cfg = config("16200", "0")?;
    let make = || learning(cfg, N - 2 * WIDTH, 1.);
    let (mut original, mut split) = (make()?, make()?);
    original.history = History::Full;
    split.history = History::Full;
    for center_source in [false, true] {
        original.epoch(0, None)?;
        split.split_epoch(0..0, center_source, false)?;
        assert_eq!(original.offsets, split.offsets);
        assert_eq!(
            trainer::contacts(&original.model(None)?),
            trainer::contacts(&split.model(None)?)
        );
    }
    assert!(split.split_epoch(70..73, true, false).is_err());
    Ok(())
}
