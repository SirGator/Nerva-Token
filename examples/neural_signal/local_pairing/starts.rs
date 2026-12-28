//! Log the exact conditional distributions for every legal sentence from rest.
//! The training-only split never requests these observations.
use super::*;

pub(super) fn distributions(
    cfg: Config,
    frozen: &mut NeuralTokenInference,
    write: bool,
) -> TokenResult<String> {
    let mut session = frozen.session(crate::signed_trace()?)?;
    let mut logits = Vec::with_capacity(72);
    for noun in 0..8 {
        for modal in 16..20 {
            session.reset_sequence()?;
            for i in [noun, modal, 8 + (noun + cfg.shift) % 8] {
                if write {
                    session.advance_token(i)?;
                } else {
                    session.advance_without_trace_writes(i)?;
                }
                let line = values(&session.observe()?.logits);
                if i == noun && modal != 16 {
                    assert_eq!(logits[9 * noun], line);
                } else {
                    logits.push(line);
                }
            }
        }
    }
    assert_eq!(logits.len(), 72);
    Ok(logits.join("|"))
}

#[test]
fn weighting_changes_only_the_initial_target_of_each_trajectory() -> TokenResult<()> {
    let cfg = config("16364", "3")?;
    let rows = sentences(cfg, false);
    for span in [1, 2, 4] {
        for weight in [1, 2, 4] {
            let plan = Plan::parse(&format!("starts/{span}/{weight}"))?;
            let b = batch(&rows, plan.history.width(255), plan.first);
            assert_eq!(b.words.concat(), rows.concat());
            assert_eq!(b.words.len(), 24 / span);
            for w in &b.weights {
                assert_eq!(w[0], weight);
                assert_eq!(w.iter().sum::<u32>(), 3 * span as u32 + weight - 1);
                for (i, &v) in w.iter().enumerate().skip(1) {
                    assert_eq!(v, u32::from((i + 1) % 4 != 0));
                }
            }
        }
    }
    assert!(Plan::parse("starts/1/0").is_err());
    assert!(Plan::parse("starts/0/4").is_err());
    Ok(())
}
