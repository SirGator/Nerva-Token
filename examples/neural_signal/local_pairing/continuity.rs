//! Measure two free continuations. A wrong first answer is never repaired.
use super::*;

pub(super) const CONDITIONS: [&str; 9] = [
    "stream", "reset", "gap-1", "gap-6", "gap-24", "gap-96", "clear", "cells", "no-write",
];

fn drive(session: &mut NeuralTokenSession<'_>, id: usize, arm: &str) -> TokenResult<()> {
    if arm == "no-write" {
        session.advance_without_trace_writes(id)
    } else {
        session.advance_token(id)
    }
}

fn probe(
    session: &mut NeuralTokenSession<'_>,
    arm: &str,
    left: &[usize],
    right: &[usize],
) -> TokenResult<(String, String)> {
    session.reset_sequence()?;
    let mut trace = Vec::with_capacity(4);
    let mut generated = Vec::with_capacity(4);
    'pair: for (n, row) in [left, right].into_iter().enumerate() {
        if n == 1 {
            match arm {
                "reset" => session.reset_sequence()?,
                "clear" => session.clear_synaptic_trace()?,
                "cells" => session.reset_activity_keep_trace()?,
                "stream" | "no-write" => {}
                _ => {
                    let gap = arm
                        .strip_prefix("gap-")
                        .ok_or("unknown condition")?
                        .parse::<usize>()?;
                    for _ in 0..gap {
                        session.tick_without_input()?;
                    }
                }
            }
        }
        for &id in &row[..2] {
            drive(session, id, arm)?;
        }
        for _ in 0..2 {
            let logits = session.observe()?.logits;
            let chosen = winner(&logits);
            trace.push(values(&logits));
            generated.push(chosen.to_string());
            if chosen == WIDTH {
                break 'pair;
            }
            drive(session, chosen, arm)?;
        }
    }
    Ok((generated.join(","), trace.join("|")))
}

pub(super) const COLUMNS: &str = "seed\tshift\tarm\tfirst\tsecond\tticks\tgenerated\tlogits";

pub(super) fn evaluate_pairs(local: &Development) -> TokenResult<()> {
    println!("{COLUMNS}");
    evaluate_arms(local, &CONDITIONS, "")
}

pub(super) fn evaluate_arms(local: &Development, arms: &[&str], prefix: &str) -> TokenResult<()> {
    let model = local.model(None)?;
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut session = frozen.session(trace()?)?;
    let Config { seed, shift, .. } = local.cfg;
    let inputs = cases(shift);
    for &arm in arms {
        for (i, left) in inputs.iter().enumerate() {
            for (j, right) in inputs.iter().enumerate() {
                let (out, logits) = probe(&mut session, arm, left, right)?;
                println!(
                    "{prefix}{seed}\t{shift}\t{arm}\t{i}\t{j}\t{}\t{out}\t{logits}",
                    session.ticks()
                );
            }
        }
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [seed, d] = args else {
        return Err("expected continuity SEED SHIFT".into());
    };
    let seed = seed.parse::<u64>()?;
    if !(15842..=15861).contains(&seed) {
        return Err("invalid transfer graph".into());
    }
    let mut net = release::build(seed, d.parse()?, "u/0.5/0.5/0.003")?;
    for n in 0..1024 {
        net.scheduled_epoch(n, 32)?;
    }
    evaluate_pairs(&net)
}

#[test]
fn no_fallback_on_tied_free_answer() -> TokenResult<()> {
    let g = release::build(15842, 0, "u/0.5/0.5/0.003")?;
    let mut model = g.model(None)?;
    let mut session = model.session(trace()?)?;
    for arm in CONDITIONS {
        let trials = cases(0);
        let (choices, _) = probe(&mut session, arm, &trials[0], &trials[3])?;
        assert_eq!(choices, "5");
        assert_eq!(session.ticks(), 12);
    }
    Ok(())
}
