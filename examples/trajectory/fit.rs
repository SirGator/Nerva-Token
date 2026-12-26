//! Supervise the temporal input profile and local plasticity with next-token loss.
//! Only the training window goes into the optimizer. Test books are read later.
use super::{INPUTS, TARGETS, WARM, loss, normalize};
use crate::{Arm, Config, Lane, SynapticWriteGate, TokenModel, TokenResult, fit_scale};
use std::path::Path;

const START: [f32; 5] = [-5., 8., -12., 0., 0.];

#[derive(Clone, Copy)]
struct Score {
    nll: f64,
    write: f64,
}

fn evaluate(
    model: &mut TokenModel,
    cfg: Config,
    weights: [f32; 5],
    tokens: &[usize],
) -> TokenResult<Score> {
    if tokens.len() != INPUTS + 1 {
        return Err("invalid evaluation window".into());
    }
    let [a, b, c, d, u] = weights;
    let cfg = Config {
        gate: SynapticWriteGate::new([a, b, c, d])?,
        ..cfg
    };
    let mut lane = Lane::with_kernel(model, cfg, &[1. + u, 1. - u])?;
    let mut nll = 0.;
    let mut write = 0.;
    for (i, pair) in tokens.windows(2).enumerate() {
        let obs = lane.event(pair[0])?;
        if i >= WARM {
            nll += loss(&obs.logits, pair[1]);
            write += obs.write;
        }
    }
    Ok(Score {
        nll: nll / TARGETS as f64,
        write,
    })
}

fn search(mut measure: impl FnMut([f32; 5]) -> TokenResult<Score>) -> TokenResult<[f32; 5]> {
    let mut weights = START;
    let mut best = measure(weights)?.nll;
    for factor in [1., 0.5] {
        for (i, step) in [0.5, 2., 2., 2., 0.05].into_iter().enumerate() {
            let origin = weights;
            for sign in [-1., 1.] {
                let mut trial = origin;
                trial[i] += sign * factor * step;
                let nll = measure(trial)?.nll;
                if nll < best {
                    best = nll;
                    weights = trial;
                }
            }
        }
    }
    Ok(weights)
}

fn report(seed: u64, cfg: Config, item: (usize, usize, &str), w: [f32; 5], eval: Score) {
    let (book, passage, phase) = item;
    let [a, b, c, d, u] = w;
    println!(
        "{seed}\t{:?}\t{book}\t{passage}\t{phase}\t{}\t{a}\t{b}\t{c}\t{d}\t{u}\t{TARGETS}\t{:.12}\t{}",
        cfg.arm, cfg.scale, eval.nll, eval.write
    );
}

pub(crate) fn fit(archive: &str, corpus: &str, seed: u64) -> TokenResult<()> {
    let (mut model, tokenizer) = nerva_token::load_exported_model(archive)?;
    if model.config().steps != 2 {
        return Err("training pilot requires K = 2".into());
    }
    let encode = |book| -> TokenResult<Vec<usize>> {
        let file = Path::new(corpus).join(format!("pg{book}.txt"));
        tokenizer.encode(&normalize(&std::fs::read_to_string(file)?))
    };
    let training = encode(514)?;
    let train = training.get(..=INPUTS).ok_or("training book too short")?;
    println!(
        "seed\tarm\tbook\tpassage\tphase\tscale\tbias\tactivity\tmagnitude\tagreement\tu\ttargets\tnll\twrite"
    );
    let mut fits = Vec::new();
    for arm in [Arm::B, Arm::C] {
        let gate = SynapticWriteGate::new(START[..4].try_into()?)?;
        let cfg = fit_scale(&mut model, arm, gate, &[vec![&train[..INPUTS]]], WARM, 6)?;
        let mut i = 0;
        let weights = search(|trial| {
            let score = evaluate(&mut model, cfg, trial, train)?;
            report(seed, cfg, (514, 0, &format!("train{i}")), trial, score);
            i += 1;
            Ok(score)
        })?;
        fits.push((cfg, weights));
    }
    for book in [55, 16] {
        let tokens = encode(book)?;
        let stride = tokens.len() / 4;
        if stride <= INPUTS {
            return Err("test book too short".into());
        }
        for passage in 0..4 {
            let start = passage * stride;
            for &(cfg, weights) in &fits {
                for (phase, w) in [("initial", START), ("trained", weights)] {
                    let score = evaluate(&mut model, cfg, w, &tokens[start..=start + INPUTS])?;
                    report(seed, cfg, (book, passage, phase), w, score);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn optimization_uses_both_directions_and_keeps_ties() -> TokenResult<()> {
    let mut calls = 0;
    let weights = search(|w| {
        calls += 1;
        Ok(Score {
            nll: f64::from((w[0] + 4.25).abs() + (w[4] + 0.05).abs()),
            write: 0.,
        })
    })?;
    assert_eq!(calls, 21);
    assert_eq!(weights, [-4.25, 8., -12., 0., -0.05]);
    Ok(())
}
