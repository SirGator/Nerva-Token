//! Frozen book passages with the H70-D normalization and scoring convention.
use super::{Arm, Lane, TokenModel, TokenResult, calibrate};
use nerva_token::{SynapticWriteGate, load_exported_model};
use std::collections::{BTreeSet, VecDeque};
use std::fs;
#[path = "fit.rs"]
mod training;
pub(super) use training::fit;

const WARM: usize = 256;
const TARGETS: usize = 128;
const INPUTS: usize = WARM + TARGETS;
const CONTINUATION: usize = 64;

// Keep this alphabet and whitespace handling aligned with train_text::normalize.
fn normalize(text: &str) -> String {
    const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'-()";
    text.to_ascii_lowercase()
        .chars()
        .map(|c| if ALPHABET.contains(c) { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn loss(logits: &[f32], target: usize) -> f64 {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .map(|&x| (f64::from(x) - f64::from(peak)).exp())
        .sum();
    sum.ln() + f64::from(peak) - f64::from(logits[target])
}

fn greedy(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate().skip(1) {
        if x > logits[best] {
            best = i;
        }
    }
    best
}

pub(super) fn books(
    archive: &str,
    path: &str,
    seed: u64,
    book: u64,
    matched: bool,
) -> TokenResult<()> {
    let (mut model, tokenizer): (TokenModel, _) = load_exported_model(archive)?;
    let tokens = tokenizer.encode(&normalize(&fs::read_to_string(path)?))?;
    let stride = tokens.len() / 4;
    // The second window must start after the entire calibration passage.
    if stride < (if matched { 896 } else { 640 }) {
        return Err("book too short for disjoint calibration and test passages".into());
    }
    let k = model.config().steps;
    let gate = SynapticWriteGate::new([-5., 8., -12., 0.])?;
    let mut configs = Vec::new();
    for arm in Arm::ALL {
        let cfg = if matched {
            super::fit_scale(&mut model, arm, gate, &[vec![&tokens[512..896]]], WARM, 6)?
        } else {
            calibrate(&mut model, arm, &tokens[512..640], gate)?
        };
        configs.push((arm, cfg));
    }

    println!("seed\tbook\tpassage\tarm\tk\tscale\tthreshold\ttargets\tnll\tearly\twrite\tunique");
    for passage in 0..4 {
        let start = passage * stride;
        let window = &tokens[start..=start + INPUTS];
        let mut reference = VecDeque::with_capacity(INPUTS + CONTINUATION);
        for &(arm, cfg) in &configs {
            let mut lane = Lane::new(&mut model, cfg)?;
            let mut nll = 0.0;
            let mut early = 0;
            let mut write = 0.0;
            let mut unique = BTreeSet::new();
            let mut next = 0;
            for i in 0..INPUTS + CONTINUATION {
                // Continue directly from the final scored logits, without
                // feeding the held-out last target or resetting the state.
                let token = if i < INPUTS {
                    window[i]
                } else {
                    unique.insert(next);
                    next
                };
                let obs = lane.event(token)?;
                if !obs.write.is_finite() || !obs.logits.iter().all(|x| x.is_finite()) {
                    return Err(format!("nonfinite book observation {passage}/{arm:?}/{i}").into());
                }
                if (WARM..INPUTS).contains(&i) {
                    nll += loss(&obs.logits, window[i + 1]);
                    early += usize::from(obs.early);
                    write += obs.write;
                }
                if i + 1 >= INPUTS {
                    next = greedy(&obs.logits);
                }
                if arm == Arm::A {
                    reference.push_back((obs.logits, obs.write.to_bits(), obs.early));
                } else if arm == Arm::B {
                    let (logits, amount, exit) = reference
                        .pop_front()
                        .ok_or("missing arm A reference for book comparison")?;
                    if !logits
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(obs.logits.iter().map(|x| x.to_bits()))
                        || amount != obs.write.to_bits()
                        || exit != obs.early
                    {
                        return Err(format!("A/B mismatch at passage {passage}, event {i}").into());
                    }
                }
            }
            println!(
                "{seed}\t{book}\t{passage}\t{arm:?}\t{k}\t{}\t{}\t{TARGETS}\t{:.9}\t{early}\t{write}\t{}",
                cfg.scale,
                cfg.threshold,
                nll / TARGETS as f64,
                unique.len(),
            );
        }
    }
    Ok(())
}

#[test]
fn book_normalization_and_decoding_follow_the_text_reference() {
    assert_eq!(normalize("  A\tB—C!\nD-4 & E  "), "a b c! d-4 e");
    let logits = [-5000., 5000., 5000.];
    assert_eq!(greedy(&logits), 1);
    assert!((loss(&logits, 2) - std::f64::consts::LN_2).abs() < 1e-12);
}
