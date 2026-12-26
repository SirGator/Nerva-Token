//! H83. Separate the effect of signed expectations from adaptation of the head.
use super::*;
use spacing::{Outcome, gaps};
use timing::{Condition, Mode};

fn condition(mode: Mode) -> Condition {
    Condition {
        mode,
        overlap: false,
        inhibition: false,
    }
}

fn test_gaps(payload: usize, first: usize, index: usize) -> [usize; 64] {
    gaps(11600 + (8 * payload + 2 * first + index) as u64)
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let (mut model, data, gate) = setup(seed)?;
    let windows = matched_calibration(&data);
    let fast = condition(Mode::Fast).calibrate(&mut model, gate, &windows)?;
    let frozen = train_schedule(&mut model, fast, &data, Schedule::Balanced)?;
    println!(
        "seed\tmode\tkind\ttime\ttrials\tticks\tscale\twrite\tkept\tcorrected\tspared\tall\tfrozen_kept\tfrozen_corrected\tfrozen_spared\tfrozen_all"
    );
    for mode in [Mode::End, Mode::Fast, Mode::Predict, Mode::Mirror] {
        let cfg = if mode == Mode::Fast {
            fast
        } else {
            condition(mode).calibrate(&mut model, gate, &windows)?
        };
        let trained = (mode != Mode::Fast)
            .then(|| train_schedule(&mut model, cfg, &data, Schedule::Balanced))
            .transpose()?;
        let head = trained.as_ref().unwrap_or(&frozen);
        for kind in ["Mixed", "Periodic"] {
            for time in ["Regular", "Varied"] {
                let (mut fitted, mut fixed) = (Outcome::default(), Outcome::default());
                let mut n = 0;
                for index in 0..2 {
                    let filler = noise(10200 + index as u64, kind == "Periodic");
                    for (i, payload) in data[66..].iter().enumerate() {
                        for first in 0..4 {
                            let case = Case::new(payload, first, &filler, i + first + index);
                            let schedule = if time == "Regular" {
                                [4; 64]
                            } else {
                                test_gaps(i, first, index)
                            };
                            // One trajectory per question. Head evaluation is read-only.
                            let rows = fitted.responses(&mut model, cfg, &case, &schedule)?;
                            fitted.score(head, &case, &rows);
                            fixed.score(&frozen, &case, &rows);
                            n += 1;
                        }
                    }
                }
                assert_eq!(fitted.ticks, n * 1200);
                let [a, b, c, d] = fitted.counts();
                let [w, x, y, z] = fixed.counts();
                println!(
                    "{seed}\t{mode:?}\t{kind}\t{time}\t{n}\t{}\t{}\t{}\t{a}\t{b}\t{c}\t{d}\t{w}\t{x}\t{y}\t{z}",
                    fitted.ticks, cfg.scale, fitted.write
                );
            }
        }
    }
    Ok(())
}

// Weight both modulation proposals by exactly the same raw contributions,
// before clipping and before any gain. The trajectory uses Fast throughout.
fn proposal(
    model: &mut TokenModel,
    cfg: Config,
    prefix: &[usize],
    value: usize,
) -> TokenResult<Option<f64>> {
    let mut lane = Lane::new(model, cfg)?;
    let Runner::Stream(stream) = &mut lane.runner else {
        return Err("forecast probe requires a continuous stream".into());
    };
    for &token in prefix {
        for tick in 0..4 {
            stream.tick((tick == 0).then_some(token))?;
        }
    }
    let sources = stream.execution().edges().sources().to_vec();
    let mut weights = vec![0.; stream.execution().outputs().len()];
    let (mut sum, mut total) = (0., 0.);
    for tick in 0..4 {
        weights.fill(0.);
        stream.tick_observed((tick == 0).then_some(value), |edge, _, raw, delta| {
            assert_eq!(raw * cfg.scale, delta);
            weights[sources[edge] as usize] += f64::from(raw.abs());
        })?;
        let gains = stream.peak_write_gains().ok_or("missing motion forecast")?;
        for (&weight, &q) in weights.iter().zip(gains) {
            sum += weight * f64::from(q);
            total += weight;
        }
    }
    if total > 0. {
        Ok(Some(sum / total))
    } else {
        Ok(None)
    }
}

pub(crate) fn probe(seed: u64) -> TokenResult<()> {
    let (mut model, data, gate) = setup(seed)?;
    let fast = condition(Mode::Fast).calibrate(&mut model, gate, &matched_calibration(&data))?;
    let cfg = Config {
        arm: Arm::Timing(condition(Mode::Observe)),
        ..fast
    };
    println!("seed\tkind\tpairs\tmissing\tconfirm\tcorrect\trank2");
    for kind in ["Immediate", "Mixed", "Periodic"] {
        let (mut confirm, mut correct) = (0., 0.);
        let (mut pairs, mut missing, mut rank2) = (0, 0, 0);
        let immediate = kind == "Immediate";
        for index in 0..if immediate { 1 } else { 2 } {
            let filler = noise(10200 + index, kind == "Periodic");
            for payload in &data[66..] {
                for first in 0..4 {
                    let mut inputs = bindings(payload, first).to_vec();
                    let value = inputs[1];
                    if inputs[3] == value {
                        continue;
                    }
                    if !immediate {
                        inputs.extend(&filler);
                    }
                    inputs.push(inputs[0]);
                    pairs += 1;
                    let a = proposal(&mut model, cfg, &inputs, value)?;
                    inputs.swap(1, 3);
                    let b = proposal(&mut model, cfg, &inputs, value)?;
                    if let (Some(a), Some(b)) = (a, b) {
                        confirm += a;
                        correct += b;
                        rank2 += i32::from(b >= a) + i32::from(b > a);
                    } else {
                        missing += 1;
                    }
                }
            }
        }
        println!("{seed}\t{kind}\t{pairs}\t{missing}\t{confirm}\t{correct}\t{rank2}");
    }
    Ok(())
}

#[test]
fn all_held_out_schedules_are_distinct_and_balanced_in_time() {
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..15 {
        for first in 0..4 {
            for j in 0..2 {
                let schedule = test_gaps(i, first, j);
                assert!(seen.insert(schedule));
                assert_eq!(schedule.iter().sum::<usize>(), 256);
                assert_eq!(&schedule[62..], &[4, 4]);
            }
        }
    }
    for i in 0..216 {
        assert!(!seen.contains(&gaps(11300 + i)));
    }
}
