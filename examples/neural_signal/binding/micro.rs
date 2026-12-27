//! Two familiar animals, a single frame and only the first requested sound.
//! The training-only controls distinguish retaining an order from using it.
use super::{
    ActivityTrace, BATCH, Dynamics, NeuralTokenModel, PhaseBudgets, TokenResult, data, model,
    schedule, trace, weights,
};

fn scenes(v: &[String], brief: bool) -> Vec<Vec<usize>> {
    let mut rows: Vec<_> = (0..8)
        .map(|code| {
            let animal = code & 1;
            data::story(v, [animal, 1 - animal], code >> 2, code >> 1 & 1, 0, 0)
        })
        .collect();
    if brief {
        schedule::shorten(&mut rows);
    }
    rows
}

fn subset(arm: &str) -> TokenResult<&'static [usize]> {
    Ok(match arm {
        "cue" => &[0, 2],
        "memory" => &[0, 1],
        "select" => &[0, 1, 2, 3],
        "cross" => &[0, 2, 5, 7],
        "both" => &[0, 1, 2, 3, 4, 5, 6, 7],
        _ => return Err("unknown binding control".into()),
    })
}

fn inspect(
    m: &mut NeuralTokenModel,
    rows: &[Vec<usize>],
    rule: ActivityTrace,
    label: &str,
    subset: &[usize],
    stage: &str,
    steps: usize,
) -> TokenResult<f32> {
    let at = rows[0].len() - 1;
    let mut i = 0;
    let mut loss = 0.;
    let phase = m.phase_scheduler().unwrap().phase();
    m.evaluate_activity_language_observed(rule, rows, |pos, target, step| {
        if pos != at {
            return;
        }
        let logits = &step.logits;
        let rival = logits
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != target)
            .map(|(_, x)| *x)
            .max_by(f32::total_cmp)
            .unwrap();
        let delta = logits[target] - rival;
        let peak = f64::from(rival.max(logits[target]));
        let nll = logits
            .iter()
            .map(|&x| (f64::from(x) - peak).exp())
            .sum::<f64>()
            .ln()
            + peak
            - f64::from(logits[target]);
        if subset.contains(&i) {
            loss += nll;
        }
        println!("{label}\t{stage}\t{steps}\t{phase:?}\t{i}\t{target}\t{delta:.9}\t{nll:.9}");
        i += 1;
    })?;
    assert_eq!(i, rows.len());
    Ok((loss / subset.len() as f64) as f32)
}

fn full_weights(objective: &str, len: usize) -> TokenResult<Vec<Vec<u32>>> {
    if !matches!(objective, "single" | "verbs" | "prefix" | "full") {
        return Err("unknown micro objective".into());
    }
    let mut batch = weights(8, len);
    for row in &mut batch {
        if matches!(objective, "single" | "verbs") {
            for weight in row.iter_mut() {
                if *weight == 1 {
                    *weight = 0;
                }
            }
        }
        if matches!(objective, "single" | "prefix") {
            row[super::verb_indices(len)[1] - 1] = 0;
        }
    }
    Ok(batch)
}

pub fn run(args: &[String]) -> TokenResult<()> {
    let (steps, args) = match args {
        [flag, tail @ ..] if flag == "--targets" => (1536, tail),
        _ => (512, args),
    };
    let (spec, args) = Dynamics::parse(args)?;
    let [seed, ticks, arm, objective] = args else {
        return Err(
            "expected --binding-micro [--targets] [--dynamics N K PROFILE] SEED TICKS ARM first|single|verbs|prefix|full".into(),
        );
    };
    let ticks = ticks.parse()?;
    let seed = seed.parse()?;
    let ids = subset(arm)?;
    let v = data::vocabulary();
    let mut m = model(v.len(), seed, ticks, spec)?;
    let rule = trace()?;
    let brief = scenes(&v, true);
    let at = brief[0].len() - 10;
    let prefixes: Vec<_> = brief.iter().map(|r| r[..=at].to_vec()).collect();
    let (train, importance) = match objective.as_str() {
        "first" => {
            let mut row = vec![0; at];
            row[at - 1] = 1;
            (&prefixes, vec![row; BATCH])
        }
        _ => (&brief, full_weights(objective, brief[0].len())?),
    };
    let label = format!(
        "{seed}\t{ticks}\t{}\t{}\t{}\t{arm}\t{objective}",
        spec.cells, spec.scale, spec.memory
    );
    println!(
        "seed\tticks\tcells\tk\tmemory\tarm\tobjective\tstage\tupdates\tphase\tcode\ttarget\tmargin\tnll"
    );
    for i in 0..=steps {
        if matches!(
            i,
            0 | 32 | 64 | 128 | 256 | 384 | 512 | 768 | 1024 | 1152 | 1280 | 1536
        ) {
            let loss = inspect(&mut m, &prefixes, rule, &label, ids, "short", i)?;
            if i == steps / 2 || i == 3 * steps / 4 {
                assert!(
                    m.observe_training_quality(-loss, PhaseBudgets::default())?
                        .is_some()
                );
            }
        }
        if i == steps {
            break;
        }
        let input: Vec<_> = (0..BATCH)
            .map(|j| train[ids[(i * BATCH + j) % ids.len()]].clone())
            .collect();
        let result = m.train_activity_language_weighted(rule, &input, &importance)?;
        assert!(result.loss.is_finite() && result.tokens == BATCH * (input[0].len() - 1));
    }
    let long = scenes(&v, false)
        .into_iter()
        .map(|r| r[..=data::VERBS[0]].to_vec())
        .collect::<Vec<_>>();
    inspect(&mut m, &long, rule, &label, ids, "long", steps)?;
    inspect(
        &mut m,
        &prefixes,
        ActivityTrace { scale: 0., ..rule },
        &label,
        ids,
        "no-write",
        steps,
    )?;
    Ok(())
}

#[test]
fn small_controls_cross_only_training_animals_at_their_declared_positions() -> TokenResult<()> {
    let v = data::vocabulary();
    let rows = scenes(&v, true);
    let train = data::crossed(&v);
    for (i, r) in scenes(&v, false).iter().enumerate() {
        assert!(train.contains(r));
        let short = &rows[i];
        assert_eq!(short.len(), 26);
        assert_eq!(v[short[2]] == "Bach", i & 4 != 0);
        assert_eq!(v[short[5]] == "Kater", (i >> 2 ^ i) & 1 != 0);
        assert_eq!(v[short[14]] == "Bach", i & 2 != 0);
        assert_eq!(v[short[16]] == "miaut", (i >> 1 ^ i) & 1 != 0);
    }
    for arm in ["cue", "memory", "select", "cross", "both"] {
        let ids = subset(arm)?;
        assert_eq!(
            ids.iter().filter(|&&i| v[rows[i][16]] == "miaut").count() * 2,
            ids.len()
        );
    }
    Ok(())
}

#[test]
fn matched_objectives_can_omit_each_auxiliary_source_independently() -> TokenResult<()> {
    for (arm, second, rest) in [
        ("single", 0, 0),
        ("verbs", 8, 0),
        ("prefix", 0, 1),
        ("full", 8, 1),
    ] {
        let w = full_weights(arm, 26)?;
        assert_eq!(w.len(), 4);
        for row in w {
            let mut reference = vec![rest; 25];
            reference[15] = 8;
            reference[21] = second;
            assert_eq!(row, reference);
        }
    }
    assert!(full_weights("none", 26).is_err());
    Ok(())
}
