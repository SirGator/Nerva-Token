//! Every animal pair, stance, question, order and delay occurs equally often.
//! Only the order of presentation changes.
use super::*;

const BATCH_SIZE: usize = 12;
const QUARTER: usize = 3024;

fn plan(rows: &[Vec<usize>], arm: &str, periods: usize) -> TokenResult<Vec<(usize, Vec<usize>)>> {
    let course = match arm {
        "mixed" | "interleaved" => b"MMMM",
        "short-first" if periods == 4 => b"SSLL",
        "long-first" if periods == 4 => b"LLSS",
        "short-then-mix" => b"SLMM",
        "long-then-mix" => b"LSMM",
        _ => return Err("unknown length curriculum".into()),
    };
    let order = if arm == "mixed" { "mixed" } else { "gate27" };
    let batches = batches::interval_steps(rows, BATCH_SIZE, order, periods * QUARTER)?;
    let mut counts = vec![vec![0; rows.len()]; 2];
    let mut plan = Vec::with_capacity(batches.len());
    for (i, batch) in batches.into_iter().enumerate() {
        let q = i / QUARTER;
        let epoch = i * BATCH_SIZE / rows.len();
        let kind = match course.get(q).copied().unwrap_or(b'M') {
            b'S' => 0,
            b'L' => 1,
            _ => (q + epoch) % 2,
        };
        assert_eq!(batch.len(), BATCH_SIZE);
        for &row in &batch {
            counts[kind][row] += 1;
        }
        plan.push((kind, batch));
    }
    assert!(counts.iter().flatten().all(|&n| n == 54 * periods));
    Ok(plan)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let (periods, transition, args) = match args {
        [flag, rest @ ..] if flag == "--extend" => (8, 6, rest),
        _ => (4, 3, args),
    };
    let [arm, seed, detail, archive] = args else {
        return Err("expected --binding-load --lengths [--extend] ARM SEED DETAILS MODEL".into());
    };
    if detail == archive || Path::new(archive).try_exists()? {
        return Err("expected separate, new output files".into());
    }
    let seed = seed.parse()?;
    let vocab = data::vocabulary();
    let train = [None, Some(0)].map(|frame| scenes(&vocab, 12, Split::Train, frame));
    let batches = plan(&train[0], arm, periods)?;
    let rule = trace()?;
    let spec = Dynamics {
        cells: 1000,
        scale: 1,
        memory: "shared",
    };
    let w = train
        .each_ref()
        .map(|rows| vec![weights(8, rows[0].len()).remove(0); BATCH_SIZE]);
    let mut trial = Trial {
        model: model(vocab.len(), seed, 3, spec)?,
        vocab,
        detail: BufWriter::new(File::create_new(detail)?),
        label: format!("{seed}\t{arm}"),
        steps: 0,
        targets: 0,
        seconds: 0.,
    };
    writeln!(trial.detail, "stage\trow\tprompt\ttarget\tcontinuation")?;
    println!(
        "seed\tarm\tvocab\tstage\tphase\tupdates\ttrain_targets\trows\tnll\tverb_nll\tteacher1\tteacher2\tfree1\tfree2\texact\tboth_queries\tall_orders\ttrain_seconds"
    );
    for q in 0..=periods {
        if q > 0 {
            for (kind, indices) in &batches[(q - 1) * QUARTER..q * QUARTER] {
                let rows = &train[*kind];
                let input: Vec<_> = indices.iter().map(|&i| rows[i].clone()).collect();
                let start = Instant::now();
                let r = trial
                    .model
                    .train_activity_language_weighted(rule, &input, &w[*kind])?;
                trial.seconds += start.elapsed().as_secs_f64();
                assert!(r.loss.is_finite() && r.tokens == BATCH_SIZE * (rows[0].len() - 1));
                trial.targets += r.tokens;
                trial.steps += 1;
            }
        }
        let short = trial.score_grouped("fit-short", &train[0], rule, q == periods, 2)?;
        let long = trial.score_grouped("fit-long", &train[1], rule, q == periods, 2)?;
        if q == 2 || q == transition {
            assert!(
                trial
                    .model
                    .observe_training_quality(-0.5 * (short + long), PhaseBudgets::default())?
                    .is_some()
            );
        }
    }
    assert_eq!(trial.targets, periods * QUARTER * BATCH_SIZE * 28);
    words::save(Path::new(archive), &trial.model, &trial.vocab)?;
    for (suffix, clause) in [("short", None), ("long", Some(0))] {
        let rows = scenes(&trial.vocab, 12, Split::Validation, clause);
        trial.score_grouped(&format!("validation-{suffix}"), &rows, rule, true, 2)?;
        trial.score_grouped(
            &format!("off-{suffix}"),
            &rows,
            ActivityTrace { scale: 0., ..rule },
            true,
            2,
        )?;
    }
    let novel = scenes(&trial.vocab, 12, Split::Validation, Some(1));
    trial.score_grouped("novel", &novel, rule, true, 2)?;
    Ok(())
}

#[test]
fn lengths_and_answers_remain_balanced_across_every_course() -> TokenResult<()> {
    let v = data::vocabulary();
    let [short, long] = [None, Some(0)].map(|f| scenes(&v, 12, Split::Train, f));
    let random = plan(&short, "mixed", 4)?;
    for arm in [
        "mixed",
        "interleaved",
        "short-first",
        "long-first",
        "short-then-mix",
        "long-then-mix",
    ] {
        let steps = plan(&short, arm, 4)?;
        let mut totals = [0; 2];
        for ((kind, indices), (_, original)) in steps.iter().zip(&random) {
            totals[*kind] += 1;
            for (&i, &j) in indices.iter().zip(original) {
                assert_eq!(i & !4, j & !4);
                assert_eq!(short[i][13..], long[j][19..]);
                assert_eq!(short[i][..13], long[i][..13]);
            }
        }
        assert_eq!(totals, [6048; 2]);
    }
    let mut suffix = None;
    for arm in ["mixed", "interleaved", "short-then-mix", "long-then-mix"] {
        let steps = plan(&short, arm, 8)?;
        let (before, extra) = steps.split_at(4 * QUARTER);
        assert_eq!(before, plan(&short, arm, 4)?);
        assert_eq!(suffix.get_or_insert_with(|| extra.to_vec()), extra);
        assert_ne!(before, extra);
        for (i, (kind, _)) in extra.iter().enumerate() {
            assert_eq!(*kind, (i / QUARTER + i / 28) % 2);
        }
    }
    assert!(plan(&short, "short-first", 8).is_err());
    assert!(plan(&short, "unexpected", 4).is_err());
    Ok(())
}
