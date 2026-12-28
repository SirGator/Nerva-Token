//! More combinations under a fixed sentence form, without modifying token ports.
#[path = "load/batches.rs"]
mod batches;
#[path = "load/lengths.rs"]
mod lengths;
#[path = "load/selectivity.rs"]
mod selectivity;
#[path = "load/swap.rs"]
mod swap;
#[path = "load/tail.rs"]
mod tail;
#[path = "load/windows.rs"]
mod windows;
use super::{
    ActivityTrace, BATCH, BufWriter, Dynamics, File, Instant, Path, PhaseBudgets, Split,
    SplitMix64, TokenResult, Trial, Write, data, model, schedule, trace, weights, words,
};

fn scenes(v: &[String], size: usize, split: Split, frame: Option<usize>) -> Vec<Vec<usize>> {
    let animals: Vec<_> = match size {
        2 => vec![0, 1],
        4 => vec![0, 1, 4, 5],
        12 => (0..12).collect(),
        _ => unreachable!(),
    };
    let mut rows = Vec::new();
    for (i, &a) in animals.iter().enumerate() {
        for &b in &animals[i + 1..] {
            if data::split(a / 2, b / 2) != split {
                continue;
            }
            for code in 0..8 {
                let pair = if code & 1 == 0 { [a, b] } else { [b, a] };
                let mut row = data::story(v, pair, code >> 2, code >> 1 & 1, frame.unwrap_or(0), 0);
                // Vary only the intervening clause, leaving both stances fixed.
                for j in [3, 9] {
                    row[j] = v.iter().position(|word| word == "steht").unwrap();
                }
                rows.push(row);
            }
        }
    }
    if frame.is_none() {
        schedule::shorten(&mut rows);
    }
    rows
}

fn schedule_pairs(pairs: usize) -> Vec<[usize; BATCH]> {
    let mut rng = SplitMix64::new(14700);
    let mut batches = Vec::new();
    while batches.len() < 1536 {
        let mut order: Vec<_> = (0..pairs).collect();
        data::shuffle(&mut rng, &mut order);
        for p in order {
            for i in [0, 4] {
                batches.push(std::array::from_fn(|j| p * 8 + i + j));
            }
        }
    }
    batches.truncate(1536);
    batches
}

/// Only evaluate the specified vocabulary and graph. Compare all edge
/// amplitudes and the port map again after generation and the write ablation.
fn replay(part: &str, archive: &str, detail: &str) -> TokenResult<()> {
    use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
    let split = match part {
        "validation" => Split::Validation,
        "test" => Split::Test,
        _ => return Err("expected validation or test".into()),
    };
    let bytes = std::fs::read(archive)?;
    let (checkpoint, vocab) = NeuralTokenCheckpoint::read_with_vocabulary(bytes.as_slice())?;
    let model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    if vocab != data::vocabulary() {
        return Err("expected a frozen two-location graph with its original vocabulary".into());
    }
    let amplitudes = model.execution().edges().amplitudes().to_vec();
    let inputs = model.input_ids().to_vec();
    let outputs = model.output_ids().to_vec();
    let examples = scenes(&vocab, 12, split, None);
    assert_eq!(examples.len(), 96);
    let mut trial = Trial {
        model,
        vocab,
        detail: BufWriter::new(File::create_new(detail)?),
        label: "12\tshort".into(),
        steps: 0,
        targets: 0,
        seconds: 0.,
    };
    writeln!(trial.detail, "stage\trow\tprompt\ttarget\tcontinuation")?;
    println!(
        "animals\tframe\tvocab\tstage\tphase\tupdates\ttrain_targets\trows\tnll\tverb_nll\tteacher1\tteacher2\tfree1\tfree2\texact\tboth_queries\tall_orders\ttrain_seconds"
    );
    let rule = trace()?;
    trial.score_grouped(part, &examples, rule, true, 2)?;
    trial.score_grouped(
        "no-write",
        &examples,
        ActivityTrace { scale: 0., ..rule },
        true,
        2,
    )?;
    if trial.model.execution().edges().amplitudes() != amplitudes
        || trial.model.input_ids() != inputs
        || trial.model.output_ids() != outputs
    {
        return Err("the frozen parameters or port assignments changed during evaluation".into());
    }
    Ok(())
}

pub fn run(args: &[String]) -> TokenResult<()> {
    if let [flag, rest @ ..] = args
        && flag == "--tail"
    {
        return tail::run(rest);
    }
    if let [flag, model, raw] = args
        && matches!(flag.as_str(), "--selectivity" | "--selectivity-validation")
    {
        let split = if flag == "--selectivity" {
            Split::Test
        } else {
            Split::Validation
        };
        return selectivity::run(Path::new(model), Path::new(raw), split);
    }
    if let [flag, rest @ ..] = args
        && flag == "--lengths"
    {
        return lengths::run(rest);
    }
    if let [flag, model] = args
        && flag == "--windows"
    {
        return windows::run(Path::new(model));
    }
    if let [flag, model] = args
        && flag == "--exchange-second"
    {
        return swap::second(Path::new(model));
    }
    if let [flag, model] = args
        && flag == "--exchange"
    {
        return swap::run(Path::new(model));
    }
    if let [flag, part, archive, detail] = args
        && flag == "--replay"
    {
        return replay(part, archive, detail);
    }
    let (prefix, args) = match args {
        [flag, rest @ ..] if flag == "--save-prefix" => (true, rest),
        _ => (false, args),
    };
    let (order, args) = match args {
        [flag, arm, duration, rest @ ..] if flag == "--order" => (Some((arm, duration)), rest),
        _ => (None, args),
    };
    let (composition, args) = match args {
        [flag, mode, rest @ ..] if flag == "--batches" => (Some(mode.as_str()), rest),
        _ => (None, args),
    };
    let [seed, size, mode, detail, archive] = args else {
        return Err(
            "expected --binding-load [--batches ORDER | --order ARM half|all|practice|interval] SEED ANIMALS short|long DETAILS MODEL"
                .into(),
        );
    };
    let seed = seed.parse()?;
    let size = size.parse()?;
    if !matches!(size, 2 | 4 | 12)
        || !matches!(mode.as_str(), "short" | "long")
        || detail == archive
        || Path::new(archive).try_exists()?
    {
        return Err("invalid scale, timing, or output files".into());
    }
    if prefix
        && (size != 12
            || mode != "short"
            || !order.is_some_and(|(a, d)| a == "gate27" && d == "interval"))
    {
        return Err("the shared prefix requires the 12-animal gate27 interval run".into());
    }
    let frame = (mode == "long").then_some(0);
    let vocab = data::vocabulary();
    let train = scenes(&vocab, size, Split::Train, frame);
    let batches = if let Some((arm, duration)) = order {
        if composition.is_some() || frame.is_some() {
            return Err("the order comparison uses short shuffled examples".into());
        }
        match duration.as_str() {
            "practice" => batches::practice(&train, size, arm)?,
            "interval" => batches::interval(&train, size, arm)?,
            _ => batches::constrained(&train, size, arm, duration)?,
        }
    } else if let Some(mode) = composition {
        batches::schedule(&train, size, mode)?
    } else {
        schedule_pairs(train.len() / 8)
            .into_iter()
            .map(Vec::from)
            .collect()
    };
    let (columns, extra) = if order
        .is_some_and(|(_, duration)| matches!(duration.as_str(), "practice" | "interval"))
    {
        let count = batches
            .iter()
            .flatten()
            .filter(|&&i| vocab[train[i][2]] == "Tor")
            .count();
        ("\tgate_first_rows", format!("\t{count}"))
    } else {
        ("", String::new())
    };
    let total = batches.len();
    let batch_size = batches[0].len();
    let spec = Dynamics {
        cells: 1000,
        scale: 1,
        memory: "shared",
    };
    let rule = trace()?;
    let w = vec![weights(8, train[0].len()).remove(0); batch_size];
    let mut trial = Trial {
        model: model(vocab.len(), seed, 3, spec)?,
        vocab,
        detail: BufWriter::new(File::create_new(detail)?),
        label: format!("{seed}\t{size}\t{mode}{extra}"),
        steps: 0,
        targets: 0,
        seconds: 0.,
    };
    writeln!(trial.detail, "stage\trow\tprompt\ttarget\tcontinuation")?;
    println!(
        "seed\tanimals\tframe{columns}\tvocab\tstage\tphase\tupdates\ttrain_targets\trows\tnll\tverb_nll\tteacher1\tteacher2\tfree1\tfree2\texact\tboth_queries\tall_orders\ttrain_seconds"
    );
    trial.score_grouped("fit", &train, rule, false, 2)?;
    for section in batches
        .chunks_exact(total / 4)
        .take(if prefix { 3 } else { 4 })
    {
        for indices in section {
            let input: Vec<_> = indices.iter().map(|&i| train[i].clone()).collect();
            let start = Instant::now();
            let r = trial
                .model
                .train_activity_language_weighted(rule, &input, &w)?;
            trial.seconds += start.elapsed().as_secs_f64();
            assert!(r.loss.is_finite() && r.tokens == batch_size * (train[0].len() - 1));
            trial.targets += r.tokens;
            trial.steps += 1;
        }
        let loss = trial.score_grouped("fit", &train, rule, trial.steps == total, 2)?;
        if trial.steps == total / 2 || trial.steps == 3 * total / 4 {
            assert!(
                trial
                    .model
                    .observe_training_quality(-loss, PhaseBudgets::default())?
                    .is_some()
            );
        }
    }
    if prefix {
        let checkpoint = trial.model.training_checkpoint()?;
        let mut writer = BufWriter::new(File::create_new(archive)?);
        checkpoint.write_with_vocabulary(&trial.vocab, &mut writer)?;
        writer.flush()?;
        return Ok(());
    }
    words::save(Path::new(archive), &trial.model, &trial.vocab)?;
    trial.score_grouped(
        "no-write",
        &train,
        ActivityTrace { scale: 0., ..rule },
        true,
        2,
    )?;
    let alternate = if frame.is_some() { None } else { Some(0) };
    for (name, part, clause) in [
        ("length", Split::Train, alternate),
        ("novel", Split::Train, Some(1)),
        ("validation", Split::Validation, frame),
    ] {
        let rows = scenes(&trial.vocab, size, part, clause);
        if !rows.is_empty() {
            trial.score_grouped(name, &rows, rule, true, 2)?;
        }
    }
    Ok(())
}

#[test]
fn increasing_load_preserves_existing_splits_and_balance() -> TokenResult<()> {
    use std::collections::BTreeSet;
    let v = data::vocabulary();
    for (size, n) in [(2, 1), (4, 6), (12, 42)] {
        let train = scenes(&v, size, Split::Train, None);
        assert_eq!(train.len(), n * 8);
        let mut counts = vec![0; train.len()];
        for batch in schedule_pairs(n) {
            for i in batch {
                counts[i] += 1;
            }
        }
        assert_eq!(counts.iter().sum::<usize>(), 6144);
        assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
        let pairs =
            |rows: &[Vec<usize>]| rows.iter().map(|r| (r[5], r[11])).collect::<BTreeSet<_>>();
        let valid = scenes(&v, size, Split::Validation, Some(0));
        assert_eq!(valid.len(), if size == 12 { 96 } else { 0 });
        assert!(pairs(&train).is_disjoint(&pairs(&valid)));
        assert!(pairs(&train).is_disjoint(&pairs(&data::rows(&v, Split::Test, false))));
        for (i, r) in train.iter().enumerate() {
            assert_eq!(v[r[3]], "steht");
            assert_eq!(v[r[9]], "steht");
            assert_ne!(r[5], r[11]);
            assert_eq!(r[16], train[i ^ 2][22]);
            assert_eq!(r[16], train[i ^ 4][16]);
            assert_eq!(r[16], train[i ^ 1][22]);
        }
    }
    Ok(())
}
