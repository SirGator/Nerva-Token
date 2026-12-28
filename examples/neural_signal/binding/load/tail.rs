//! Change only which previously developed examples share the final updates.
use super::*;
use nerva::training::TrainingPhase;
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenModel};
use std::io::BufReader;

const SIZE: usize = 12;
const QUARTER: usize = 3024;

fn plan(rows: &[Vec<usize>], arm: &str) -> TokenResult<Vec<Vec<usize>>> {
    if rows.len() != 336 {
        return Err("expected all 42 training octets".into());
    }
    match arm {
        "random" => Ok(batches::interval(rows, SIZE, "gate27")?.split_off(3 * QUARTER)),
        "paired" | "balanced" => batches::schedule_steps(rows, SIZE, arm, QUARTER),
        "crossed" | "reversed" => {
            // Bits 0,1,2 exchange assignments, questions and mention order.
            let (vary, fixed) = if arm == "crossed" { (1, 4) } else { (4, 1) };
            let mut rng = SplitMix64::new(14912);
            let mut plan = Vec::with_capacity(QUARTER);
            for _ in 0..108 {
                let mut groups = Vec::new();
                for base in (0..rows.len()).step_by(8) {
                    for i in [base, base + fixed] {
                        groups.push([i, i ^ vary, i ^ 2, i ^ vary ^ 2]);
                    }
                }
                data::shuffle(&mut rng, &mut groups);
                for batch in groups.chunks_exact(3) {
                    plan.push(batch.iter().flatten().copied().collect());
                }
            }
            Ok(plan)
        }
        _ => Err("unknown fine-tuning order".into()),
    }
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [arm, seed, prefix, detail, archive] = args else {
        return Err("expected --tail ARM SEED PREFIX DETAILS MODEL".into());
    };
    if detail == archive || Path::new(archive).try_exists()? {
        return Err("expected two new output files".into());
    }
    let seed: u64 = seed.parse()?;
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(prefix)?))?;
    let model = NeuralTokenModel::from_checkpoint(&checkpoint)?;
    if vocab != data::vocabulary()
        || model.ticks_per_token() != 3
        || model.execution().edges().rows() != 1000
        || model.execution().edges().len() != 16000
        || model.phase_scheduler().map(|p| p.phase()) != Some(TrainingPhase::FineTuning)
    {
        return Err("expected the checkpoint at entry to the third phase".into());
    }
    let train = scenes(&vocab, SIZE, Split::Train, None);
    let valid = scenes(&vocab, SIZE, Split::Validation, None);
    let batches = plan(&train, arm)?;
    let rule = trace()?;
    let w = vec![weights(8, train[0].len()).remove(0); SIZE];
    let mut trial = Trial {
        model,
        vocab,
        detail: BufWriter::new(File::create_new(detail)?),
        label: format!("{seed}\t{arm}"),
        steps: 3 * QUARTER,
        targets: 3 * QUARTER * SIZE * 25,
        seconds: 0.,
    };
    writeln!(trial.detail, "stage\trow\tprompt\ttarget\tcontinuation")?;
    println!(
        "seed\tarm\tvocab\tstage\tphase\tupdates\ttrain_targets\trows\tnll\tverb_nll\tteacher1\tteacher2\tfree1\tfree2\texact\tboth_queries\tall_orders\ttrain_seconds"
    );
    for indices in batches {
        let input: Vec<_> = indices.iter().map(|&i| train[i].clone()).collect();
        let start = Instant::now();
        let r = trial
            .model
            .train_activity_language_weighted(rule, &input, &w)?;
        trial.seconds += start.elapsed().as_secs_f64();
        assert!(r.loss.is_finite() && r.tokens == SIZE * 25);
        trial.targets += r.tokens;
        trial.steps += 1;
    }
    assert_eq!((trial.steps, trial.targets), (12096, 3628800));
    trial.score_grouped("fit", &train, rule, true, 2)?;
    words::save(Path::new(archive), &trial.model, &trial.vocab)?;
    trial.score_grouped("validation", &valid, rule, true, 2)?;
    trial.score_grouped(
        "no-write",
        &valid,
        ActivityTrace { scale: 0., ..rule },
        true,
        2,
    )?;
    Ok(())
}

#[test]
fn branches_cover_each_example_once_per_epoch_and_replay_random_exactly() -> TokenResult<()> {
    let train = scenes(&data::vocabulary(), 12, Split::Train, None);
    for arm in ["random", "paired", "balanced", "crossed", "reversed"] {
        let batches = plan(&train, arm)?;
        assert_eq!(batches.len(), QUARTER);
        for epoch in batches.chunks_exact(28) {
            let mut rows: Vec<_> = epoch.iter().flatten().copied().collect();
            rows.sort_unstable();
            assert!(rows.into_iter().eq(0..336));
            for batch in epoch {
                assert_eq!(batch.len(), SIZE);
                if matches!(arm, "crossed" | "reversed") {
                    let vary = if arm == "crossed" { 1 } else { 4 };
                    for group in batch.chunks_exact(4) {
                        let i = group[0];
                        assert_eq!(group, [i, i ^ vary, i ^ 2, i ^ 2 ^ vary]);
                    }
                }
                if arm == "balanced" {
                    let mut sounds: Vec<_> = batch.iter().map(|&i| train[i][16]).collect();
                    sounds.sort_unstable();
                    sounds.dedup();
                    assert_eq!(sounds.len(), SIZE);
                }
            }
        }
        if arm == "random" {
            assert_eq!(batches, batches::interval(&train, SIZE, "gate27")?[9072..]);
        }
    }
    assert!(plan(&train, "unknown").is_err());
    Ok(())
}
