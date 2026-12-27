//! H101: direct Fast language training with a fixed topology and learning rate.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;

use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult,
};

const VERB: usize = 19;
const TRAIN: usize = 256;
const BATCH: usize = 4;
const UPDATES: usize = 1024;

fn score(
    model: &mut NeuralTokenModel,
    stories: &[Vec<usize>],
    rule: ActivityTrace,
    prefix: &str,
) -> TokenResult<()> {
    let mut correct = 0;
    let mut verb_loss = 0.;
    let mut verbs = Vec::new();
    let report =
        model.evaluate_activity_language_observed(rule, stories, |position, target, step| {
            let logits = &step.logits;
            let choice = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            correct += usize::from(choice == target);
            if position == VERB {
                let other = stories[verbs.len() ^ 1][VERB];
                let maximum = f64::from(logits[choice]);
                let gold = f64::from(logits[target]);
                verb_loss += maximum - gold
                    + logits
                        .iter()
                        .map(|&x| (f64::from(x) - maximum).exp())
                        .sum::<f64>()
                        .ln();
                verbs.push((choice == target, gold - f64::from(logits[other])));
            }
        })?;
    assert_eq!(report.tokens, stories.len() * (corpus::LEN - 1));
    assert_eq!(verbs.len(), stories.len());
    let hits = verbs.iter().filter(|v| v.0).count();
    let pairs = verbs.chunks_exact(2).filter(|v| v[0].0 && v[1].0).count();
    let assigned = verbs
        .chunks_exact(2)
        .filter(|v| v[0].1 + v[1].1 > 0.)
        .count();
    println!(
        "{prefix}\t{}\t{:.9}\t{correct}\t{:.9}\t{hits}\t{pairs}\t{assigned}",
        report.tokens,
        report.loss,
        verb_loss / verbs.len() as f64
    );
    Ok(())
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [seed, weight] = args.as_slice() else {
        return Err("expected SEED WEIGHT".into());
    };
    let (seed, weight) = (seed.parse()?, weight.parse()?);
    if !(13501..=13503).contains(&seed) || !matches!(weight, 0 | 16) {
        return Err("invalid H101 pair run".into());
    }
    let data = corpus::build(TRAIN, 64, 64);
    assert_eq!(data.vocab.len(), 135);
    for split in [&data.train, &data.validation, &data.test] {
        assert!(split.chunks_exact(2).all(|pair| {
            pair[0]
                .iter()
                .zip(&pair[1])
                .enumerate()
                .filter_map(|(i, (a, b))| (a != b).then_some(i))
                .eq([10, VERB])
        }));
    }
    let mut model = NeuralTokenModel::from_size(
        1000,
        135,
        16,
        NeuralTokenConfig {
            input_amplitude: 0.9,
            temperature: 0.125,
            learning_rate: 0.001,
            seed,
        },
    )?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    println!(
        "seed\tweight\tphase\tupdates\ttrain_targets\treplay_inputs\ttrain_ticks\tscored\tnll\tcorrect\tverb_nll\tverbs\tpairs\tassigned"
    );
    let mut rng = SplitMix64::new(94100);
    let mut indices: Vec<_> = (0..TRAIN).collect();
    let (mut updates, mut targets, mut replay) = (0, 0, 0);
    score(
        &mut model,
        &data.validation,
        rule,
        &format!("{seed}\t{weight}\tvalidation\t0\t0\t0\t0"),
    )?;
    while updates < UPDATES {
        for i in (1..TRAIN).rev() {
            indices.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let order = pair_order::paired(&indices);
        for ids in order.chunks_exact(BATCH) {
            let batch: Vec<_> = ids.iter().map(|&i| data.train[i].clone()).collect();
            let report = if weight == 0 {
                model.train_activity_language(rule, &batch)?
            } else {
                replay += VERB * batch.len();
                model.train_activity_language_paired(rule, &batch, VERB, weight, 0.1)?
            };
            targets += report.tokens;
            updates += 1;
        }
        if matches!(updates, 256 | 512 | UPDATES) {
            let counts = format!("{updates}\t{targets}\t{replay}\t{}", (targets + replay) * 4);
            score(
                &mut model,
                &data.validation,
                rule,
                &format!("{seed}\t{weight}\tvalidation\t{counts}"),
            )?;
            if updates == UPDATES {
                assert_eq!(targets, 90_112);
                assert_eq!(model.execution().edges().len(), 16000);
                score(
                    &mut model,
                    &data.test,
                    rule,
                    &format!("{seed}\t{weight}\ttest\t{counts}"),
                )?;
                score(
                    &mut model,
                    &data.test,
                    ActivityTrace { scale: 0., ..rule },
                    &format!("{seed}\t{weight}\ttest-no-write\t{counts}"),
                )?;
            }
        }
    }
    Ok(())
}
