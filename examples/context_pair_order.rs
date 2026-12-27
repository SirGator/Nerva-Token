//! H97. Change only minibatch membership, leaving the Fast language loss alone.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;

use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::num::NonZeroUsize;

const VERB: usize = 19;

fn permute(indices: &mut [usize], rng: &mut SplitMix64) {
    for k in (1..indices.len()).rev() {
        let j = (rng.next_u64() % (k as u64 + 1)) as usize;
        indices.swap(k, j);
    }
}

fn batch_order(shuffled: &[usize], arm: &str) -> Vec<usize> {
    if arm == "Shuffle" {
        return shuffled.to_vec();
    }
    let mut order = pair_order::paired(shuffled);
    if arm == "Split" {
        for block in order.as_chunks_mut::<8>().0 {
            let [a, b, c, d, e, f, g, h] = *block;
            *block = [a, c, e, g, b, d, f, h];
        }
    }
    order
}

struct Pilot {
    model: TokenModel,
    trace: ActivityTrace,
    seed: u64,
    arm: String,
    verbs: Vec<usize>,
}

impl Pilot {
    fn score(&mut self, phase: &str, update: usize, rows: &[Vec<usize>]) -> TokenResult<()> {
        let mut rule = self.trace;
        if phase == "test-no-write" {
            rule.scale = 0.;
        }
        let mut predictions = Vec::new();
        let mut restricted = 0;
        let mut hits = 0;
        let mut margins = Vec::new();
        let report =
            self.model
                .evaluate_activity_language_observed(rule, rows, |pos, target, step| {
                    if pos == VERB {
                        let best =
                            |&a: &usize, &b: &usize| step.logits[a].total_cmp(&step.logits[b]);
                        let guess = (0..step.logits.len()).max_by(best).unwrap();
                        hits += usize::from(guess == target);
                        restricted +=
                            usize::from(self.verbs.iter().copied().max_by(best) == Some(target));
                        let other = rows[predictions.len() ^ 1][VERB];
                        margins
                            .push(f64::from(step.logits[target]) - f64::from(step.logits[other]));
                        predictions.push(guess);
                    }
                })?;
        let mut paired = 0;
        let mut preference = 0;
        let mut switched = 0;
        assert_eq!(rows.len(), predictions.len());
        for i in (0..rows.len()).step_by(2) {
            paired += usize::from(
                predictions[i] == rows[i][VERB] && predictions[i + 1] == rows[i + 1][VERB],
            );
            preference += usize::from(margins[i] > 0. && margins[i + 1] > 0.);
            switched += usize::from(predictions[i] != predictions[i + 1]);
        }
        let margin = margins.iter().sum::<f64>() / rows.len() as f64;
        println!(
            "{}\t{}\t{phase}\t{update}\t{}\t{}\t{:.9}\t{hits}\t{restricted}\t{paired}\t{preference}\t{switched}\t{margin:.12}",
            self.seed,
            self.arm,
            update * 88,
            report.tokens,
            report.loss
        );
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [seed, arm] = args.as_slice() else {
        return Err("expected SEED Shuffle|Paired|Split".into());
    };
    let seed = seed.parse()?;
    if !(13501..=13503).contains(&seed) || !matches!(arm.as_str(), "Shuffle" | "Paired" | "Split") {
        return Err("invalid H97 seed or order".into());
    }
    let corpus = corpus::build(256, 64, 64);
    let shape = ModelSize {
        neurons: 1000,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: corpus.vocab.len() as u64,
    };
    let model = TokenModel::from_size_with_width_scaled_head(
        shape,
        seed,
        1e-4,
        0.003 * 64. / 250.,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let trace = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut verbs: Vec<_> = corpus.train.iter().map(|r| r[VERB]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    assert_eq!(verbs.len(), 8);
    let mut pilot = Pilot {
        model,
        trace,
        seed,
        arm: arm.clone(),
        verbs,
    };
    println!(
        "seed\tarm\tphase\tupdate\ttrain_targets\tscored_targets\tnll\tverb_hits\trestricted\tpaired\tpreference\tswitched\tmargin"
    );
    pilot.score("test", 0, &corpus.test)?;
    pilot.score("validation", 0, &corpus.validation)?;
    let mut indices: Vec<_> = (0..256).collect();
    let mut rng = SplitMix64::new(94100);
    for epoch in 1..=16 {
        permute(&mut indices, &mut rng);
        let order = batch_order(&indices, arm);
        for batch in order.as_chunks::<4>().0 {
            let data: Vec<_> = batch.iter().map(|&i| corpus.train[i].clone()).collect();
            let report = pilot.model.train_activity_language(trace, &data)?;
            assert_eq!(report.tokens, 88);
        }
        if epoch % 4 == 0 {
            pilot.score("validation", epoch * 64, &corpus.validation)?;
        }
    }
    pilot.score("test", 1024, &corpus.test)?;
    pilot.score("test-no-write", 1024, &corpus.test)
}

#[test]
fn first_member_follows_the_original_shuffle() {
    let source = [7, 4, 3, 5, 6, 2, 0, 1];
    assert_eq!(batch_order(&source, "Paired"), [7, 6, 4, 5, 3, 2, 0, 1]);
    assert_eq!(batch_order(&source, "Split"), [7, 4, 3, 0, 6, 5, 2, 1]);
}

#[test]
fn batches_preserve_the_examples_and_separate_only_adjacent_updates() {
    let all: Vec<_> = (0..256).collect();
    let mut shuffled = all.clone();
    let mut rng = SplitMix64::new(94100);
    let mut random_pairs = 0;
    for _ in 0..16 {
        permute(&mut shuffled, &mut rng);
        let together = batch_order(&shuffled, "Paired");
        let apart = batch_order(&shuffled, "Split");
        assert_eq!(shuffled, batch_order(&shuffled, "Shuffle"));
        for order in [&shuffled, &together, &apart] {
            let mut ids = order.clone();
            ids.sort_unstable();
            assert_eq!(ids, all);
        }
        for (pair_block, split_block) in together
            .as_chunks::<8>()
            .0
            .iter()
            .zip(apart.as_chunks::<8>().0)
        {
            for j in 0..4 {
                assert_eq!(pair_block[2 * j], split_block[j]);
                assert_eq!(pair_block[2 * j + 1], split_block[j + 4]);
                assert_eq!(split_block[j] ^ 1, split_block[j + 4]);
            }
        }
        for batch in shuffled.as_chunks::<4>().0 {
            random_pairs += batch
                .iter()
                .filter(|&&id| id % 2 == 0 && batch.contains(&(id ^ 1)))
                .count();
        }
    }
    assert_eq!(random_pairs, 22);
}
