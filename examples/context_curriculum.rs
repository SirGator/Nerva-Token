//! H98. Same next-token objective, move the verb exposure earlier or later.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_scores.rs"]
mod pair_scores;

use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::num::NonZeroUsize;

use pair_scores::VERB;
const TARGETS: usize = corpus::LEN - 1;
const EPOCHS: usize = 16;

fn weights(arm: &str, epoch: usize) -> [u32; TARGETS] {
    let (verb, rest) = match arm {
        "Constant" => (32, 1),
        "Early" | "Late" if (arm == "Early") == (epoch <= EPOCHS / 2) => (53, 0),
        "Early" | "Late" => (11, 2),
        _ => unreachable!(),
    };
    let mut row = [rest; TARGETS];
    row[VERB - 1] = verb;
    row
}

fn schedule() -> impl Iterator<Item = (usize, Vec<usize>)> {
    let mut order: Vec<_> = (0..256).collect();
    let mut rng = SplitMix64::new(94100);
    (1..=EPOCHS).map(move |epoch| {
        for k in (1..order.len()).rev() {
            let j = (rng.next_u64() % (k as u64 + 1)) as usize;
            order.swap(k, j);
        }
        (epoch, order.clone())
    })
}

struct Pilot {
    model: TokenModel,
    trace: ActivityTrace,
    seed: u64,
    arm: String,
    verbs: Vec<usize>,
}

impl Pilot {
    fn new(seed: u64, arm: String, data: &corpus::Corpus) -> TokenResult<Self> {
        let shape = ModelSize {
            neurons: 1000,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: corpus::LEN as u64,
            vocabulary_size: data.vocab.len() as u64,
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
        let mut verbs: Vec<_> = data.train.iter().map(|r| r[VERB]).collect();
        verbs.sort_unstable();
        verbs.dedup();
        assert_eq!(verbs.len(), 8);
        Ok(Self {
            model,
            trace,
            seed,
            arm,
            verbs,
        })
    }

    fn score(&mut self, phase: &str, update: usize, data: &[Vec<usize>]) -> TokenResult<()> {
        let mut rule = self.trace;
        if phase == "test-no-write" {
            rule.scale = 0.;
        }
        let scores = pair_scores::measure(&mut self.model, data, rule, &self.verbs)?;
        println!(
            "{}\t{}\t{phase}\t{update}\t{}\t{}\t{:.9}\t{:.9}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.seed,
            self.arm,
            update * 4 * TARGETS,
            scores.report.tokens,
            scores.report.loss,
            scores.verb_nll,
            scores.verbs,
            scores.restricted,
            scores.paired,
            scores.preferred,
            scores.switched,
            scores.assigned
        );
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [seed, arm] = args.as_slice() else {
        return Err("expected SEED Constant|Early|Late".into());
    };
    let seed = seed.parse()?;
    if !(13501..=13503).contains(&seed) || !matches!(arm.as_str(), "Constant" | "Early" | "Late") {
        return Err("invalid H98 seed or curriculum".into());
    }
    let data = corpus::build(256, 64, 64);
    let mut run = Pilot::new(seed, arm.clone(), &data)?;
    println!(
        "seed\tarm\tphase\tupdate\ttrain_targets\tscored_targets\tnll\tverb_nll\tverb_hits\trestricted\tpaired\tpreference\tswitched\tassigned"
    );
    run.score("test", 0, &data.test)?;
    run.score("validation", 0, &data.validation)?;
    for (epoch, order) in schedule() {
        let weight = vec![weights(arm, epoch).to_vec(); 4];
        for ids in order.as_chunks::<4>().0 {
            let batch = ids.map(|i| data.train[i].clone());
            let report = run
                .model
                .train_activity_language_weighted(run.trace, &batch, &weight)?;
            assert_eq!(report.tokens, 4 * TARGETS);
        }
        if epoch % 4 == 0 {
            run.score("validation", epoch * 64, &data.validation)?;
        }
    }
    run.score("test", 1024, &data.test)?;
    run.score("test-no-write", 1024, &data.test)
}

#[test]
fn same_budget_for_each_story_and_target() {
    for arm in ["Constant", "Early", "Late"] {
        let mut total = [[0; TARGETS]; 256];
        for (epoch, order) in schedule() {
            let w = weights(arm, epoch);
            assert_eq!(w.iter().sum::<u32>(), 53);
            assert_eq!(order.len(), 256);
            let mut seen = [false; 256];
            for index in order {
                assert!(!seen[index]);
                seen[index] = true;
                for (sum, add) in total[index].iter_mut().zip(w) {
                    *sum += add;
                }
            }
        }
        let mut expected = [16; TARGETS];
        expected[VERB - 1] = 512;
        assert!(total.iter().all(|row| *row == expected));
    }
}

#[test]
fn reverse_order_swaps_only_the_two_halves() {
    let mut only = [0; TARGETS];
    only[18] = 53;
    assert_eq!(weights("Early", 8), only);
    assert_eq!(weights("Late", 9), only);
    assert_eq!(weights("Early", 9)[18], 11);
    assert_eq!(weights("Constant", 1)[18], 32);
    for e in 1..=EPOCHS {
        assert_eq!(weights("Early", e), weights("Late", EPOCHS + 1 - e));
    }
}
