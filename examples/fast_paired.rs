//! H97. Paired assignment loss on the same Fast stream and verb task.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;

use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const VERB: usize = 19;
const TEMPERATURE: f32 = 0.1;
const TRAIN_STORIES: usize = 256;
const BATCH: usize = 4;
const SHUFFLE_SEED: u64 = 94100;

struct Run {
    neurons: u64,
    seed: u64,
    mode: String,
    weight: u32,
    updates: usize,
}

impl Run {
    fn parse() -> TokenResult<Self> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let [neurons, seed, mode, weight, updates] = args.as_slice() else {
            return Err("expected NEURONS SEED fast|no-write WEIGHT UPDATES".into());
        };
        let run = Self {
            neurons: neurons.parse()?,
            seed: seed.parse()?,
            mode: mode.to_owned(),
            weight: weight.parse()?,
            updates: updates.parse()?,
        };
        if !matches!(run.mode.as_str(), "fast" | "no-write")
            || run.neurons < 32
            || !run.neurons.is_multiple_of(4)
            || run.updates == 0
            || !run.updates.is_multiple_of(4)
        {
            return Err(
                "expected a Fast mode, positive width and a multiple of four updates".into(),
            );
        }
        Ok(run)
    }

    fn trace(&self) -> TokenResult<ActivityTrace> {
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: if self.mode == "fast" { 0.65 } else { 0. },
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    fn prefix(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}",
            self.neurons, self.seed, self.mode, self.weight
        )
    }
}

struct Verb {
    correct: bool,
    choice: usize,
    restricted: bool,
    margin: f64,
}

fn next_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

struct Pilot<'a> {
    run: &'a Run,
    model: TokenModel,
    rule: ActivityTrace,
    verbs: Vec<usize>,
    targets: usize,
    prefix_tokens: usize,
}

impl Pilot<'_> {
    fn train(&mut self, update: usize, stories: &[Vec<usize>]) -> TokenResult<()> {
        let start = Instant::now();
        let report = self.model.train_activity_language_paired(
            self.rule,
            stories,
            VERB,
            self.run.weight,
            TEMPERATURE,
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        self.targets += report.tokens;
        if self.run.weight > 0 {
            self.prefix_tokens += stories.len() * VERB;
        }
        println!(
            "{}\ttrain\t{update}\t{}\t{}\t{}\t{:.9}\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t{elapsed:.9}",
            self.run.prefix(),
            self.targets,
            self.prefix_tokens,
            report.tokens,
            report.loss,
        );
        io::stdout().flush()?;
        Ok(())
    }

    fn score(
        &mut self,
        name: &str,
        update: usize,
        stories: &[Vec<usize>],
        rule: ActivityTrace,
    ) -> TokenResult<()> {
        let start = Instant::now();
        let mut predictions = Vec::new();
        let mut verb_nll = 0.0;
        let report = self.model.evaluate_activity_language_observed(
            rule,
            stories,
            |position, target, step| {
                if position != VERB {
                    return;
                }
                let other = stories[predictions.len() ^ 1][VERB];
                let choice = next_token(&step.logits);
                let best_verb = self
                    .verbs
                    .iter()
                    .copied()
                    .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]));
                let target_logit = f64::from(step.logits[target]);
                let maximum = f64::from(step.logits[choice]);
                verb_nll += maximum - target_logit
                    + step
                        .logits
                        .iter()
                        .map(|&x| (f64::from(x) - maximum).exp())
                        .sum::<f64>()
                        .ln();
                predictions.push(Verb {
                    correct: choice == target,
                    choice,
                    restricted: best_verb == Some(target),
                    margin: target_logit - f64::from(step.logits[other]),
                });
            },
        )?;
        let hits = predictions.iter().filter(|v| v.correct).count();
        let restricted = predictions.iter().filter(|v| v.restricted).count();
        let mut paired = 0;
        let mut preferred = 0;
        let mut assigned = 0;
        let mut switched = 0;
        for pair in predictions.chunks_exact(2) {
            paired += usize::from(pair.iter().all(|v| v.correct));
            preferred += usize::from(pair.iter().all(|v| v.margin > 0.));
            assigned += usize::from(pair[0].margin + pair[1].margin > 0.);
            switched += usize::from(pair[0].choice != pair[1].choice);
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{}\t{name}\t{update}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{hits}\t{restricted}\t{paired}\t{preferred}\t{assigned}\t{switched}\t{elapsed:.9}",
            self.run.prefix(),
            self.targets,
            self.prefix_tokens,
            report.tokens,
            report.loss,
            verb_nll / predictions.len() as f64,
        );
        io::stdout().flush()?;
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let run = Run::parse()?;
    let data = corpus::build(TRAIN_STORIES, 64, 64);
    let mut verbs: Vec<_> = data.train.iter().map(|seq| seq[VERB]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    assert_eq!(verbs.len(), 8);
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
    let size = ModelSize {
        neurons: run.neurons,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let head_rate = 0.003 * 64.0 / (run.neurons / 4) as f32;
    let model = TokenModel::from_size_with_width_scaled_head(
        size,
        run.seed,
        1e-4,
        head_rate,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let rule = run.trace()?;
    let mut pilot = Pilot {
        run: &run,
        model,
        rule,
        verbs,
        targets: 0,
        prefix_tokens: 0,
    };
    println!(
        "neurons\tseed\tmode\tweight\tphase\tupdate\ttrain_targets\tprefix_replay_tokens\tscored_targets\tnll_or_objective\tverb_nll\tverbs\trestricted\tpaired\tpreferred\tassigned\tswitched\tseconds"
    );
    pilot.score("validation", 0, &data.validation, rule)?;
    pilot.score("test", 0, &data.test, rule)?;
    let mut indices: Vec<_> = (0..TRAIN_STORIES).collect();
    let mut rng = SplitMix64::new(SHUFFLE_SEED);
    let mut ordered = Vec::new();
    let updates_per_epoch = TRAIN_STORIES / BATCH;
    for update in 0..run.updates {
        let block = update % updates_per_epoch;
        if block == 0 {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
            ordered = pair_order::paired(&indices);
        }
        let batch: Vec<_> = ordered[block * BATCH..(block + 1) * BATCH]
            .iter()
            .map(|&i| data.train[i].clone())
            .collect();
        pilot.train(update + 1, &batch)?;
        if (update + 1).is_multiple_of(run.updates / 4) {
            pilot.score("validation", update + 1, &data.validation, rule)?;
        }
    }
    pilot.score("test", run.updates, &data.test, rule)?;
    if run.mode == "fast" {
        pilot.score(
            "test-no-write",
            run.updates,
            &data.test,
            ActivityTrace { scale: 0., ..rule },
        )?;
    }
    Ok(())
}
