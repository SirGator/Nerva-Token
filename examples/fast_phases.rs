//! H96. Three-phase training with the native Fast language objective.
#[path = "fast_language/corpus.rs"]
mod corpus;

use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const TRAIN_STORIES: usize = 256;
const SHUFFLE_SEED: u64 = 94100;

struct Run {
    neurons: u64,
    seed: u64,
    arm: String,
    updates: usize,
    interval: usize,
    batch: usize,
    cases: usize,
}

impl Run {
    fn parse() -> TokenResult<Self> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let [neurons, seed, arm, updates, interval, batch, cases] = args.as_slice() else {
            return Err("expected NEURONS SEED fixed|scheduled|local|plastic UPDATES INTERVAL BATCH EVAL_STORIES".into());
        };
        let run = Self {
            neurons: neurons.parse()?,
            seed: seed.parse()?,
            arm: arm.clone(),
            updates: updates.parse()?,
            interval: interval.parse()?,
            batch: batch.parse()?,
            cases: cases.parse()?,
        };
        if run.neurons < 32
            || !matches!(
                run.arm.as_str(),
                "fixed" | "scheduled" | "local" | "plastic"
            )
            || run.interval == 0
            || !run.updates.is_multiple_of(run.interval)
            || run.updates / run.interval < 3
            || run.batch == 0
            || !TRAIN_STORIES.is_multiple_of(run.batch)
            || !(1..=64).contains(&run.cases)
        {
            return Err(
                "expected a valid width, arm, batch and at least three whole evaluation intervals"
                    .into(),
            );
        }
        Ok(run)
    }

    fn trace(&self) -> TokenResult<ActivityTrace> {
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    fn phase_intervals(&self) -> u64 {
        // For the 3-update smoke test, each phase gets a single interval.
        (self.updates / self.interval / 4).max(1) as u64
    }

    fn prefix(&self) -> String {
        format!("{}\t{}\t{}", self.neurons, self.seed, self.arm)
    }

    fn growth(&self) -> TokenResult<GradientGrowth> {
        let maximum = if self.neurons >= 999_999 {
            1_000_000
        } else {
            self.neurons + 64
        };
        Ok(GradientGrowth {
            minimum_descent: 0.0,
            max_neurons: maximum as usize,
            initial_weight: Weight::new(0.02)?,
        })
    }
}

fn phase(model: &TokenModel) -> &'static str {
    match model.phase_scheduler().map(PhaseScheduler::phase) {
        None => "fixed",
        Some(TrainingPhase::Development) => "development",
        Some(TrainingPhase::Consolidation) => "consolidation",
        Some(TrainingPhase::FineTuning) => "fine-tuning",
    }
}

fn peak_rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(value.parse()?)
}

struct Pilot<'a> {
    run: &'a Run,
    model: TokenModel,
    trace: ActivityTrace,
    count: usize,
}

impl Pilot<'_> {
    fn score(&mut self, label: &str, update: usize, stories: &[Vec<usize>]) -> TokenResult<f32> {
        let start = Instant::now();
        let mut hits = 0;
        let mut paired = 0;
        let mut first = None;
        let report = self.model.evaluate_activity_language_observed(
            self.trace,
            stories,
            |position, target, step| {
                if position == 19 {
                    let prediction = step
                        .logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0;
                    let correct = target == prediction;
                    hits += usize::from(correct);
                    if let Some(previous) = first.take() {
                        paired += usize::from(previous && correct);
                    } else {
                        first = Some(correct);
                    }
                }
            },
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        let lane = self.model.execution().edges();
        println!(
            "{}\t{label}\t{update}\t{}\t{}\t{}\t{}\t{}\t{:.9}\t{hits}\t{paired}\t0\t0\t0\t0\tNA\t{elapsed:.9}\t{}",
            self.run.prefix(),
            phase(&self.model),
            self.count,
            lane.rows(),
            lane.len(),
            report.tokens,
            report.loss,
            peak_rss()?,
        );
        io::stdout().flush()?;
        Ok(report.loss)
    }

    fn step(&mut self, number: usize, batch: &[Vec<usize>]) -> TokenResult<()> {
        let name = phase(&self.model);
        let plastic = self.run.arm == "plastic";
        let growth = (plastic && name == "development")
            .then(|| self.run.growth())
            .transpose()?;
        let pruning = (plastic && name == "consolidation").then_some(GradientPruning {
            max_weight: Weight::new(0.07)?,
            max_importance: 1e-4,
            max_removals: 4,
        });
        let local = matches!(self.run.arm.as_str(), "local" | "plastic").then_some(LocalOja {
            learning_rate: 0.0005,
        });
        let factor = self
            .model
            .phase_settings()
            .map_or(1.0, |p| p.learning_rate_factor);
        let start = Instant::now();
        let (report, plan) = self
            .model
            .train_activity_language_with_structure(self.trace, batch, growth, pruning, local)?;
        let elapsed = start.elapsed().as_secs_f64();
        self.count += report.tokens;
        let lane = self.model.execution().edges();
        println!(
            "{}\ttrain\t{number}\t{name}\t{}\t{}\t{}\t{}\t{:.9}\tNA\tNA\t{}\t{}\t{}\t{}\t{factor:.3}\t{elapsed:.9}\t{}",
            self.run.prefix(),
            self.count,
            lane.rows(),
            lane.len(),
            report.tokens,
            report.loss,
            plan.neurons.len(),
            plan.synapses.len(),
            plan.removed_neurons.len(),
            plan.removed_synapses.len(),
            peak_rss()?,
        );
        io::stdout().flush()?;
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let run = Run::parse()?;
    let data = corpus::build(TRAIN_STORIES, 64, 64);
    let validation = &data.validation[..run.cases];
    let test = &data.test[..run.cases];
    let size = ModelSize {
        neurons: run.neurons,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let width = 2 + (run.neurons - 6) / 4;
    let rate = 0.003 * 64.0 / width as f32;
    let start = Instant::now();
    let mut model = TokenModel::from_size_with_width_scaled_head(
        size,
        run.seed,
        1e-4,
        rate,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let initialized = start.elapsed().as_secs_f64();
    if run.arm != "fixed" {
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            stability_windows: u32::MAX,
            yield_windows: u32::MAX,
            max_development_evaluations: run.phase_intervals(),
            max_consolidation_evaluations: run.phase_intervals(),
            ..TransitionConfig::default()
        })?);
    }
    let mut pilot = Pilot {
        run: &run,
        model,
        trace: run.trace()?,
        count: 0,
    };

    println!(
        "neurons\tseed\tarm\tstage\tupdate\tphase\ttargets\tlive_neurons\tlive_edges\tscored\tnll\tverbs\tpairs\tadded_neurons\tadded_edges\tremoved_neurons\tremoved_edges\trate_factor\tseconds\tpeak_rss_kib"
    );
    println!(
        "{}\tbuild\t0\t{}\t0\t{}\t{}\t0\tNA\tNA\tNA\t0\t0\t0\t0\tNA\t{initialized:.9}\t{}",
        run.prefix(),
        phase(&pilot.model),
        run.neurons,
        run.neurons * 16,
        peak_rss()?,
    );
    io::stdout().flush()?;
    pilot.score("test", 0, test)?;
    if run.updates > 3 {
        pilot.score("validation", 0, validation)?;
    }
    let mut indices: Vec<_> = (0..TRAIN_STORIES).collect();
    let mut rng = SplitMix64::new(SHUFFLE_SEED);
    let batches = TRAIN_STORIES / run.batch;
    for update in 0..run.updates {
        let block = update % batches;
        if block == 0 {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
        }
        let batch: Vec<_> = indices
            .chunks_exact(run.batch)
            .nth(block)
            .unwrap()
            .iter()
            .map(|&i| data.train[i].clone())
            .collect();
        let number = update + 1;
        pilot.step(number, &batch)?;
        if number.is_multiple_of(run.interval) {
            let loss = pilot.score("validation", number, validation)?;
            if run.arm != "fixed"
                && let Some(event) = pilot
                    .model
                    .observe_training_quality(-loss, PhaseBudgets::default())?
            {
                eprintln!(
                    "{}\t{number}\t{:?}\t{:?}\t{:?}",
                    run.prefix(),
                    event.from,
                    event.to,
                    event.reason
                );
            }
        }
    }
    pilot.score("test", run.updates, test)?;
    Ok(())
}
