//! H100. Input coding on the same Fast graph with the same learned readout.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/input_codes.rs"]
mod input_codes;
#[path = "fast_language/pair_order.rs"]
mod pair_order;
#[path = "fast_language/pair_scores.rs"]
mod pair_scores;
#[path = "fast_language/rollout.rs"]
mod rollout;

use nerva_token::{
    ActivityTrace, GraphOutput, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use pair_scores::VERB;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const BATCH: usize = 4;
const TRAIN: usize = 256;
const EMPTY: &str = "NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA";

fn rms_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64)
        .sqrt()
}

fn peak_rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let count = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(count.parse()?)
}

struct Pilot {
    model: TokenModel,
    rule: ActivityTrace,
    prefix: String,
    arm: String,
    verbs: Vec<usize>,
    drive: Vec<f32>,
    features: Vec<f32>,
    start_rms: f64,
}

impl Pilot {
    fn row(
        &self,
        phase: &str,
        update: usize,
        scored: usize,
        metrics: &str,
        seconds: f64,
    ) -> TokenResult<()> {
        println!(
            "{}\t{phase}\t{update}\t{}\t{scored}\t{metrics}\t{seconds:.9}\t{}",
            self.prefix,
            BATCH * (corpus::LEN - 1) * update,
            peak_rss()?,
        );
        io::stdout().flush()?;
        Ok(())
    }

    fn score(
        &mut self,
        phase: &str,
        update: usize,
        stories: &[Vec<usize>],
        rule: ActivityTrace,
    ) -> TokenResult<()> {
        let start = Instant::now();
        let mut current = Vec::new();
        let score = if phase == "validation" {
            pair_scores::measure_observed(&mut self.model, stories, rule, &self.verbs, |step| {
                current.extend_from_slice(&step.features);
            })?
        } else {
            pair_scores::measure(&mut self.model, stories, rule, &self.verbs)?
        };
        let drift = if phase == "validation" {
            if update == 0 {
                self.start_rms = (current.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
                    / current.len() as f64)
                    .sqrt();
                self.features = current;
                format!("{:.9}\t0.000000000", self.start_rms)
            } else {
                format!(
                    "{:.9}\t{:.9}",
                    self.start_rms,
                    rms_distance(&self.features, &current)
                )
            }
        } else {
            "NA\tNA".to_owned()
        };
        self.row(
            phase,
            update,
            score.report.tokens,
            &format!(
                "{:.9}\t{:.9}\t{}\t{}\t{}\t{}\t{}\t{}\tNA\tNA\tNA\t{drift}",
                score.report.loss,
                score.verb_nll,
                score.verbs,
                score.restricted,
                score.paired,
                score.preferred,
                score.assigned,
                score.switched
            ),
            start.elapsed().as_secs_f64(),
        )
    }

    fn train(&mut self, update: usize, stories: &[Vec<usize>]) -> TokenResult<()> {
        let start = Instant::now();
        let report = if self.arm.ends_with("+out") {
            self.model
                .train_activity_language_fixed_interfaces(self.rule, stories)?
        } else if self.arm.ends_with("+pair") {
            self.model
                .train_activity_language_paired_fixed_input(self.rule, stories, VERB, 16, 0.1)?
        } else if self.arm == "a" {
            self.model.train_activity_language(self.rule, stories)?
        } else {
            self.model
                .train_activity_language_fixed_input(self.rule, stories)?
        };
        self.row(
            "train",
            update,
            report.tokens,
            &format!(
                "{:.9}\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA",
                report.loss
            ),
            start.elapsed().as_secs_f64(),
        )
    }
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [neurons, seed, arm, updates] = args.as_slice() else {
        return Err("expected NEURONS SEED INPUT_ARM[+out|+pair] UPDATES".into());
    };
    let (neurons, seed, updates): (u64, u64, usize) =
        (neurons.parse()?, seed.parse()?, updates.parse()?);
    if neurons < 540 || !neurons.is_multiple_of(4) || updates == 0 || !updates.is_multiple_of(4) {
        return Err("invalid size or update count".into());
    }
    let data = corpus::build(TRAIN, 64, 64);
    let vocab = data.vocab.len();
    let setup = Instant::now();
    let size = ModelSize {
        neurons,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: vocab as u64,
    };
    let mut model = TokenModel::from_size_with_width_scaled_head(
        size,
        seed,
        1e-4,
        0.003 * 64.0 / (neurons / 4) as f32,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let (input, followup) = arm.split_once('+').unwrap_or((arm, ""));
    if input != arm {
        if !matches!(input, "b" | "b-unit" | "c" | "d" | "e" | "f") {
            return Err("follow-up runs require a fixed input arm".into());
        }
        match followup {
            "out" => {
                model.configure_graph_output(
                    GraphOutput::Distributed {
                        width: 32,
                        seed: 99100,
                    },
                    true,
                )?;
            }
            "pair" => {}
            _ => return Err("unknown input follow-up".into()),
        }
    }
    input_codes::install(&mut model, input)?;
    let drive = input_codes::drive(&mut model)?;
    let width = model.config().embedding_dim;
    let l2 = drive
        .chunks_exact(width)
        .map(|r| r.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt())
        .sum::<f64>()
        / vocab as f64;
    let peak = drive.iter().map(|x| x.abs()).fold(0., f32::max);
    let active = drive.iter().filter(|&&x| x != 0.).count() as f64 / vocab as f64;
    let edge_count = model.execution().edges().len();
    let decoder = if followup == "out" {
        0
    } else {
        vocab * (model.config().readout_width + 1)
    };
    let learned = edge_count + decoder + 2 + if arm == "a" { width * vocab } else { 0 };
    let prefix = format!(
        "{neurons}\t{seed}\t{arm}\t{width}\t{edge_count}\t{learned}\t{l2:.9}\t{peak:.9}\t{active:.6}"
    );
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut verbs: Vec<_> = data.train.iter().map(|seq| seq[VERB]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    let mut pilot = Pilot {
        model,
        rule,
        arm: arm.clone(),
        verbs,
        prefix,
        drive,
        features: Vec::new(),
        start_rms: 0.,
    };
    println!(
        "neurons\tseed\tarm\tinputs\tedges\tlearned\tdrive_l2\tdrive_peak\tdrive_active\tphase\tupdate\ttrain_targets\tscored\tnll\tverb_nll\tverbs\trestricted\tpaired\tpreferred\tassigned\tswitched\tfree_verbs\tfree_pairs\tfree_endings\tfeature_start_rms\tfeature_drift\tseconds\tpeak_rss_kib"
    );
    pilot.row("build", 0, 0, EMPTY, setup.elapsed().as_secs_f64())?;
    pilot.score("validation", 0, &data.validation, rule)?;
    pilot.score("test", 0, &data.test, rule)?;
    let mut indices: Vec<_> = (0..TRAIN).collect();
    let mut rng = SplitMix64::new(94100);
    let mut ordered = Vec::new();
    let per_epoch = TRAIN / BATCH;
    for update in 0..updates {
        let block = update % per_epoch;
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
        if update == 0 || (update + 1).is_multiple_of(updates / 4) {
            pilot.score("validation", update + 1, &data.validation, rule)?;
        }
    }
    pilot.score("test", updates, &data.test, rule)?;
    pilot.score(
        "test-no-write",
        updates,
        &data.test,
        ActivityTrace { scale: 0., ..rule },
    )?;
    let start = Instant::now();
    let [free, paired, ends] = rollout::rollout(&mut pilot.model, rule, &data.test)?;
    pilot.row(
        "rollout",
        updates,
        data.test.len(),
        &format!("NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t{free}\t{paired}\t{ends}\tNA\tNA"),
        start.elapsed().as_secs_f64(),
    )?;
    let start = Instant::now();
    let drive = input_codes::drive(&mut pilot.model)?;
    if arm != "a" && drive != pilot.drive {
        return Err("fixed token inputs drifted during training".into());
    }
    pilot.row(
        "input-drift",
        updates,
        0,
        &format!(
            "NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t{:.9}",
            rms_distance(&drive, &pilot.drive)
        ),
        start.elapsed().as_secs_f64(),
    )?;
    Ok(())
}
