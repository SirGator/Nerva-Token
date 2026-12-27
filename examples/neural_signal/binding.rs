//! Two simultaneous location/animal dependencies followed by free generation.
#[path = "binding/course.rs"]
mod course;
#[path = "binding/data.rs"]
mod data;
use course::Course;
#[path = "binding/schedule.rs"]
mod schedule;
use schedule::Schedule;

use super::{corpus::EOS, generate::generate, trace, words};
use data::{LEN, Split, VERBS};
use nerva::primitives::Weight;
use nerva::training::{PhaseBudgets, PhaseScheduler, TrainingPhase, TransitionConfig};
use nerva_token::{
    ActivityTrace, NeuralBatchConfig, NeuralTokenConfig, NeuralTokenModel, RegionalContacts,
    SplitMix64, TokenResult,
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const BATCH: usize = 4;
const UPDATES: usize = 384;
const EPOCHS: usize = 4;

fn model(width: usize, seed: u64, ticks: u32) -> TokenResult<NeuralTokenModel> {
    let (mut graph, inputs, outputs) = NeuralTokenModel::regional_graph(
        1000,
        width,
        RegionalContacts {
            input_to_core: 5400,
            core_to_output: 5400,
            output_to_core: 2160,
            core_to_core: 3040,
        },
        seed,
    )?;
    for s in graph.synapses_mut() {
        s.set_weight(Weight::new(s.weight().get() * 2.)?)?;
    }
    let mut m = NeuralTokenModel::from_network_with_period(
        graph,
        inputs,
        outputs,
        NeuralTokenConfig {
            seed,
            temperature: 0.08,
            learning_rate: 0.008,
            ..Default::default()
        },
        ticks,
    )?;
    m.enable_trainable_cell_biases()?;
    m.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    Ok(m)
}

fn verb_indices(len: usize) -> [usize; 2] {
    VERBS.map(|at| at - (LEN - len))
}

fn weights(importance: u32, len: usize) -> Vec<Vec<u32>> {
    let mut row = vec![1; len - 1];
    for at in verb_indices(len) {
        row[at - 1] = importance;
    }
    vec![row; BATCH]
}

struct Trial {
    model: NeuralTokenModel,
    vocab: Vec<String>,
    label: String,
    steps: usize,
    targets: usize,
    seconds: f64,
    detail: BufWriter<File>,
}

impl Trial {
    fn score(
        &mut self,
        stage: &str,
        examples: &[Vec<usize>],
        rule: ActivityTrace,
        free: bool,
    ) -> TokenResult<f32> {
        let n = examples.len();
        let sites = verb_indices(examples[0].len());
        let mut teacher = [0; 2];
        let mut verb_loss = 0f64;
        let result = self.model.evaluate_activity_language_observed(
            rule,
            examples,
            |at, target, step| {
                if let Some(i) = sites.iter().position(|&v| v == at) {
                    let (best, &peak) = step
                        .logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    teacher[i] += usize::from(best == target);
                    let mass = step
                        .logits
                        .iter()
                        .map(|&x| (f64::from(x) - f64::from(peak)).exp())
                        .sum::<f64>();
                    verb_loss += mass.ln() + f64::from(peak) - f64::from(step.logits[target]);
                }
            },
        )?;
        let mut cols = "NA\tNA\tNA\tNA\tNA".to_owned();
        if free {
            let mut session = self.model.session(rule)?;
            let mut verbs = [0; 2];
            let mut exact = Vec::with_capacity(n);
            for (i, row) in examples.iter().enumerate() {
                let (prefix, target) = row.split_at(sites[0]);
                let out = generate(&mut session, prefix, target.len(), None, Some(EOS))?;
                for (j, at) in sites.into_iter().enumerate() {
                    verbs[j] += usize::from(out.get(at - sites[0]) == Some(&row[at]));
                }
                exact.push(out == target);
                writeln!(
                    self.detail,
                    "{stage}\t{i}\t{}\t{}\t{}",
                    words::text(&self.vocab, prefix),
                    words::text(&self.vocab, target),
                    words::text(&self.vocab, &out)
                )?;
            }
            let correct = exact.iter().filter(|&&b| b).count();
            let both = (0..n)
                .filter(|&i| i & 4 == 0 && exact[i] && exact[i ^ 4])
                .count();
            let all = (0..n)
                .filter(|&i| i & 12 == 0 && [0, 4, 8, 12].iter().all(|&b| exact[i ^ b]))
                .count();
            cols = format!("{}\t{}\t{correct}\t{both}\t{all}", verbs[0], verbs[1]);
            self.detail.flush()?;
        }
        let phase = self.model.phase_scheduler().unwrap().phase();
        assert!(result.loss.is_finite() && verb_loss.is_finite());
        println!(
            "{}\t{}\t{stage}\t{phase:?}\t{}\t{}\t{n}\t{:.9}\t{:.9}\t{}\t{}\t{cols}\t{:.6}",
            self.label,
            self.vocab.len(),
            self.steps,
            self.targets,
            result.loss,
            verb_loss / (2 * n) as f64,
            teacher[0],
            teacher[1],
            self.seconds
        );
        std::io::stdout().flush()?;
        Ok(result.loss)
    }
}

pub fn run(args: &[String]) -> TokenResult<()> {
    #[cfg(feature = "cuda")]
    let (device, args) = match args {
        [flag, index, tail @ ..] if flag == "--cuda-batch" => (
            Some(nerva::compute::CudaCompute::new(index.parse()?)?),
            tail,
        ),
        _ => (None, args),
    };
    let (ticks, args) = match args {
        [flag, n, tail @ ..] if flag == "--period" => (n.parse::<u32>()?, tail),
        _ => (4, args),
    };
    let [seed, mix, emphasis, split, details, archive] = args else {
        return Err(
            "expected --binding [--cuda-batch N] [--period T] SEED ORDER 1|8 validation|test DETAILS MODEL"
                .into(),
        );
    };
    let seed: u64 = seed.parse()?;
    let importance: u32 = emphasis.parse()?;
    let course = Course::parse(mix);
    if !matches!(importance, 1 | 8)
        || !matches!(split.as_str(), "test" | "validation")
        || details == archive
        || Path::new(archive).try_exists()?
    {
        return Err("invalid emphasis, split or archive target".into());
    }
    let vocab = data::vocabulary();
    let (train, batches) = if let Some(course) = course {
        course.build(&vocab)?
    } else {
        Schedule::parse(mix)?.build(&vocab)
    };
    let valid = data::rows(&vocab, Split::Validation, false);
    let rule = trace()?;

    let mut trial = Trial {
        model: model(vocab.len(), seed, ticks)?,
        vocab,
        detail: BufWriter::new(File::create_new(details)?),
        label: if ticks == 4 {
            format!("{seed}\t{mix}\t{importance}")
        } else {
            format!("{seed}\t{mix}-{ticks}\t{importance}")
        },
        steps: 0,
        targets: 0,
        seconds: 0.,
    };
    writeln!(trial.detail, "stage\trow\tprompt\ttarget\tcontinuation")?;
    println!(
        "seed\torder\temphasis\tvocab\tstage\tphase\tupdates\ttrain_targets\trows\tnll\tverb_nll\tteacher1\tteacher2\tfree1\tfree2\texact\tboth_queries\tall_orders\ttrain_seconds"
    );
    trial.score("validation", &valid, rule, false)?;
    let full = weights(importance, LEN);
    let short = weights(importance, LEN - 6);
    for (i, section) in batches.chunks_exact(batches.len() / EPOCHS).enumerate() {
        let epoch = i + 1;
        for batch in section {
            let seq: Vec<_> = batch.iter().map(|&i| train[i].clone()).collect();
            let weights = if seq[0].len() == LEN { &full } else { &short };
            let before = Instant::now();
            let options = NeuralBatchConfig {
                #[cfg(feature = "cuda")]
                device: device.as_ref(),
                weights: Some(weights),
                ..Default::default()
            };
            let (r, plan) = if course == Some(Course::Contrast) {
                trial.model.train_activity_language_contrast(
                    rule,
                    &seq,
                    options,
                    verb_indices(seq[0].len())[0],
                    8,
                    1.,
                )?
            } else {
                trial
                    .model
                    .train_activity_language_batch(rule, &seq, options)?
            };
            trial.seconds += before.elapsed().as_secs_f64();
            trial.steps += 1;
            trial.targets += r.tokens;
            assert!(
                plan.is_empty() && r.loss.is_finite() && r.tokens == BATCH * (seq[0].len() - 1)
            );
        }
        let loss = trial.score("validation", &valid, rule, epoch == EPOCHS)?;
        if epoch <= 2 {
            assert!(
                trial
                    .model
                    .observe_training_quality(-loss, PhaseBudgets::default())?
                    .is_some()
            );
        }
    }
    assert_eq!(
        trial.model.phase_scheduler().unwrap().phase(),
        TrainingPhase::FineTuning
    );
    words::save(Path::new(archive), &trial.model, &trial.vocab)?;
    let (stage, part, held) = if split == "test" {
        (
            "test",
            Split::Test,
            data::rows(&trial.vocab, Split::Test, false),
        )
    } else {
        ("validation", Split::Validation, valid)
    };
    if part == Split::Test {
        trial.score(stage, &held, rule, true)?;
    }
    trial.score(
        "familiar",
        &data::rows(&trial.vocab, part, true),
        rule,
        true,
    )?;
    trial.score("no-write", &held, ActivityTrace { scale: 0., ..rule }, true)?;
    if mix == "short" || course.is_some() {
        let mut brief = held;
        schedule::shorten(&mut brief);
        trial.score("short", &brief, rule, true)?;
    }
    Ok(())
}

#[test]
fn targets_and_groups_match_the_observation_times() {
    for emphasis in [1, 8] {
        let rows = weights(emphasis, LEN);
        assert!(
            rows.iter()
                .all(|r| r.len() == LEN - 1 && r.iter().sum::<u32>() == 29 + 2 * emphasis)
        );
        assert!(rows.iter().all(|r| r[21] == emphasis && r[27] == emphasis));
    }
    let shorter = weights(8, LEN - 6);
    assert!(
        shorter
            .iter()
            .all(|r| r.len() == 25 && r[15] == 8 && r[21] == 8 && r.iter().sum::<u32>() == 39)
    );
    for grouped in [false, true] {
        let scheme = if grouped {
            Schedule::Quartet
        } else {
            Schedule::Random
        };
        let (_, batches) = scheme.build(&data::vocabulary());
        let mut ids = batches[..UPDATES].as_flattened().to_vec();
        assert_eq!(
            ids.chunks_exact(4)
                .all(|b| b.iter().all(|i| i / 4 == b[0] / 4)),
            grouped
        );
        ids.sort_unstable();
        assert!(ids.into_iter().eq(0..1536));
    }
}
