//! Direct output signal and conditional decisions at constant graph budget.
#[cfg(feature = "checkpoint")]
#[path = "neural_signal/binding.rs"]
mod binding;
#[path = "neural_signal/calibration.rs"]
mod calibration;
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "neural_signal/density.rs"]
mod density;
#[path = "neural_signal/development.rs"]
mod development;
#[path = "neural_signal/duration.rs"]
mod duration;
#[cfg(feature = "checkpoint")]
#[path = "neural_signal/generate.rs"]
mod generate;
#[path = "neural_signal/heldout.rs"]
mod heldout;
#[path = "neural_signal/intervention.rs"]
mod intervention;
#[cfg(feature = "cuda")]
#[path = "neural_signal/launch.rs"]
mod launch;
#[cfg(feature = "checkpoint")]
#[path = "neural_signal/library.rs"]
mod library;
#[cfg(feature = "checkpoint")]
#[path = "neural_signal/local_pairing.rs"]
mod local_pairing;
#[path = "fast_language/pair_order.rs"]
mod pair_order;
#[path = "fast_language/prose.rs"]
mod prose;
#[path = "fast_language/frequencies.rs"]
mod reference;
#[path = "neural_signal/regions.rs"]
mod regions;
#[path = "neural_signal/timescales.rs"]
mod timescales;
#[cfg(feature = "checkpoint")]
#[path = "neural_signal/words.rs"]
mod words;

use corpus::{Corpus, LEN};
use nerva::primitives::Weight;
use nerva::training::{PhaseBudgets, PhaseScheduler, TrainingPhase, TransitionConfig};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, NeuralTokenSize, SplitMix64, SynapticWriteGate, TokenResult,
};
use std::io::Write;
use std::time::Instant;

const VOCAB: usize = 135;
const BATCH: usize = 4;
const VERB: usize = 19;
const ANIMAL: usize = 10;

fn trace() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    })
}

#[cfg(feature = "checkpoint")]
fn damped_trace() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        scale: 0.13,
        gate: SynapticWriteGate::new([-0.5, 12., -12., -8.])?,
        ..trace()?
    })
}

/// At equal bounded evidence a real-valued write cannot increase the
/// distance between two traces (Token/Memory/WriteStability.lean).
#[cfg(feature = "checkpoint")]
fn signed_trace() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        scale: 0.002,
        gate: SynapticWriteGate::new([-0.5, 12., 0., -16.])?,
        ..trace()?
    })
}

fn top(logits: &[f32]) -> usize {
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|x| x.is_finite()));
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[derive(Default)]
struct Verbs {
    hits: usize,
    pairs: usize,
    positive: usize,
    margin: f64,
    rms: f64,
}

impl Verbs {
    fn pair(&mut self, a: usize, b: usize, left: &[f32], right: &[f32]) {
        assert_ne!(a, b);
        let x = top(left) == a;
        let y = top(right) == b;
        self.hits += usize::from(x) + usize::from(y);
        self.pairs += usize::from(x && y);
        let d = |id: usize| f64::from(left[id]) - f64::from(right[id]);
        let margin = d(a) - d(b);
        self.margin += margin;
        self.positive += usize::from(margin > 0.);
        self.rms += ((0..VOCAB).map(|i| d(i).powi(2)).sum::<f64>() / VOCAB as f64).sqrt();
    }

    fn columns(&self, n: usize) -> String {
        if n == 0 {
            return "NA\tNA\tNA\tNA\tNA".into();
        }
        let margin = self.margin / n as f64;
        let rms = self.rms / n as f64;
        format!(
            "{}\t{}\t{}\t{margin:.9e}\t{rms:.9e}",
            self.hits, self.pairs, self.positive
        )
    }
}

struct Trial {
    model: NeuralTokenModel,
    #[cfg(feature = "cuda")]
    device: Option<nerva::compute::CudaCompute>,
    trace: ActivityTrace,
    stories: bool,
    label: String,
    profile: Option<String>,
    response: bool,
    structural: Option<development::Development>,
    updates: usize,
    targets: usize,
    seconds: f64,
}

impl Trial {
    fn score(&mut self, stage: &str, rows: &[Vec<usize>]) -> TokenResult<f32> {
        let rule = if stage == "no-write" {
            ActivityTrace {
                scale: 0.,
                ..self.trace
            }
        } else {
            self.trace
        };
        let mut hist = [0; VOCAB];
        let mut hits = 0usize;
        let mut verbs = Verbs::default();
        let mut first: Option<(usize, Vec<f32>)> = None;
        let mut pairs = 0;
        let report =
            self.model
                .evaluate_activity_language_observed(rule, rows, |at, target, step| {
                    let prediction = top(&step.logits);
                    hits += usize::from(prediction == target);
                    hist[prediction] += 1;
                    if self.stories && at == VERB {
                        if let Some((a, ref left)) = first.take() {
                            verbs.pair(a, target, left, &step.logits);
                            pairs += 1;
                        } else {
                            first = Some((target, step.logits.clone()));
                        }
                    }
                })?;
        assert!(first.is_none() && report.loss.is_finite());
        assert_eq!(report.tokens, rows.len() * (LEN - 1));
        assert_eq!(2 * pairs, if self.stories { rows.len() } else { 0 });
        let types = hist.iter().filter(|&&c| c != 0).count();
        let mode_count = hist.iter().max().unwrap();
        let phase = self.model.phase_scheduler().unwrap().phase();
        let params = self.model.execution().continuous_params().unwrap();
        let test = if stage == "test" && self.stories {
            self.generate(rows)?
        } else {
            "NA\tNA\tNA".into()
        };
        let probe = if self.response {
            if stage == "validation" && matches!(self.updates, 0 | 1024 | 4096) {
                intervention::response(&mut self.model, rows)?
            } else {
                "\tNA\tNA\tNA\tNA\tNA".to_owned()
            }
        } else {
            String::new()
        };
        println!(
            "{}\t{stage}\t{phase:?}\t{}\t{}\t{}\t{:.9}\t{hits}\t{types}\t{mode_count}\t{}\t{test}\t{:.9}\t{:.9}\t{:.6}{}{}{probe}",
            self.label,
            self.updates,
            self.targets,
            report.tokens,
            report.loss,
            verbs.columns(pairs),
            params.memory,
            params.bias,
            self.seconds,
            timescales::summary(&self.model, self.profile.as_deref()),
            self.structural
                .as_ref()
                .map(|d| d.summary(&self.model))
                .unwrap_or_default()
        );
        std::io::stdout().flush()?;
        Ok(report.loss)
    }

    fn generate(&mut self, rows: &[Vec<usize>]) -> TokenResult<String> {
        let (mut hits, mut exact, mut verbs) = (0, 0, Vec::new());
        for tokens in rows {
            self.model.reset_state()?;
            self.model.clear_synaptic_trace();
            let mut session = self.model.session(self.trace)?;
            for &id in &tokens[..=ANIMAL] {
                session.push_token(id)?;
            }
            let mut matched = 0;
            let mut correct_verb = false;
            for (at, &id) in tokens.iter().enumerate().skip(ANIMAL + 1) {
                let predicted = session.greedy_next()?;
                matched += usize::from(predicted == id);
                if at == VERB {
                    correct_verb = predicted == id;
                }
                if predicted == corpus::EOS {
                    break;
                }
            }
            hits += matched;
            exact += usize::from(matched == LEN - ANIMAL - 1);
            verbs.push(correct_verb);
        }
        let pairs = verbs.chunks_exact(2).filter(|p| p[0] && p[1]).count();
        Ok(format!("{hits}\t{exact}\t{pairs}"))
    }

    fn train_batch(&mut self, rows: &[Vec<usize>]) -> TokenResult<nerva_token::SequenceReport> {
        if let Some(arm) = &mut self.structural {
            return arm.train(
                &mut self.model,
                self.trace,
                rows,
                self.updates + 1,
                #[cfg(feature = "cuda")]
                self.device.as_ref(),
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return self
                .model
                .train_activity_language_cuda_batch(device, self.trace, rows);
        }
        self.model.train_activity_language(self.trace, rows)
    }

    fn run(&mut self, data: &Corpus, test: bool, schedule: duration::Schedule) -> TokenResult<()> {
        self.score("validation", &data.validation)?;
        let mut rng = SplitMix64::new(94100);
        let mut indices: Vec<_> = (0..data.train.len()).collect();
        let samples = BATCH * schedule.total;
        assert!(samples.is_multiple_of(indices.len()) && indices.len().is_multiple_of(BATCH));
        for _ in 0..samples / indices.len() {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
            let order = if self.stories {
                pair_order::paired(&indices)
            } else {
                indices.clone()
            };
            for batch in order.chunks_exact(BATCH) {
                let rows: Vec<_> = batch.iter().map(|&i| data.train[i].clone()).collect();
                let before = Instant::now();
                let report = self.train_batch(&rows)?;
                self.seconds += before.elapsed().as_secs_f64();
                assert!(report.loss.is_finite());
                self.updates += 1;
                self.targets += report.tokens;
                if duration::MEASUREMENTS.contains(&self.updates) {
                    let loss = self.score("validation", &data.validation)?;
                    if schedule.transition(self.updates) {
                        let event = self
                            .model
                            .observe_training_quality(-loss, PhaseBudgets::default())?;
                        assert!(event.is_some());
                    }
                }
            }
        }
        assert_eq!(
            (self.updates, self.targets),
            (schedule.total, schedule.total * (LEN - 1) * BATCH)
        );
        assert_eq!(
            self.model.phase_scheduler().unwrap().phase(),
            TrainingPhase::FineTuning
        );
        if test {
            self.score("test", &data.test)?;
            self.score("no-write", &data.test)?;
        }
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    #[cfg(feature = "cuda")]
    if let [cmd, rest @ ..] = args.as_slice()
        && cmd == "--activity-launch"
    {
        return launch::run(rest);
    }
    #[cfg(feature = "checkpoint")]
    let (backend, cli) = generate::Backend::from_args(&args)?;
    #[cfg(feature = "checkpoint")]
    let args = match cli {
        [cmd, rest @ ..] if cmd == "--local-pairing" => return local_pairing::run(rest),
        [cmd, rest @ ..] if cmd == "--library" => return library::run(rest),
        [cmd, file] if cmd == "--binding-square" => return binding::square::run(file.as_ref()),
        [cmd, rest @ ..] if cmd == "--binding-load" => return binding::load::run(rest),
        [cmd, rest @ ..] if cmd == "--binding-micro" => return binding::micro::run(rest),
        [cmd, rest @ ..] if cmd == "--binding" => return binding::run(rest),
        [cmd, rest @ ..] if cmd == "--stream-words" => return words::stream(&backend, rest),
        [cmd, file, prompt, rest @ ..] if cmd == "--complete" => {
            return words::complete(&backend, file.as_ref(), prompt, rest);
        }
        [cmd, file] if cmd == "--vocabulary" => return words::vocabulary(file.as_ref()),
        [cmd, file] if cmd == "--score-stories" => {
            return words::score(&backend, file.as_ref(), None);
        }
        [cmd, file, split, p, seed] if cmd == "--draw-stories" => {
            return words::score(
                &backend,
                file.as_ref(),
                Some((split, p.parse()?, seed.parse()?)),
            );
        }
        [cmd, file, seed @ ..] if cmd == "--train-stories" && seed.len() < 2 => {
            let init = seed.first().map_or("13601", String::as_str);
            [
                "stories",
                init,
                "2",
                "0.08",
                "0.008",
                "cell",
                "validation",
                "--layout",
                "broad",
                "--rows",
                "1024",
                "--word-archive",
                file,
            ]
            .map(str::to_owned)
            .to_vec()
        }
        _ => args,
    };
    if let [mode, seed, cells, scale, arm, dir] = args.as_slice()
        && mode == "--response"
    {
        return intervention::probe(
            seed.parse()?,
            cells.parse()?,
            scale.parse()?,
            arm,
            dir.as_ref(),
        );
    }
    if let [mode, dir] = args.as_slice()
        && matches!(
            mode.as_str(),
            "--duration-frequencies" | "--density-frequencies" | "--balance-frequencies"
        )
    {
        println!("{}", reference::HEADER);
        let data = if mode == "--balance-frequencies" {
            density::balance_books(dir.as_ref())?
        } else if mode == "--density-frequencies" {
            density::books(dir.as_ref())?
        } else {
            duration::books(dir.as_ref(), true)?
        };
        reference::frequencies(&data, "books");
        return Ok(());
    }
    if let [mode, dir] = args.as_slice()
        && mode == "--fresh-frequencies"
    {
        println!("train_rows\t{}", reference::HEADER);
        for volume in [256, 1024, 2048] {
            reference::frequencies(&heldout::stories(volume), &format!("{volume}\tstories"));
            reference::frequencies(
                &heldout::books(dir.as_ref(), volume)?,
                &format!("{volume}\tbooks"),
            );
        }
        return Ok(());
    }
    if let [mode, dir] = args.as_slice()
        && matches!(
            mode.as_str(),
            "--calibration-frequencies" | "--book-frequencies"
        )
    {
        let start = if mode == "--book-frequencies" {
            832
        } else {
            320
        };
        println!("train_rows\t{}", reference::HEADER);
        for volume in [256, 1024, 2048] {
            let mut data = prose::with_counts(dir.as_ref(), volume, 64, start + 512)?;
            data.test.drain(..start);
            reference::frequencies(&data, &format!("{volume}\tbooks"));
        }
        return Ok(());
    }
    let [corpus, seed, gain, temp, lr, bias, split, rest @ ..] = args.as_slice() else {
        return Err(
            "expected stories|books SEED GAIN TEMP LR shared|cell validation|test|fresh [--seed-budget N DEGREE PARAMETERS VISITS] [--regions LAYOUT AUDIT] [--rows N] [--memory PROFILE] [BOOK_DIR]"
                .into(),
        );
    };
    #[cfg(feature = "cuda")]
    let (device, rest) = match rest {
        [flag, ordinal, tail @ ..] if flag == "--cuda-batch" => (
            Some(nerva::compute::CudaCompute::new(ordinal.parse()?)?),
            tail,
        ),
        _ => (None, rest),
    };
    let (seed_size, rest) = match rest {
        [flag, n, degree, parameters, visits, tail @ ..] if flag == "--seed-budget" => {
            if !matches!(split.as_str(), "validation" | "test" | "fresh")
                || !matches!((corpus.as_str(), tail), ("stories", []) | ("books", [_]))
            {
                return Err("seed budgets require fixed training with only an optional book directory".into());
            }
            let ceiling = NeuralTokenSize {
                neurons: n.parse()?,
                vocabulary_size: VOCAB,
                degree: degree.parse()?,
                cell_biases: bias == "cell",
            };
            let size = ceiling
                .fit_neuron_budget(parameters.parse()?, visits.parse()?)
                .ok_or("no direct seed fits the requested budgets")?;
            (Some(size), tail)
        }
        _ => (None, rest),
    };
    let (density, rest) = match rest {
        [flag, n, k, tail @ ..] if flag == "--density" && corpus == "books" => {
            (Some(density::Density::new(n.parse()?, k.parse()?)?), tail)
        }
        _ => (None, rest),
    };
    let (scale, rest) = match rest {
        [flag, mode, tail @ ..] if flag == "--scale" => (
            Some(density.ok_or("scale needs density")?.factors(mode)?),
            tail,
        ),
        _ => (None, rest),
    };
    let (layout, audit, rest) = match rest {
        [flag, layout, path, tail @ ..] if flag == "--regions" => {
            (layout.as_str(), Some(path), tail)
        }
        [flag, layout, tail @ ..] if flag == "--layout" => (layout.as_str(), None, tail),
        _ => ("seed", None, rest),
    };
    let (volume, rest) = match rest {
        [flag, n, tail @ ..] if flag == "--rows" => (n.parse::<usize>()?, tail),
        _ => (256, rest),
    };
    let (profile, rest) = match rest {
        [flag, profile, tail @ ..] if flag == "--memory" => (Some(profile.clone()), tail),
        _ => (None, rest),
    };
    let (mut structural, rest) = match rest {
        [flag, mode, tail @ ..] if flag == "--development" || flag == "--endpoint-control" => (
            Some(development::Development::new(
                mode,
                seed.parse()?,
                flag == "--endpoint-control",
            )?),
            tail,
        ),
        _ => (None, rest),
    };
    let rest = match rest {
        [flag, path, tail @ ..] if flag == "--edits" => {
            structural
                .as_mut()
                .ok_or("--edits needs structural training")?
                .record_edits(path)?;
            tail
        }
        _ => rest,
    };
    let (schedule, rest) = match rest {
        [flag, phase, total, tail @ ..]
            if flag == "--duration"
                && volume == 2048
                && corpus == "books"
                && matches!(
                    split.as_str(),
                    "validation" | "duration-test" | "density-test" | "balance-test"
                )
                && structural.is_none()
                && audit.is_none() =>
        {
            (
                Some(duration::Schedule::new(phase.parse()?, total.parse()?)?),
                tail,
            )
        }
        _ => (None, rest),
    };
    let (calibrate, rest) = match rest {
        [flag, path, tail @ ..]
            if flag == "--calibrate"
                && split == "validation"
                && corpus == "books"
                && schedule.is_none() =>
        {
            (Some(path), tail)
        }
        _ => (None, rest),
    };
    #[cfg(feature = "checkpoint")]
    let (export, rest) = match rest {
        [flag, path, tail @ ..]
            if (flag == "--word-archive" && corpus == "stories")
                || (flag == "--book-archive" && corpus == "books") =>
        {
            let path = std::path::Path::new(path);
            if path.try_exists()? {
                return Err("inference archive already exists".into());
            }
            (Some(path), tail)
        }
        _ => (None, rest),
    };
    if !matches!(volume, 256 | 1024 | 2048) {
        return Err("unsupported training volume".into());
    }
    let data = match (corpus.as_str(), rest) {
        ("books", [dir]) if split == "balance-test" => density::balance_books(dir.as_ref())?,
        ("books", [dir]) if split == "density-test" => density::books(dir.as_ref())?,
        ("books", [dir]) if schedule.is_some() => {
            duration::books(dir.as_ref(), split == "duration-test")?
        }
        ("books", [dir]) if split == "book-test" => {
            let mut data = prose::with_counts(dir.as_ref(), volume, 64, 1344)?;
            data.test.drain(..832);
            data
        }
        ("stories", []) if split == "fresh" => heldout::stories(volume),
        ("books", [dir]) if split == "fresh" => heldout::books(dir.as_ref(), volume)?,
        ("stories", []) => corpus::build(volume, 64, 64),
        ("books", [dir]) if calibrate.is_some() => {
            prose::with_counts(dir.as_ref(), volume, 64, 832)?
        }
        ("books", [dir]) if volume == 256 => prose::books(dir.as_ref())?,
        ("books", [dir]) => prose::with_counts(dir.as_ref(), volume, 64, 64)?,
        _ => return Err("invalid corpus or directory".into()),
    };
    assert_eq!(data.vocab.len(), VOCAB);
    #[cfg(feature = "checkpoint")]
    let tokenizer = if corpus == "books" && export.is_some() {
        let (_, tokenizer) = prose::training_source(rest[0].as_ref())?;
        for (port, name) in data.vocab.iter().enumerate() {
            if tokenizer.decode(&[port])? != *name {
                return Err("training and export tokenizers differ".into());
            }
        }
        Some(tokenizer)
    } else {
        None
    };
    let options = NeuralTokenConfig {
        temperature: temp.parse()?,
        learning_rate: lr.parse()?,
        seed: seed.parse()?,
        ..Default::default()
    };
    let gain: f32 = gain.parse()?;
    if !matches!(
        split.as_str(),
        "test"
            | "validation"
            | "fresh"
            | "book-test"
            | "duration-test"
            | "density-test"
            | "balance-test"
    ) || (split == "duration-test" && schedule.is_none())
        || (split == "book-test" && corpus != "books")
        || (split == "balance-test" && scale.is_none())
        || !matches!(bias.as_str(), "shared" | "cell")
        || !gain.is_finite()
        || gain <= 0.
    {
        return Err("invalid split, bias or gain".into());
    }
    let (mut graph, inputs, outputs) = if let Some(size) = seed_size {
        NeuralTokenModel::seed_graph(size.neurons, size.vocabulary_size, size.degree, options.seed)?
    } else if let Some(spec) = density {
        if schedule.is_none()
            || layout != "seed"
            || !matches!(
                split.as_str(),
                "validation" | "density-test" | "balance-test"
            )
            || gain != spec.gain()
        {
            return Err("expected normalized gain and the density training schedule".into());
        }
        spec.build(options.seed)?
    } else {
        if matches!(split.as_str(), "density-test" | "balance-test") {
            return Err("new test passages require --density".into());
        }
        regions::build(layout, options.seed)?
    };
    for syn in graph.synapses_mut() {
        let factor = scale.map_or(1., |p| p.multiplier(syn.pre(), syn.post()));
        syn.set_weight(Weight::new(syn.weight().get() * gain * factor)?)?;
    }
    let mut model = NeuralTokenModel::from_network(graph, inputs, outputs, options)?;
    if bias == "cell" {
        model.enable_trainable_cell_biases()?;
    }
    if let Some(name) = &profile {
        timescales::prepare(&mut model, name, options.seed)?;
    }
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    let (detail_header, details) = if let Some(size) = seed_size {
        let cost = model.backbone_cost().ok_or("invalid live graph cost")?;
        let parameters = cost.synapse_weights + 1 + model.trainable_cell_biases().max(1) as u128;
        if Some(cost) != size.backbone_cost() || Some(parameters) != size.parameter_count() {
            return Err("the seed differs from the planned budget".into());
        }
        (
            "\tneurons\tdegree\tparameters\tsynapses\tvisits",
            format!("\t{}\t{}\t{parameters}\t{}\t{}", size.neurons, size.degree,
                cost.synapse_weights, cost.edge_visits_per_token),
        )
    } else if density.is_some() {
        (density::HEADER, density::columns(&model))
    } else {
        ("", String::new())
    };
    let mut trial = Trial {
        model,
        #[cfg(feature = "cuda")]
        device,
        trace: trace()?,
        stories: corpus == "stories",
        label: format!("{corpus}\t{seed}\t{gain}\t{temp}\t{lr}\t{bias}{details}"),
        profile,
        response: scale.is_some(),
        structural,
        updates: 0,
        targets: 0,
        seconds: 0.,
    };
    println!(
        "data\tseed\tgain\ttemperature\tlr\tbias{}\tstage\tphase\tupdates\ttrain_targets\tscored\tnll\thits\ttypes\tmode_count\tverbs\tpairs\tpositive\tmargin\trms\tfree_hits\tfree_exact\tfree_pairs\tmemory\tshared_bias\ttrain_seconds{}{}{}",
        detail_header,
        if trial.profile.is_some() {
            timescales::HEADER
        } else {
            ""
        },
        trial
            .structural
            .as_ref()
            .map(|d| d.header())
            .unwrap_or_default(),
        if trial.response {
            intervention::CHANGE_HEADER
        } else {
            ""
        }
    );
    trial.run(
        &data,
        split != "validation",
        schedule.unwrap_or(duration::Schedule::ORIGINAL),
    )?;
    #[cfg(feature = "checkpoint")]
    if let Some(path) = export {
        if let Some(tokenizer) = tokenizer {
            trial.model.inference_checkpoint()?.write_with_tokenizer(
                &tokenizer,
                std::io::BufWriter::new(std::fs::File::create_new(path)?),
            )?;
        } else {
            words::save(path, &trial.model, &data.vocab)?;
        }
    }
    if let Some(path) = calibrate {
        calibration::evaluate(
            path.as_ref(),
            &mut trial.model,
            trial.trace,
            &data.validation,
            &data.test,
        )?;
    }
    if let Some(path) = audit
        && trial.stories
    {
        regions::audit(
            &mut trial,
            &data,
            layout,
            options.seed,
            path.as_ref(),
            split,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correct_swap_can_coexist_with_wrong_top_token() {
        let mut a = [0.; VOCAB];
        let mut b = [0.; VOCAB];
        a[1] = 0.5;
        b[2] = 0.5;
        a[3] = 3.;
        b[3] = 3.;
        let mut score = Verbs::default();
        score.pair(1, 2, &a, &b);
        assert_eq!(
            (score.hits, score.pairs, score.positive, score.margin),
            (0, 0, 1, 1.)
        );
        score.pair(1, 2, &b, &a);
        assert_eq!((score.positive, score.margin), (1, 0.));
        score.pair(1, 2, &a, &a);
        assert_eq!((score.positive, score.margin), (1, 0.));
    }
}
