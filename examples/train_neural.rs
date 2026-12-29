//! Train and generate with direct graph ports on local text.
#[path = "train_neural/budget.rs"]
mod budget;
use budget::{Budget, Cost};
#[path = "neural_signal/generate.rs"]
mod direct;
use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, NeuralBatchConfig, NeuralTokenCheckpoint, NeuralTokenConfig,
    NeuralTokenInference, NeuralTokenModel, NeuralTokenSize, SplitMix64, SynapticWriteGate,
    TokenResult, Tokenizer,
};
use std::fs::{File, OpenOptions, read_to_string};
use std::io::{BufReader, BufWriter};
use std::path::Path;

const WINDOW: usize = 23;
const BATCH: usize = 4;

fn rule() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    })
}

fn sequences(tokenizer: &Tokenizer, text: &str) -> TokenResult<Vec<Vec<usize>>> {
    let tokens = tokenizer.encode(text)?;
    if tokens.len() < 2 {
        return Err("each split needs at least two tokens".into());
    }
    Ok(tokens
        .chunks(WINDOW)
        .filter(|tokens| tokens.len() >= 2)
        .map(<[_]>::to_vec)
        .collect())
}

struct Job<'a> {
    train: &'a str,
    validation: &'a str,
    checkpoint: &'a Path,
    neurons: usize,
    degree: usize,
    updates: usize,
    merges: usize,
    options: TrainingOptions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrainingOptions {
    cell_bias: bool,
    fit_merges: bool,
    batch: usize,
    budget: Option<Budget>,
}

impl TrainingOptions {
    fn parse(mut args: &[String]) -> TokenResult<Self> {
        let mut cell_bias = false;
        let mut fit_merges = false;
        let mut batch = None;
        let mut budget = None;
        while !args.is_empty() {
            match args {
                [flag, rest @ ..] if flag == "--cell-bias" && !cell_bias => {
                    cell_bias = true;
                    args = rest;
                }
                [flag, rest @ ..] if flag == "--fit-merges" && !fit_merges => {
                    fit_merges = true;
                    args = rest;
                }
                [flag, size, rest @ ..] if flag == "--batch" && batch.is_none() => {
                    let count = size.parse::<usize>()?;
                    if count == 0 || count > u32::MAX as usize / WINDOW {
                        return Err("invalid batch size".into());
                    }
                    batch = Some(count);
                    args = rest;
                }
                [flag, parameters, visits, rest @ ..] if flag == "--budget" && budget.is_none() => {
                    budget = Some(Budget {
                        parameters: parameters.parse()?,
                        visits: visits.parse()?,
                    });
                    args = rest;
                }
                _ => return Err(
                    "expected optional --cell-bias, --fit-merges, --batch COUNT and --budget PARAMETERS VISITS"
                        .into(),
                ),
            }
        }
        Ok(Self {
            cell_bias,
            fit_merges,
            batch: batch.unwrap_or(BATCH),
            budget,
        })
    }
}

struct TrainingData {
    tokenizer: Tokenizer,
    rows: Vec<Vec<usize>>,
    size: NeuralTokenSize,
}

impl TrainingData {
    fn prepare(
        path: &str,
        neurons: usize,
        degree: usize,
        merges: usize,
        options: TrainingOptions,
    ) -> TokenResult<Self> {
        let text = read_to_string(path)?;
        let choose_size = |vocabulary_size| -> TokenResult<NeuralTokenSize> {
            let size = NeuralTokenSize {
                neurons,
                vocabulary_size,
                degree,
                cell_biases: options.cell_bias,
            };
            match options.budget {
                Some(budget) => budget.fit(size),
                None => {
                    size.validate()?;
                    Ok(size)
                }
            }
        };
        // At fixed degree, bias policy and neuron count the number of ports
        // changes neither cost. Reserve every character before learning pairs.
        let limit = if options.fit_merges {
            let alphabet = Tokenizer::from_text(&text).vocab_size();
            let seed = choose_size(alphabet)?;
            let capacity = NeuralTokenSize::maximum_vocabulary(seed.neurons, degree)
                .ok_or("no direct vocabulary fits the graph")?;
            merges.min(capacity - alphabet)
        } else {
            merges
        };
        let tokenizer = Tokenizer::train_bpe(&text, &[&text], limit)?;
        let size = choose_size(tokenizer.vocab_size())?;
        Ok(Self {
            rows: sequences(&tokenizer, &text)?,
            tokenizer,
            size,
        })
    }

    fn report(&self, batch: usize) -> TokenResult<()> {
        let cost = self.size.backbone_cost().ok_or("invalid seed cost")?;
        let parameters = self.size.parameter_count().ok_or("invalid seed size")?;
        let targets: usize = self.rows.iter().map(|row| row.len() - 1).sum();
        let capacity = NeuralTokenSize::maximum_vocabulary(self.size.neurons, self.size.degree)
            .ok_or("no direct vocabulary fits the graph")?;
        println!(
            "vocabulary={} maximum_vocabulary={capacity} merges={} windows={} targets={} batch={batch}",
            self.size.vocabulary_size,
            self.tokenizer.merge_count(),
            self.rows.len(),
            targets
        );
        println!(
            "neurons={} degree={} cell_biases={} parameters={parameters} edges={} edge_visits_per_token={}",
            self.size.neurons,
            self.size.degree,
            self.size.cell_biases,
            cost.synapse_weights,
            cost.edge_visits_per_token
        );
        Ok(())
    }
}

fn evaluate(
    model: &mut NeuralTokenModel,
    trace: ActivityTrace,
    rows: &[Vec<usize>],
    backend: &direct::Backend,
    batch: usize,
) -> TokenResult<nerva_token::SequenceReport> {
    match backend {
        direct::Backend::Cpu => {
            let _ = batch;
            model.evaluate_activity_language(trace, rows)
        }
        #[cfg(feature = "cuda")]
        direct::Backend::Cuda(gpu) => {
            model.evaluate_activity_language_cuda_observed(gpu, trace, rows, batch, |_, _, _| {})
        }
    }
}

impl Job<'_> {
    fn run(self, backend: &direct::Backend) -> TokenResult<()> {
        if self.checkpoint.try_exists()? {
            return Err("the checkpoint path already exists".into());
        }
        if self.updates < 4 || !self.updates.is_multiple_of(4) {
            return Err("use a positive multiple of four updates for the three phases".into());
        }
        let data = TrainingData::prepare(
            self.train,
            self.neurons,
            self.degree,
            self.merges,
            self.options,
        )?;
        let validation = sequences(&data.tokenizer, &read_to_string(self.validation)?)?;
        if self.options.budget.is_some() || self.options.fit_merges {
            data.report(self.options.batch)?;
        }
        let TrainingData {
            tokenizer,
            rows: train,
            size,
        } = data;
        let mut model = size.build(NeuralTokenConfig::default())?;
        if let Some(budget) = self.options.budget {
            budget.check(&model)?;
        }
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            max_development_evaluations: 1,
            max_consolidation_evaluations: 1,
            ..TransitionConfig::default()
        })?);
        let growth = GradientGrowth {
            minimum_descent: 0.,
            max_neurons: size
                .neurons
                .checked_add(64)
                .ok_or("neuron growth budget overflows")?,
            initial_weight: Weight::new(0.02)?,
        };
        let local = LocalOja {
            learning_rate: 0.0005,
        };
        let trace = rule()?;
        let mut indices: Vec<_> = (0..train.len()).collect();
        let mut cursor = indices.len();
        let mut rng = SplitMix64::new(94100);
        let mut targets = 0;
        let batch = self.options.batch;
        let device_name = match backend {
            direct::Backend::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            direct::Backend::Cuda(_) => "cuda",
        };
        let initial = evaluate(&mut model, trace, &validation, backend, batch)?;
        println!(
            "update=0 validation_nll={:.6} vocabulary={} backend={device_name} batch={batch}",
            initial.loss,
            tokenizer.vocab_size()
        );
        for update in 1..=self.updates {
            let mut rows = Vec::with_capacity(batch);
            for _ in 0..batch {
                if cursor == indices.len() {
                    for i in (1..indices.len()).rev() {
                        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                        indices.swap(i, j);
                    }
                    cursor = 0;
                }
                rows.push(train[indices[cursor]].clone());
                cursor += 1;
            }
            let phase = model.phase_scheduler().unwrap().phase();
            let development = phase == TrainingPhase::Development;
            let pruning = GradientPruning {
                max_weight: Weight::new(if development { 0.01 } else { 0.07 })?,
                max_importance: if development { 1e-5 } else { 1e-4 },
                max_removals: if development { 1 } else { 4 },
            };
            let allowed_growth = match self.options.budget {
                Some(budget) if !budget.permits_relay(&model)? => None,
                _ => Some(growth),
            };
            let (report, _) = model.train_activity_language_batch(
                trace,
                &rows,
                NeuralBatchConfig {
                    #[cfg(feature = "cuda")]
                    device: match backend {
                        direct::Backend::Cpu => None,
                        direct::Backend::Cuda(gpu) => Some(gpu),
                    },
                    growth: allowed_growth,
                    pruning: Some(pruning),
                    local: Some(local),
                    ..Default::default()
                },
            )?;
            if let Some(budget) = self.options.budget {
                budget.check(&model)?;
            }
            targets += report.tokens;
            if [self.updates / 4, self.updates / 2, self.updates].contains(&update) {
                let score = evaluate(&mut model, trace, &validation, backend, batch)?;
                println!(
                    "update={update} phase={phase:?} targets={targets} validation_nll={:.6} neurons={} edges={}",
                    score.loss,
                    model.execution().edges().rows(),
                    model.execution().edges().len()
                );
                if self.options.budget.is_some() {
                    let cost = Cost::current(&model)?;
                    println!(
                        "update={update} parameters={} edge_visits_per_token={}",
                        cost.parameters, cost.visits
                    );
                }
                model.observe_training_quality(-score.loss, PhaseBudgets::default())?;
            }
        }
        let out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.checkpoint)?;
        model
            .training_checkpoint()?
            .write_with_tokenizer(&tokenizer, BufWriter::new(out))?;
        Ok(())
    }
}

fn generate(
    backend: &direct::Backend,
    path: &str,
    prompt: &str,
    count: usize,
    draw: Option<direct::Draw>,
) -> TokenResult<()> {
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(File::open(path)?))?;
    let prefix = tokenizer.encode(prompt)?;
    if prefix.is_empty() {
        return Err("a nonempty prompt is required".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut stream = backend.session(&mut model, rule()?)?;
    let continuation = direct::generate(&mut stream, &prefix, count, draw, None)?;
    println!("{}", tokenizer.decode(&continuation)?);
    Ok(())
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (backend, args) = direct::Backend::from_args(&args)?;
    match args {
        [command, train, neurons, degree, merges, rest @ ..] if command == "plan" => {
            let options = TrainingOptions::parse(rest)?;
            TrainingData::prepare(train, neurons.parse()?, degree.parse()?, merges.parse()?, options)?
                .report(options.batch)
        }
        [command, train, validation, checkpoint, neurons, degree, updates, merges, rest @ ..]
            if command == "train" =>
        {
            Job {
                train, validation, checkpoint: Path::new(checkpoint),
                neurons: neurons.parse()?, degree: degree.parse()?, updates: updates.parse()?,
                merges: merges.parse()?, options: TrainingOptions::parse(rest)?,
            }.run(&backend)
        }
        [command, checkpoint, prompt, count, rest @ ..] if command == "generate" =>
            generate(&backend, checkpoint, prompt, count.parse()?, direct::sampling(rest)?),
        _ => Err("expected plan TRAIN NEURONS DEGREE BPE_MERGES [OPTIONS], [--device ORDINAL] train TRAIN VALID CHECKPOINT NEURONS DEGREE UPDATES BPE_MERGES [OPTIONS], or [--device ORDINAL] generate CHECKPOINT PROMPT COUNT [TEMPERATURE TOP_P SEED]. OPTIONS are --cell-bias, --fit-merges, --batch COUNT and --budget PARAMETERS VISITS".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_hold_for_the_actual_bpe_seed_growth_and_restored_graph() -> TokenResult<()> {
        check_budgeted_training(&direct::Backend::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn cuda_preserves_budgeted_relay_limits_through_restore() -> TokenResult<()> {
        let (device, _) =
            direct::Backend::from_args(&["--device".into(), "0".into(), "train".into()])?;
        assert!(matches!(device, direct::Backend::Cuda(_)));
        check_budgeted_training(&device)
    }

    fn check_budgeted_training(backend: &direct::Backend) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-trainer-budget-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let train = dir.join("train");
        let valid = dir.join("valid");
        std::fs::write(
            &train,
            "ein hund ruht. ein kater sitzt. ein hund bellt. ein kater miaut.",
        )?;
        std::fs::write(&valid, "ein kater ruht. ein hund sitzt.")?;
        let train = train.to_str().unwrap();
        let validation = valid.to_str().unwrap();
        let options = |parameters, visits| TrainingOptions {
            cell_bias: true,
            fit_merges: false,
            batch: 3,
            budget: Some(Budget { parameters, visits }),
        };
        let run = |checkpoint: &Path, options| {
            Job {
                train,
                validation,
                checkpoint,
                neurons: 100,
                degree: 8,
                updates: 12,
                merges: 3,
                options,
            }
            .run(backend)
        };

        // A 50-cell graph has room for 21 tokens: 17 characters and four pairs.
        let capped = options(451, 1600);
        let automatic = TrainingOptions {
            fit_merges: true,
            ..capped
        };
        assert!(TrainingData::prepare(train, 100, 8, 100, capped).is_err());
        let fitted = TrainingData::prepare(train, 100, 8, usize::MAX, automatic)?;
        let explicit = TrainingData::prepare(train, 100, 8, 4, capped)?;
        assert_eq!(fitted.size, explicit.size);
        assert_eq!(fitted.size.neurons, 50);
        assert_eq!(fitted.tokenizer, explicit.tokenizer);
        assert_eq!(fitted.tokenizer.merge_count(), 4);
        assert_eq!(fitted.rows, explicit.rows);
        assert_eq!(
            TrainingData::prepare(train, 100, 8, 1, automatic)?
                .tokenizer
                .merge_count(),
            1
        );
        assert!(TrainingData::prepare(train, 41, 8, 100, automatic).is_err());

        let invalid = dir.join("invalid");
        let error = run(&invalid, options(432, 1536)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("48 neurons, 433 parameters and 1536 edge visits")
        );
        assert!(!invalid.exists());

        // The fitted seed has 80 cells and 640 edges. A birth needs two
        // new weights, one bias and eight more edge visits per token.
        for (parameters, visits, cells) in [(723, 2568, 80), (724, 2567, 80), (724, 2568, 81)] {
            let options = options(parameters, visits);
            let plan = TrainingData::prepare(train, 100, 8, 3, options)?;
            assert_eq!(plan.size.neurons, 80);
            assert_eq!(plan.size.vocabulary_size, 20);
            let path = dir.join(format!("model-{parameters}-{visits}"));
            run(&path, options)?;
            let bytes = std::fs::read(&path)?;
            let (snapshot, tokenizer) =
                NeuralTokenCheckpoint::read_with_tokenizer(bytes.as_slice())?;
            assert_eq!(tokenizer.vocab_size(), plan.size.vocabulary_size);
            let model = NeuralTokenModel::from_checkpoint(&snapshot)?;
            assert_eq!(model.execution().edges().rows(), cells);
            assert_eq!(model.trainable_cell_biases(), cells);
            assert_eq!(
                model.phase_scheduler().unwrap().phase(),
                TrainingPhase::FineTuning
            );
            options.budget.unwrap().check(&model)?;
            assert!(run(&path, options).is_err());
            assert_eq!(std::fs::read(&path)?, bytes);
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn shared_bias_relay_keeps_both_shared_parameters() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 4, NeuralTokenConfig::default())?;
        let permits = |parameters, visits| Budget { parameters, visits }.permits_relay(&model);
        assert!(permits(260, 1032)?);
        assert!(!permits(259, 1032)?);
        assert!(!permits(260, 1031)?);
        Ok(())
    }

    #[test]
    fn training_flags_are_explicit_and_unambiguous() -> TokenResult<()> {
        let options = |args: &[&str]| {
            TrainingOptions::parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        };
        assert_eq!(
            options(&[])?,
            TrainingOptions {
                batch: 4,
                cell_bias: false,
                fit_merges: false,
                budget: None,
            }
        );
        assert_eq!(
            options(&["--batch", "1", "--cell-bias"])?,
            TrainingOptions {
                batch: 1,
                cell_bias: true,
                fit_merges: false,
                budget: None,
            }
        );
        assert_eq!(options(&["--cell-bias", "--batch", "3"])?.batch, 3);
        assert!(options(&["--fit-merges", "--budget", "10", "20"])?.fit_merges);
        assert_eq!(
            options(&["--budget", "400", "1440", "--cell-bias"])?.budget,
            Some(Budget {
                parameters: 400,
                visits: 1440
            })
        );
        for bad in [
            vec!["--fit-merges", "--fit-merges"],
            vec!["--budget", "10"],
            vec!["--budget", "10", "20", "--budget", "10", "20"],
            vec!["--budget", "nan", "20"],
            vec!["--batch"],
            vec!["--batch", "0"],
            vec!["--batch", "2", "--batch", "3"],
            vec!["--cell-bias", "--cell-bias"],
            vec!["--ignored"],
        ] {
            assert!(options(&bad).is_err());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn uneven_text_round_trips_through_growth_stabilization_and_fine_tuning() -> TokenResult<()> {
    let dir = std::env::temp_dir().join(format!(
        "nerva-direct-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let train = dir.join("train");
    let valid = dir.join("valid");
    std::fs::write(
        &train,
        "ein hund ruht. ein kater sitzt. ein hund bellt. ein kater miaut.",
    )?;
    std::fs::write(&valid, "ein kater ruht. ein hund sitzt.")?;
    let (device, _) = direct::Backend::from_args(&["--device".into(), "0".into(), "train".into()])?;
    assert!(matches!(device, direct::Backend::Cuda(_)));
    let mut reference = None;
    for (name, backend) in [("cpu", &direct::Backend::Cpu), ("gpu", &device)] {
        let checkpoint = dir.join(name);
        let train_once = || {
            Job {
                train: train.to_str().unwrap(),
                validation: valid.to_str().unwrap(),
                checkpoint: &checkpoint,
                neurons: 100,
                degree: 8,
                updates: 12,
                merges: 0,
                options: TrainingOptions {
                    cell_bias: true,
                    fit_merges: false,
                    batch: 3,
                    budget: None,
                },
            }
            .run(backend)
        };
        train_once()?;
        let bytes = std::fs::read(&checkpoint)?;
        assert!(train_once().is_err());
        assert_eq!(std::fs::read(&checkpoint)?, bytes);
        let (snapshot, tokenizer) = NeuralTokenCheckpoint::read_with_tokenizer(bytes.as_slice())?;
        let loaded = NeuralTokenModel::from_checkpoint(&snapshot)?;
        assert_eq!(
            loaded.phase_scheduler().unwrap().phase(),
            TrainingPhase::FineTuning
        );
        assert!(loaded.execution().edges().rows() > 100);
        assert_eq!(loaded.vocab_size(), tokenizer.vocab_size());
        let mut model = NeuralTokenInference::from_checkpoint(&snapshot)?;
        let prompt = tokenizer.encode("ein ")?;
        for executor in [&direct::Backend::Cpu, &device] {
            let mut session = executor.session(&mut model, rule()?)?;
            let out = direct::generate(&mut session, &prompt, 24, None, None)?;
            assert_eq!(out.len(), 24);
            assert_eq!(&out, reference.get_or_insert_with(|| out.clone()));
        }
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
