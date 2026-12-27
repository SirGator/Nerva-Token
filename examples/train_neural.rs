//! Train and generate with direct graph ports on local text.
#[path = "neural_signal/generate.rs"]
mod direct;
use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, NeuralBatchConfig, NeuralTokenCheckpoint, NeuralTokenConfig,
    NeuralTokenInference, NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult, Tokenizer,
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
    batch: usize,
}

impl TrainingOptions {
    fn parse(mut args: &[String]) -> TokenResult<Self> {
        let mut cell_bias = false;
        let mut batch = None;
        while !args.is_empty() {
            match args {
                [flag, rest @ ..] if flag == "--cell-bias" && !cell_bias => {
                    cell_bias = true;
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
                _ => return Err("expected optional --cell-bias and --batch COUNT".into()),
            }
        }
        Ok(Self {
            cell_bias,
            batch: batch.unwrap_or(BATCH),
        })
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
        let train = read_to_string(self.train)?;
        let validation = read_to_string(self.validation)?;
        let tokenizer = Tokenizer::train_bpe(&train, &[&train], self.merges)?;
        let train = sequences(&tokenizer, &train)?;
        let validation = sequences(&tokenizer, &validation)?;
        let options = NeuralTokenConfig::default();
        let mut model = NeuralTokenModel::from_size(
            self.neurons,
            tokenizer.vocab_size(),
            self.degree,
            options,
        )?;
        if self.options.cell_bias {
            model.enable_trainable_cell_biases()?;
        }
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            max_development_evaluations: 1,
            max_consolidation_evaluations: 1,
            ..TransitionConfig::default()
        })?);
        let growth = GradientGrowth {
            minimum_descent: 0.,
            max_neurons: self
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
            let (report, _) = model.train_activity_language_batch(
                trace,
                &rows,
                NeuralBatchConfig {
                    #[cfg(feature = "cuda")]
                    device: match backend {
                        direct::Backend::Cpu => None,
                        direct::Backend::Cuda(gpu) => Some(gpu),
                    },
                    growth: Some(growth),
                    pruning: Some(pruning),
                    local: Some(local),
                    ..Default::default()
                },
            )?;
            targets += report.tokens;
            if [self.updates / 4, self.updates / 2, self.updates].contains(&update) {
                let score = evaluate(&mut model, trace, &validation, backend, batch)?;
                println!(
                    "update={update} phase={phase:?} targets={targets} validation_nll={:.6} neurons={} edges={}",
                    score.loss,
                    model.execution().edges().rows(),
                    model.execution().edges().len()
                );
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
        _ => Err("expected [--device ORDINAL] train TRAIN VALID CHECKPOINT NEURONS DEGREE UPDATES BPE_MERGES [--cell-bias] [--batch COUNT], or [--device ORDINAL] generate CHECKPOINT PROMPT COUNT [TEMPERATURE TOP_P SEED]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn training_flags_are_explicit_and_unambiguous() -> TokenResult<()> {
        let options = |args: &[&str]| {
            TrainingOptions::parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        };
        assert_eq!(
            options(&[])?,
            TrainingOptions {
                batch: 4,
                cell_bias: false
            }
        );
        assert_eq!(
            options(&["--batch", "1", "--cell-bias"])?,
            TrainingOptions {
                batch: 1,
                cell_bias: true
            }
        );
        assert_eq!(options(&["--cell-bias", "--batch", "3"])?.batch, 3);
        for bad in [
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
                    batch: 3,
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
