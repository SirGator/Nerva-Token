//! Train and generate with direct graph ports on local text.
#[path = "neural_signal/generate.rs"]
mod direct;
use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, NeuralTokenCheckpoint, NeuralTokenConfig, NeuralTokenInference,
    NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult, Tokenizer,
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
    cell_bias: bool,
}

impl Job<'_> {
    fn run(self) -> TokenResult<()> {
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
        if self.cell_bias {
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
        let initial = model.evaluate_activity_language(trace, &validation)?;
        println!(
            "update=0 validation_nll={:.6} vocabulary={}",
            initial.loss,
            tokenizer.vocab_size()
        );
        for update in 1..=self.updates {
            let mut rows = Vec::with_capacity(BATCH);
            for _ in 0..BATCH {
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
            let (report, _) = model.train_activity_language_with_structure(
                trace,
                &rows,
                Some(growth),
                Some(pruning),
                Some(local),
            )?;
            targets += report.tokens;
            if [self.updates / 4, self.updates / 2, self.updates].contains(&update) {
                let score = model.evaluate_activity_language(trace, &validation)?;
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

fn generate(backend: &direct::Backend, path: &str, prompt: &str, count: usize, draw: Option<direct::Draw>) -> TokenResult<()> {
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
            if command == "train" && (rest.is_empty() || rest == ["--cell-bias"]) =>
        {
            Job {
                train, validation, checkpoint: Path::new(checkpoint),
                neurons: neurons.parse()?, degree: degree.parse()?, updates: updates.parse()?,
                merges: merges.parse()?, cell_bias: !rest.is_empty(),
            }.run()
        }
        [command, checkpoint, prompt, count, rest @ ..] if command == "generate" =>
            generate(&backend, checkpoint, prompt, count.parse()?, direct::sampling(rest)?),
        _ => Err("expected train TRAIN VALID CHECKPOINT NEURONS DEGREE UPDATES BPE_MERGES [--cell-bias], or [--device ORDINAL] generate CHECKPOINT PROMPT COUNT [TEMPERATURE TOP_P SEED]".into()),
    }
}
