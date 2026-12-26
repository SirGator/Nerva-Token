use nerva::core::continuous::SlowState;
#[path = "compare/transformer.rs"]
mod transformer;

use nerva_token::{
    DeclarativeReadout, ModelSize, MultiScaleReadout, SamplingOptions, SplitMix64, TokenConfig, TokenModel, TokenResult, Tokenizer, export_model,
    load_declarative_model, load_exported_model, load_training_file, sample, save_training_file,
};
use std::{collections::BTreeSet, fs, num::NonZeroUsize, path::PathBuf, time::Instant};
#[path = "train_text/bigram_mix.rs"]
mod bigram_mix;
#[path = "train_text/fit_memory.rs"]
mod fit_memory;
#[path = "train_text/context_swap.rs"]
mod context_swap;
#[cfg(feature = "cuda")]
#[path = "train_text/profile_cuda.rs"]
mod profile_cuda;
#[path = "train_text/halting.rs"]
mod halting;
#[path = "train_text/routing_budget.rs"]
mod routing_budget;
#[path = "train_text/write_gate.rs"]
mod write_gate;
#[path = "train_text/needle_recall.rs"]
mod needle_recall;
#[path = "train_text/intrinsic_trace.rs"]
mod intrinsic_trace;



#[path = "train_text/transformer_checkpoint.rs"]
mod transformer_checkpoint;

use transformer::{FeedForward, Transformer};

const CONTEXT: usize = 24;
const BATCH: usize = 4;
const COPY_WIDTH: usize = 4;
const COMPARISON_CONTINUATION: usize = 64;
const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'-()";

fn print_comparison(
    model: &mut TokenModel,
    transformer: &Transformer,
    prompts: Vec<(&str, Vec<usize>)>,
    tokenizer: &Tokenizer,
    context: usize,
    sampling: Option<(u64, SamplingOptions)>,
    readout: &DeclarativeReadout,
) -> TokenResult<()> {
    if let Some((seed, options)) = sampling {
        println!(
            "comparison_sample_seed={seed} temperature={} top_p={} repetition_penalty={} repetition_window={}",
            options.temperature, options.top_p, options.repetition_penalty, options.repetition_window,
        );
    }
    for (index, (prompt, tokens)) in prompts.iter().enumerate() {
        let (nerva, baseline) = if let Some((seed, options)) = sampling {
            let seed = seed.wrapping_add(index as u64);
            (
                model.sample_declarative(
                    tokens, COMPARISON_CONTINUATION, readout.clone(), options, &mut SplitMix64::new(seed),
                )?,
                transformer.sample(
                    tokens, COMPARISON_CONTINUATION, context, options,
                    &mut SplitMix64::new(seed),
                )?,
            )
        } else {
            (
                model.greedy_declarative(tokens, COMPARISON_CONTINUATION, readout.clone())?,
                transformer.greedy(tokens, COMPARISON_CONTINUATION, context)?,
            )
        };
        println!(
            "comparison_prompt={} prompt={:?} nerva={:?} transformer={:?}",
            index + 1,
            prompt,
            tokenizer.decode(&nerva[tokens.len()..])?,
            tokenizer.decode(&baseline[tokens.len()..])?,
        );
    }
    Ok(())
}

fn normalize(text: &str) -> String {
    text.to_ascii_lowercase()
        .chars()
        .map(|symbol| {
            if ALPHABET.contains(symbol) {
                symbol
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_slow_state(value: &str) -> TokenResult<SlowState> {
    let values = value.split(',').map(str::parse::<f32>).collect::<Result<Vec<_>, _>>()?;
    let [retention, input_gain, coupling] = values.as_slice() else {
        return Err("--slow-state requires RETENTION,INPUT_GAIN,COUPLING".into());
    };
    if !(0.0..1.0).contains(retention) || !input_gain.is_finite() || !coupling.is_finite() {
        return Err("--slow-state requires retention in [0, 1) and finite gains".into());
    }
    Ok(SlowState { retention: *retention, input_gain: *input_gain, coupling: *coupling })
}

fn evaluation_windows(tokens: &[usize]) -> impl ExactSizeIterator<Item = &[usize; CONTEXT + 1]> {
    tokens.as_chunks::<{ CONTEXT + 1 }>().0.iter().take(16)
}

fn evaluation(model: &mut TokenModel, sequences: &[Vec<usize>]) -> TokenResult<f64> {
    let reports = model.evaluate_declarative_batch_packed(sequences, 0, None)?;
    let (loss, count) = reports.iter().fold((0.0, 0), |(loss, count), (report, _)| {
        (loss + f64::from(report.loss) * report.tokens as f64, count + report.tokens)
    });
    Ok(loss / count as f64)
}

fn bigram_loss_for_pairs<'a>(
    training: &[Vec<usize>],
    pairs: impl Iterator<Item = &'a [usize]>,
    vocabulary: usize,
) -> f64 {
    let (counts, totals) = bigram_counts(training, vocabulary);
    let (loss, transitions) = pairs.fold((0.0, 0_usize), |(loss, transitions), pair| {
        let term = (totals[pair[0]] as f64 / counts[pair[0]][pair[1]] as f64).ln();
        (loss + term, transitions + 1)
    });
    loss / transitions as f64
}

fn bigram_counts(training: &[Vec<usize>], vocabulary: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut counts = vec![vec![1_usize; vocabulary]; vocabulary];
    let mut totals = vec![vocabulary; vocabulary];
    for pair in training.iter().flat_map(|document| document.windows(2)) {
        counts[pair[0]][pair[1]] += 1;
        totals[pair[0]] += 1;
    }
    (counts, totals)
}

fn training_window(documents: &[Vec<usize>], context: usize, mut index: usize) -> Option<&[usize]> {
    for document in documents {
        let windows = document.len().saturating_sub(context);
        if index < windows {
            return Some(&document[index..=index + context]);
        }
        index -= windows;
    }
    None
}

#[derive(Clone, Copy, Debug)]
enum PrefixAblation {
    Warm,
    Cold,
}

impl PrefixAblation {
    fn parse(arm: &str) -> TokenResult<Self> {
        match arm {
            "warm" => Ok(Self::Warm),
            "cold" => Ok(Self::Cold),
            _ => Err("--prefix-ablation expects warm or cold".into()),
        }
    }

    fn retained_prefix(self, prefix: usize) -> usize {
        match self {
            Self::Warm => prefix,
            Self::Cold => 0,
        }
    }
}

fn full_evaluation_windows(tokens: &[usize]) -> impl Iterator<Item = &[usize]> {
    windows_with_context(tokens, NonZeroUsize::new(CONTEXT).expect("positive context"))
}

fn windows_with_context(
    tokens: &[usize],
    context: NonZeroUsize,
) -> impl Iterator<Item = &[usize]> {
    (1..tokens.len()).step_by(context.get()).map(move |start| {
        let end = start.saturating_add(context.get()).min(tokens.len());
        &tokens[start - 1..end]
    })
}

fn score_windows(
    model: &mut TokenModel,
    windows: &[Vec<usize>],
    readout: &DeclarativeReadout,
) -> TokenResult<(usize, usize, f64)> {
    let mut predictions = 0;
    let mut correct = 0;
    let mut loss = 0.0;
    for batch in windows.chunks(16) {
        for (report, hits) in model.evaluate_declarative_batch_packed(batch, 0, readout.clone())? {
            predictions += report.tokens;
            correct += hits;
            loss += f64::from(report.loss) * report.tokens as f64;
        }
    }
    Ok((predictions, correct, loss / predictions as f64))
}

struct BestValidation {
    #[cfg(feature = "cuda")]
    cuda_device: Option<usize>,
    every: NonZeroUsize,
    keep_all: bool,
    windows: Vec<Vec<usize>>,
    best: Option<(usize, f64)>,
}

impl BestValidation {
    fn observe(
        &mut self,
        model: &mut TokenModel,
        tokenizer: &Tokenizer,
        output: &std::path::Path,
        update: usize,
    ) -> TokenResult<()> {
        let (_, _, loss) = score_windows(model, &self.windows, &DeclarativeReadout::Backbone)?;
        if !loss.is_finite() {
            return Err("nonfinite full validation loss".into());
        }
        println!("full_validation_update={update} loss={loss:.9}");
        let improves = self.best.is_none_or(|(_, best_loss)| loss < best_loss);
        if !improves && !self.keep_all {
            return Ok(());
        }

        let candidate = output.join(format!("validation-{update}"));
        let pending = output.join(format!(".validation-{update}.pending"));
        fs::create_dir(&pending)?;
        save_training_file(model, tokenizer, pending.join("training.nt"))?;
        export_model(model, tokenizer, pending.join("model.nt"))?;
        let (mut inference, vocabulary) = load_exported_model(pending.join("model.nt"))?;
        #[cfg(feature = "cuda")]
        if let Some(device) = self.cuda_device {
            inference.use_cuda(device)?;
        }
        let (_, _, restored_loss) =
            score_windows(&mut inference, &self.windows, &DeclarativeReadout::Backbone)?;
        if vocabulary != *tokenizer || restored_loss != loss {
            return Err("validation checkpoint export changed tokenizer or loss".into());
        }
        fs::rename(&pending, &candidate)?;
        if improves {
            self.best = Some((update, loss));
            println!("validation_candidate={candidate:?}");
        } else {
            println!("validation_checkpoint={candidate:?}");
        }
        Ok(())
    }
}

fn evaluate_export(path: &str, documents: &[String]) -> TokenResult<()> {
    let (context, documents) = match documents.split_first() {
        Some((option, remaining)) if option.starts_with("--eval-context=") => (
            Some(option["--eval-context=".len()..].parse::<NonZeroUsize>()?),
            remaining,
        ),
        _ => (None, documents),
    };
    if documents.is_empty() {
        return Err("evaluation needs at least one test document".into());
    }
    let (mut model, tokenizer) = load_exported_model(path)?;
    println!("document\tscope\tpredictions\tcorrect\tloss");
    for document in documents {
        let text = normalize(&fs::read_to_string(document)?);
        let tokens = tokenizer.encode(&text)?;
        if let Some(context) = context {
            if tokens.len() <= context.get() {
                return Err("evaluation document requires more tokens than its context".into());
            }
            let windows: Vec<_> = windows_with_context(&tokens, context).map(<[_]>::to_vec).collect();
            let (predictions, correct, loss) =
                score_windows(&mut model, &windows, &DeclarativeReadout::Backbone)?;
            println!("{document:?}	full	{predictions}	{correct}	{loss:.9}");
            continue;
        }
        if text.len() <= CONTEXT {
            return Err("evaluation document requires at least one full context".into());
        }
        for (scope, windows) in [
            (
                "prefix",
                evaluation_windows(&tokens)
                    .map(|window| window.to_vec())
                    .collect::<Vec<_>>(),
            ),
            (
                "full",
                full_evaluation_windows(&tokens)
                    .map(<[_]>::to_vec)
                    .collect(),
            ),
        ] {
            let (predictions, correct, loss) = score_windows(&mut model, &windows, &DeclarativeReadout::Backbone)?;
            println!("{document:?}\t{scope}\t{predictions}\t{correct}\t{loss:.9}");
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum EvaluationReadout {
    Plain,
    Archived,
    Ablated,
}

impl EvaluationReadout {
    fn parse(args: &[String]) -> (Self, &[String]) {
        match args.split_first() {
            Some((option, remaining)) if option == "--archived-readout" => (Self::Archived, remaining),
            Some((option, remaining)) if option == "--archived-backbone" => (Self::Ablated, remaining),
            _ => (Self::Plain, args),
        }
    }

    fn load(self, path: &str) -> TokenResult<(TokenModel, Tokenizer, DeclarativeReadout)> {
        match self {
            Self::Plain => {
                let (model, tokenizer) = load_exported_model(path)?;
                Ok((model, tokenizer, DeclarativeReadout::Backbone))
            }
            Self::Archived => load_declarative_model(path),
            Self::Ablated => {
                let (model, tokenizer, _) = load_declarative_model(path)?;
                Ok((model, tokenizer, DeclarativeReadout::Backbone))
            }
        }
    }

    fn load_on_device(
        self, path: &str, cuda_device: Option<usize>,
    ) -> TokenResult<(TokenModel, Tokenizer, DeclarativeReadout)> {
        #[cfg(not(feature = "cuda"))]
        if cuda_device.is_some() {
            return Err("--cuda-device requires the cuda feature".into());
        }
        let loaded = self.load(path)?;
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda_device {
            let (mut model, tokenizer, readout) = loaded;
            model.use_cuda(device)?;
            return Ok((model, tokenizer, readout));
        }
        Ok(loaded)
    }
}

fn evaluate_character_loss(path: &str, documents: &[String]) -> TokenResult<()> {
    let (selection, mut documents) = EvaluationReadout::parse(documents);
    let mut context = NonZeroUsize::new(CONTEXT).expect("positive context");
    let mut cuda_device: Option<usize> = None;
    while let Some((option, remaining)) = documents.split_first() {
        if let Some(value) = option.strip_prefix("--context=") {
            context = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--cuda-device=") {
            cuda_device = Some(value.parse()?);
        } else {
            break;
        }
        documents = remaining;
    }
    if documents.is_empty() {
        return Err("character evaluation needs at least one test document".into());
    }
    let (mut model, tokenizer, readout) = selection.load_on_device(path, cuda_device)?;
    println!("document\tpredicted_tokens\tpredicted_characters\tnats_per_token\tnats_per_character");
    for document in documents {
        let text = normalize(&fs::read_to_string(document)?);
        let tokens = tokenizer.encode(&text)?;
        if tokens.len() < 2 {
            return Err("each document requires at least one token transition".into());
        }
        let windows = windows_with_context(&tokens, context)
            .map(<[_]>::to_vec)
            .collect::<Vec<_>>();
        let (predictions, _, loss) =
            score_windows(&mut model, &windows, &readout)?;
        // Full evaluation scores every token except the first, even across window boundaries.
        let first = tokenizer.decode(&tokens[..1])?.chars().count();
        let characters = text.chars().count() - first;
        let per_character = loss * predictions as f64 / characters as f64;
        println!("{document:?}\t{predictions}\t{characters}\t{loss:.9}\t{per_character:.9}");
    }
    Ok(())
}

fn boundary_targets(
    tokens: usize, context: NonZeroUsize, longest_history: usize,
) -> impl Iterator<Item = usize> {
    let stride = context.get();
    let first_boundary = longest_history.div_ceil(stride).max(1).saturating_mul(stride);
    (first_boundary.saturating_add(1)..tokens).step_by(stride)
}

fn boundary_windows(
    tokens: &[usize],
    context: NonZeroUsize,
    targets: NonZeroUsize,
    history: usize,
    longest_history: usize,
) -> Vec<Vec<usize>> {
    boundary_targets(tokens.len(), context, longest_history)
        .map(|first_target| {
            let start = first_target - 1 - history;
            let end = first_target.saturating_add(targets.get()).min(tokens.len());
            tokens[start..end].to_vec()
        })
        .collect()
}

fn swap_boundary_prefixes(windows: &mut [Vec<usize>], history: usize, tail: NonZeroUsize) {
    // All windows predict from the same boundary. Rotate only the older
    // input tokens so the recent input and the scored targets stay fixed.
    let prefix = history + 1 - tail.get();
    let donors: Vec<_> = windows.iter().map(|window| window[..prefix].to_vec()).collect();
    let shift = windows.len() / 2;
    for (index, window) in windows.iter_mut().enumerate() {
        window[..prefix].copy_from_slice(&donors[(index + shift) % donors.len()]);
    }
}

fn score_window_boundaries(path: &str, args: &[String]) -> TokenResult<()> {
    let (selection, args) = EvaluationReadout::parse(args);
    let [context, targets, documents @ ..] = args else {
        return Err("usage: train_text --score-window-boundaries MODEL CONTEXT TARGETS [--cuda-device=N] [--histories=0,256,512] [--per-boundary] [--swap-prefix-before-tail=N] DOCUMENT...".into());
    };
    let context = context.parse::<NonZeroUsize>()?;
    let targets = targets.parse::<NonZeroUsize>()?;
    let (cuda_device, documents) = if let Some((option, remaining)) = documents.split_first()
        && let Some(device) = option.strip_prefix("--cuda-device=")
    {
        (Some(device.parse()?), remaining)
    } else {
        (None, documents)
    };
    let (histories, documents) = if let Some((option, remaining)) = documents.split_first()
        && let Some(value) = option.strip_prefix("--histories=")
    {
        let histories = value.split(',').map(str::parse::<usize>).collect::<Result<Vec<_>, _>>()?;
        if histories.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("histories must be strictly increasing".into());
        }
        (Some(histories), remaining)
    } else {
        (None, documents)
    };
    let (per_boundary, documents) = match documents.split_first() {
        Some((option, remaining)) if option == "--per-boundary" => (true, remaining),
        _ => (false, documents),
    };
    let (swap_tail, documents) = match documents.split_first() {
        Some((option, remaining)) if option.starts_with("--swap-prefix-before-tail=") => (
            Some(option.trim_start_matches("--swap-prefix-before-tail=").parse::<NonZeroUsize>()?),
            remaining,
        ),
        _ => (None, documents),
    };
    if documents.is_empty() || targets > context {
        return Err("boundary scoring requires documents and targets no larger than the context".into());
    }
    let (mut model, tokenizer, readout) = selection.load_on_device(path, cuda_device)?;
    let legacy = [0, context.get()];
    let horizons = histories.as_deref().unwrap_or(&legacy);
    let longest = horizons.last().copied().unwrap_or(0);
    if let Some(tail) = swap_tail
        && horizons.iter().any(|&history| tail.get() > history)
    {
        return Err("a swapped prefix must contain at least one token before the shared tail".into());
    }
    if per_boundary {
        println!("document\tfirst_target_token_index\tpredicted_tokens\thistory_tokens\tnats_per_token");
    } else if histories.is_some() {
        println!("document\tcontext\ttargets_per_boundary\tpredicted_tokens\thistory_tokens\tnats_per_token");
    } else {
        println!("document\tcontext\ttargets_per_boundary\tpredicted_tokens\tcold_nats_per_token\twarm_nats_per_token");
    }
    for document in documents {
        let tokens = tokenizer.encode(&normalize(&fs::read_to_string(document)?))?;
        let mut results = Vec::with_capacity(horizons.len());
        for &history in horizons {
            let mut windows = boundary_windows(&tokens, context, targets, history, longest);
            if windows.is_empty() {
                return Err("each document requires a target beyond the first shared boundary".into());
            }
            if let Some(tail) = swap_tail {
                let separation = (windows.len() / 2).saturating_mul(context.get());
                if separation < history.saturating_add(1).saturating_add(targets.get()) {
                    return Err("prefix swapping requires disjoint donor and scored windows".into());
                }
                swap_boundary_prefixes(&mut windows, history, tail);
            }
            let mut count = 0;
            let mut loss = 0.0;
            let mut first_targets = boundary_targets(tokens.len(), context, longest);
            for batch in windows.chunks(16) {
                for (report, _) in model.evaluate_declarative_batch_packed(batch, history, readout.clone())? {
                    if per_boundary {
                        let position = first_targets.next().expect("one target index per window");
                        println!("{document:?}\t{position}\t{}\t{history}\t{:.9}",
                                 report.tokens, report.loss);
                    }
                    count += report.tokens;
                    loss += f64::from(report.loss) * report.tokens as f64;
                }
            }
            results.push((count, loss / count as f64));
        }
        let count = results[0].0;
        if results.iter().any(|&(n, _)| n != count) {
            return Err("boundary histories must score the same targets".into());
        }
        if per_boundary {
            continue;
        }
        if histories.is_some() {
            for (&history, &(_, loss)) in horizons.iter().zip(&results) {
                println!("{document:?}\t{context}\t{targets}\t{count}\t{history}\t{loss:.9}");
            }
        } else {
            let [(_, cold), (_, warm)] = results.as_slice() else {
                unreachable!("legacy evaluation has exactly two histories");
            };
            println!("{document:?}\t{context}\t{targets}\t{count}\t{cold:.9}\t{warm:.9}");
        }
    }
    Ok(())
}

fn score_paired_boundary_swaps(
    model: &mut TokenModel,
    transformer: &Transformer,
    tokenizer: &Tokenizer,
    context: NonZeroUsize,
    documents: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> TokenResult<()> {
    let targets = NonZeroUsize::new(16).unwrap();
    let tail = NonZeroUsize::new(16).unwrap();
    let longest = context.get().checked_sub(targets.get())
        .filter(|&value| value > 64)
        .ok_or("paired context swaps require an evaluation context above 80 tokens")?;
    println!("document\thistory\tshared_tail\tposition\ttargets\tcondition\tnerva_loss\ttransformer_loss");
    for (name, text) in documents {
        let tokens = tokenizer.encode(text.as_ref())?;
        for history in [64, longest] {
            let mut windows = boundary_windows(&tokens, context, targets, history, longest);
            if (windows.len() / 2).saturating_mul(context.get()) < history + 1 + targets.get() {
                return Err("paired context swaps require disjoint donor and scored windows".into());
            }
            for condition in ["actual", "swapped"] {
                if condition == "swapped" {
                    swap_boundary_prefixes(&mut windows, history, tail);
                }
                let mut positions = boundary_targets(tokens.len(), context, longest);
                for batch in windows.chunks(16) {
                    let scores = model.evaluate_declarative_batch_packed(
                        batch, history, DeclarativeReadout::Backbone,
                    )?;
                    for (window, (report, _)) in batch.iter().zip(scores) {
                        let position = positions.next().ok_or("missing paired boundary position")?;
                        let target_count = window.len() - 1 - history;
                        if report.tokens != target_count {
                            return Err("paired boundary evaluation changed the target count".into());
                        }
                        let loss = transformer.score_suffix(window, history)?;
                        println!("{:?}\t{history}\t{tail}\t{position}\t{target_count}\t{condition}\t{:.9}\t{loss:.9}",
                                 name.as_ref(), report.loss);
                    }
                }
            }
        }
    }
    Ok(())
}

fn score_suffixes(path: &str, args: &[String]) -> TokenResult<()> {
    let (selection, args) = EvaluationReadout::parse(args);
    let [cases] = args else {
        return Err("usage: train_text --score-suffixes MODEL [--archived-readout|--archived-backbone] CASES".into());
    };
    let (mut model, tokenizer, readout) = selection.load(path)?;
    let source = fs::read_to_string(cases)?;
    println!("case\tprompt_tokens\tsuffix_tokens\tsuffix_characters\tnats_per_character");
    for (index, line) in source.lines().enumerate() {
        let mut fields = line.split('\t');
        let (Some(prompt), Some(suffix), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(format!(
                "line {} must contain a prompt and suffix separated by a tab",
                index + 1
            ).into());
        };
        let mut tokens = tokenizer.encode(prompt)?;
        let prompt_tokens = tokens.len();
        let target = tokenizer.encode(suffix)?;
        if prompt_tokens == 0 || target.is_empty() {
            return Err(format!(
                "line {} requires nonempty prompt and suffix tokens",
                index + 1
            ).into());
        }
        let suffix_tokens = target.len();
        tokens.extend(target);
        let (report, _) = model.evaluate_declarative_suffix(&tokens, prompt_tokens - 1, readout.clone())?;
        if report.tokens != suffix_tokens {
            return Err("scored token count does not match the suffix".into());
        }
        let characters = suffix.chars().count();
        let loss = f64::from(report.loss) * report.tokens as f64 / characters as f64;
        println!("{}\t{prompt_tokens}\t{suffix_tokens}\t{characters}\t{loss:.9}", index + 1);
    }
    Ok(())
}

fn probe_memory(args: &[String]) -> TokenResult<()> {
    let [path, validation, tests @ ..] = args else {
        return Err("usage: train_text --probe-memory MODEL VALIDATION TEST [TEST ...]".into());
    };
    if tests.is_empty() {
        return Err("provide a separate test document".into());
    }
    let (mut model, tokenizer) = load_exported_model(path)?;
    let mut seen = BTreeSet::new();
    let mut prepare = |path: &str| -> TokenResult<Vec<Vec<usize>>> {
        let path = fs::canonicalize(path)?;
        let text = normalize(&fs::read_to_string(path)?);
        let tokens = tokenizer.encode(&text)?;
        if !seen.insert(text) {
            return Err("validation and test documents must contain distinct normalized text".into());
        }
        if tokens.len() < 2 {
            return Err("each document requires at least one token transition".into());
        }
        Ok(full_evaluation_windows(&tokens).map(<[_]>::to_vec).collect())
    };

    let validation_windows = prepare(validation)?;
    let readout = |mix| {
        if mix == 0.0 {
            DeclarativeReadout::Backbone
        } else {
            DeclarativeReadout::MultiScale(MultiScaleReadout {
                mix,
                retentions: vec![0.25, 0.75],
            })
        }
    };
    let mut best = (0.0, f64::INFINITY);
    println!("document\tsplit\tmix\tpredictions\tcorrect\tloss");
    for mix in [0.0, 0.05, 0.15, 0.35] {
        let (predictions, correct, loss) =
            score_windows(&mut model, &validation_windows, &readout(mix))?;
        if !loss.is_finite() {
            return Err("memory validation loss must be finite".into());
        }
        println!("{validation:?}\tvalidation\t{mix}\t{predictions}\t{correct}\t{loss:.9}");
        if mix > 0.0 && loss < best.1 {
            best = (mix, loss);
        }
    }
    for test in tests {
        let windows = prepare(test)?;
        for mix in [0.0, best.0] {
            let (predictions, correct, loss) =
                score_windows(&mut model, &windows, &readout(mix))?;
            println!("{test:?}\ttest\t{mix}\t{predictions}\t{correct}\t{loss:.9}");
        }
    }
    Ok(())
}

fn main() -> TokenResult<()> {
    run(std::env::args().skip(1).collect())
}

fn run(args: Vec<String>) -> TokenResult<()> {
    if let Some((command, parameters)) = args.split_first() && command == "--intrinsic-trace-book" {
        return intrinsic_trace::run(parameters);
    }
    if let Some((command, parameters)) = args.split_first() && command == "--gated-trace-book" {
        return intrinsic_trace::run_gated(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && matches!(
            command.as_str(),
            "--profile-cuda" | "--profile-cuda-generate" | "--profile-cuda-train" | "--profile-cuda-replay"
        )
    {
        #[cfg(feature = "cuda")]
        return match command.as_str() {
            "--profile-cuda-generate" => profile_cuda::generate(parameters),
            "--profile-cuda-train" => profile_cuda::train(parameters),
            "--profile-cuda-replay" => profile_cuda::train_replay(parameters),
            _ => profile_cuda::run(parameters),
        };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = parameters;
            return Err("--profile-cuda requires the cuda feature".into());
        }
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--score-context-swaps"
    {
        return context_swap::run(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--generate-token-halting"
    {
        return halting::generate_token_policy(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--derive-static-routing"
    {
        return routing_budget::derive(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--score-routing-budget"
    {
        return routing_budget::run(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--score-activity-halting"
    {
        return halting::score_activity_policy(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--score-token-halting"
    {
        return halting::score_token_policy(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--probe-halting-depth"
    {
        return halting::probe_depth(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--fit-halting-depth"
    {
        return halting::fit(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--score-halting"
    {
        return halting::run(parameters);
    }
    if let [command, path, parameters @ ..] = args.as_slice()
        && command == "--score-window-boundaries"
    {
        return score_window_boundaries(path, parameters);
    }
    if let [command, path, cases @ ..] = args.as_slice()
        && command == "--score-suffixes"
    {
        return score_suffixes(path, cases);
    }
    if let [command, path, documents @ ..] = args.as_slice()
        && command == "--evaluate-characters"
    {
        return evaluate_character_loss(path, documents);
    }
    if let Some((command, parameters)) = args.split_first()
        && matches!(command.as_str(), "--fit-memory" | "--fit-attention" | "--fit-associative")
    {
        return fit_memory::run(parameters, command);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--fit-needle-recall"
    {
        return needle_recall::fit(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--probe-write-gate"
    {
        return write_gate::run(parameters);
    }
    if let Some((command, parameters)) = args.split_first()
        && command == "--probe-memory"
    {
        return probe_memory(parameters);
    }
    if args
        .first()
        .is_some_and(|command| command == "--generate-mix")
    {
        return bigram_mix::generate(&args[1..]);
    }
    if args
        .first()
        .is_some_and(|command| command == "--mix-bigram")
    {
        return bigram_mix::run(&args[1..]);
    }
    if let [command, path, documents @ ..] = args.as_slice()
        && command == "--evaluate"
    {
        return evaluate_export(path, documents);
    }
    let [train, validation, test, output, updates, options @ ..] = args.as_slice() else {
        return Err("usage: train_text TRAIN VALIDATION TEST OUTPUT_DIRECTORY UPDATES [--seed=N] [--transformer] [--transformer-lr=RATE] [--transformer-feed-forward=relu|swiglu] [--transformer-schedule=WARMUP,TOTAL] [--transformer-weight-decay=VALUE] [--transformer-cuda-device=N] [--transformer-checkpoint=PATH] [--transformer-checkpoint-every=N] [--transformer-resume-from=PATH] [--compare-prompts=PATH] [--generation-only | --paired-evaluation-only | --paired-boundary-swaps | --paired-needle-recall] [--reference-readout=archived|backbone] [--compare-sample-seed=N] [--compare-temperature=VALUE] [--compare-top-p=VALUE] [--compare-repetition-penalty=RATE] [--train-extra=PATH] [--reference-from=MODEL] [--resume-from=CHECKPOINT] [--test-extra=PATH] [--best-validation-every=N] [--keep-validation-checkpoints] [--train-context=N] [--bptt-window=N | --replay-segment=N | --reset-training-every=N] [--predictions-per-update=N] [--eval-context=N] [--cuda-device=N] [--prefix-ablation=warm|cold] [--neurons=N] [--backbone-lr=RATE] [--head-lr=RATE] [--head-init-reference-width=N] [--bpe-merges=N | --vocab-size=N] [--tokenizer-from=MODEL] [--train-memory] [--slow-state=RETENTION,INPUT_GAIN,COUPLING] [--slow-retentions=R1,R2,...] [--no-preview]".into());
    };
    let updates: NonZeroUsize = updates.parse()?;
    let mut seed = None;
    let mut compare = false;
    let mut transformer_rate = None;
    let mut transformer_feed_forward = None;
    let mut transformer_schedule = None;
    let mut transformer_weight_decay: Option<f32> = None;
    let mut transformer_cuda_device: Option<usize> = None;
    let mut transformer_resume = None;
    let mut transformer_checkpoint = None;
    let mut transformer_checkpoint_every: Option<NonZeroUsize> = None;
    let mut compare_prompts = None;
    let mut generation_only = false;
    let mut paired_evaluation_only = false;
    let mut paired_boundary_swaps = false;
    let mut paired_needle_recall = false;
    let mut needle_single_write = false;
    let mut needle_mask_filler = false;
    let mut needle_aligned_query = false;
    let mut needle_validation_only = false;
    let mut needle_memory_mix = None;
    let mut needle_gate_bias_shift = None;
    let mut needle_empty_memory = false;
    let mut needle_retention = None;
    let mut needle_additive_writes = false;
    let mut reference_readout = EvaluationReadout::Plain;
    let mut comparison_sample_seed: Option<u64> = None;
    let mut comparison_temperature: Option<f32> = None;
    let mut comparison_top_p: Option<f32> = None;
    let mut comparison_repetition_penalty: Option<f32> = None;
    let mut bpe_merges = 0;
    let mut vocabulary_target: Option<usize> = None;
    let mut tokenizer_from = None;
    let mut prediction_budget = CONTEXT * BATCH;
    let mut evaluation_context: Option<NonZeroUsize> = None;
    let mut cuda_device: Option<usize> = None;
    let mut train_memory = false;
    let mut slow_state = None;
    let mut slow_retentions = None;
    let mut preview = true;
    let mut backbone_rate = None;
    let mut head_rate = None;
    let mut head_reference_width = None;
    let mut training_context = CONTEXT;
    let mut bptt_window: Option<NonZeroUsize> = None;
    let mut replay_segment: Option<NonZeroUsize> = None;
    let mut reset_training_every: Option<NonZeroUsize> = None;
    let mut neurons = None;
    let mut prefix_ablation = None;
    let mut reference_from = None;
    let mut resume_from = None;
    let mut extra_tests = Vec::new();
    let mut best_validation_every = None;
    let mut keep_validation_checkpoints = false;
    let mut training_paths = vec![train.as_str()];
    for option in options {
        if let Some(value) = option.strip_prefix("--seed=") {
            seed = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--transformer-lr=") {
            transformer_rate = Some(value.parse::<f32>()?);
        } else if let Some(kind) = option.strip_prefix("--transformer-feed-forward=") {
            transformer_feed_forward = Some(match kind {
                "relu" => FeedForward::Relu,
                "swiglu" => FeedForward::SwiGlu,
                _ => return Err("--transformer-feed-forward expects relu or swiglu".into()),
            });
        } else if let Some(schedule) = option.strip_prefix("--transformer-schedule=") {
            transformer_schedule = Some(transformer_checkpoint::Schedule::parse(schedule)?);
        } else if let Some(value) = option.strip_prefix("--transformer-weight-decay=") {
            transformer_weight_decay = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--transformer-cuda-device=") {
            transformer_cuda_device = Some(value.parse()?);
        } else if let Some(path) = option.strip_prefix("--transformer-checkpoint=") {
            transformer_checkpoint = Some(PathBuf::from(path));
        } else if let Some(value) = option.strip_prefix("--transformer-checkpoint-every=") {
            transformer_checkpoint_every = Some(value.parse()?);
        } else if let Some(path) = option.strip_prefix("--transformer-resume-from=") {
            transformer_resume = Some(PathBuf::from(path));
            compare = true;
        } else if let Some(path) = option.strip_prefix("--compare-prompts=") {
            compare_prompts = Some(fs::read_to_string(path)?);
        } else if option == "--generation-only" {
            generation_only = true;
        } else if option == "--paired-boundary-swaps" {
            paired_evaluation_only = true;
            paired_boundary_swaps = true;
        } else if matches!(option.as_str(), "--paired-needle-recall" | "--paired-needle-single-write") {
            paired_evaluation_only = true;
            paired_needle_recall = true;
            needle_single_write = option == "--paired-needle-single-write";
        } else if option == "--needle-validation-only" {
            needle_validation_only = true;
        } else if option == "--needle-mask-filler" {
            needle_mask_filler = true;
        } else if option == "--needle-aligned-query" {
            needle_aligned_query = true;
        } else if let Some(value) = option.strip_prefix("--needle-memory-mix=") {
            let mix = value.parse::<f32>()?;
            if !(mix > 0.0 && mix <= 1.0) {
                return Err("needle memory mix must lie in (0, 1]".into());
            }
            needle_memory_mix = Some(mix);
        } else if let Some(value) = option.strip_prefix("--needle-gate-bias-shift=") {
            let shift = value.parse::<f32>()?;
            if !shift.is_finite() {
                return Err("needle gate bias shift must be finite".into());
            }
            needle_gate_bias_shift = Some(shift);
        } else if let Some(value) = option.strip_prefix("--needle-retention=") {
            let retention = value.parse::<f32>()?;
            if !(0.0..=1.0).contains(&retention) {
                return Err("needle retention must lie in [0, 1]".into());
            }
            needle_retention = Some(retention);
        } else if option == "--needle-additive-writes" {
            needle_additive_writes = true;
        } else if option == "--needle-empty-memory" {
            needle_empty_memory = true;
        } else if option == "--paired-evaluation-only" {
            paired_evaluation_only = true;
        } else if let Some(value) = option.strip_prefix("--reference-readout=") {
            reference_readout = match value {
                "archived" => EvaluationReadout::Archived,
                "backbone" => EvaluationReadout::Ablated,
                _ => return Err("--reference-readout expects archived or backbone".into()),
            };
        } else if let Some(value) = option.strip_prefix("--compare-sample-seed=") {
            comparison_sample_seed = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--compare-temperature=") {
            comparison_temperature = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--compare-top-p=") {
            comparison_top_p = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--compare-repetition-penalty=") {
            comparison_repetition_penalty = Some(value.parse()?);
        } else if let Some(path) = option.strip_prefix("--train-extra=") {
            training_paths.push(path);
        } else if let Some(value) = option.strip_prefix("--bpe-merges=") {
            bpe_merges = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--vocab-size=") {
            vocabulary_target = Some(value.parse()?);
        } else if let Some(path) = option.strip_prefix("--tokenizer-from=") {
            tokenizer_from = Some(path);
        } else if let Some(value) = option.strip_prefix("--predictions-per-update=") {
            prediction_budget = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--eval-context=") {
            evaluation_context = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--cuda-device=") {
            cuda_device = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--backbone-lr=") {
            backbone_rate = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--head-lr=") {
            head_rate = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--head-init-reference-width=") {
            head_reference_width = Some(value.parse::<NonZeroUsize>()?);
        } else if let Some(value) = option.strip_prefix("--neurons=") {
            neurons = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--train-context=") {
            training_context = value.parse()?;
        } else if let Some(value) = option.strip_prefix("--bptt-window=") {
            bptt_window = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--replay-segment=") {
            replay_segment = Some(value.parse()?);
        } else if let Some(value) = option.strip_prefix("--reset-training-every=") {
            reset_training_every = Some(value.parse()?);
        } else if let Some(arm) = option.strip_prefix("--prefix-ablation=") {
            prefix_ablation = Some(PrefixAblation::parse(arm)?);
        } else if let Some(path) = option.strip_prefix("--reference-from=") {
            reference_from = Some(path);
            compare = true;
        } else if let Some(path) = option.strip_prefix("--resume-from=") {
            resume_from = Some(path);
        } else if let Some(interval) = option.strip_prefix("--best-validation-every=") {
            best_validation_every = Some(interval.parse::<NonZeroUsize>()?);
        } else if option == "--keep-validation-checkpoints" {
            keep_validation_checkpoints = true;
        } else if let Some(path) = option.strip_prefix("--test-extra=") {
            extra_tests.push(path);
        } else if let Some(value) = option.strip_prefix("--slow-state=") {
            slow_state = Some(parse_slow_state(value)?);
        } else if let Some(value) = option.strip_prefix("--slow-retentions=") {
            let retentions = value.split(',').map(str::parse::<f32>).collect::<Result<Vec<_>, _>>()?;
            if retentions.iter().any(|retention| !(0.0..1.0).contains(retention)) {
                return Err("--slow-retentions requires each initial retention in [0, 1)".into());
            }
            slow_retentions = Some(retentions);
        } else if option == "--train-memory" {
            train_memory = true;
        } else if option == "--no-preview" {
            preview = false;
        } else if option == "--transformer" {
            compare = true;
        } else {
            return Err(format!("unknown benchmark option {option}").into());
        }
    }
    if transformer_checkpoint_every.is_some() && transformer_checkpoint.is_none() {
        return Err("--transformer-checkpoint-every requires --transformer-checkpoint".into());
    }
    if transformer_checkpoint.is_some() && !compare {
        return Err("--transformer-checkpoint requires a Transformer run".into());
    }
    if generation_only && (reference_from.is_none() || transformer_resume.is_none()
        || compare_prompts.is_none() || transformer_checkpoint.is_some())
    {
        return Err("--generation-only requires saved NERVA and Transformer models, prompts, and no checkpoint output".into());
    }
    if paired_boundary_swaps && paired_needle_recall {
        return Err("choose one paired context probe".into());
    }
    if needle_validation_only && !paired_needle_recall {
        return Err("--needle-validation-only requires a paired needle probe".into());
    }
    let needle_readout_override = needle_memory_mix.is_some()
        || needle_gate_bias_shift.is_some()
        || needle_empty_memory
        || needle_retention.is_some()
        || needle_additive_writes;
    if needle_readout_override
        && (!paired_needle_recall || !matches!(reference_readout, EvaluationReadout::Archived))
    {
        return Err("needle readout overrides require a paired needle probe with an archived readout".into());
    }
    if needle_empty_memory && (needle_gate_bias_shift.is_some() || needle_single_write) {
        return Err("empty-memory control cannot be combined with a gate shift or single-write control".into());
    }
    if needle_mask_filler && (!paired_needle_recall || needle_single_write || needle_empty_memory
        || !matches!(reference_readout, EvaluationReadout::Archived))
    {
        return Err("filler masking requires an active archive without other write masks".into());
    }
    if needle_aligned_query && !needle_single_write {
        return Err("--needle-aligned-query requires a single-write needle probe".into());
    }
    if paired_evaluation_only && (reference_from.is_none() || transformer_resume.is_none()
        || transformer_checkpoint.is_some() || generation_only)
    {
        return Err("--paired-evaluation-only requires both saved models and no checkpoint output".into());
    }
    if !matches!(reference_readout, EvaluationReadout::Plain) && !generation_only && !paired_needle_recall {
        return Err("--reference-readout requires --generation-only or --paired-needle-recall".into());
    }
    if comparison_sample_seed.is_some() && compare_prompts.is_none() {
        return Err("--compare-sample-seed requires --compare-prompts".into());
    }
    if let Some(penalty) = comparison_repetition_penalty
        && (comparison_sample_seed.is_none() || !penalty.is_finite() || penalty < 1.0)
    {
        return Err("--compare-repetition-penalty requires a sampling seed and a finite value at least one".into());
    }
    if (comparison_temperature.is_some() || comparison_top_p.is_some())
        && comparison_sample_seed.is_none()
    {
        return Err("--compare-temperature and --compare-top-p require --compare-sample-seed".into());
    }
    let comparison_sampling = comparison_sample_seed.map(|seed| (seed, SamplingOptions {
        temperature: comparison_temperature.unwrap_or(0.8),
        top_p: comparison_top_p.unwrap_or(1.0),
        repetition_penalty: comparison_repetition_penalty.unwrap_or(1.0),
        repetition_window: if comparison_repetition_penalty.is_some() { 24 } else { 0 },
    }));
    if let Some((_, options)) = comparison_sampling {
        options.validate()?;
    }
    if compare_prompts.is_some() && !compare {
        return Err("--compare-prompts requires a Transformer run".into());
    }
    if transformer_feed_forward.is_some() && !compare {
        return Err("--transformer-feed-forward requires a Transformer run".into());
    }
    if transformer_schedule.is_some() && !compare {
        return Err("--transformer-schedule requires a Transformer run".into());
    }
    if transformer_cuda_device.is_some() && !compare {
        return Err("--transformer-cuda-device requires a Transformer run".into());
    }
    #[cfg(not(feature = "cuda"))]
    if transformer_cuda_device.is_some() {
        return Err("--transformer-cuda-device requires the cuda feature".into());
    }
    if let Some(decay) = transformer_weight_decay
        && (!compare || !decay.is_finite() || decay < 0.0)
    {
        return Err("--transformer-weight-decay requires a Transformer run and a finite nonnegative value".into());
    }
    let transformer_weight_decay = transformer_weight_decay.unwrap_or(0.0);
    let transformer_feed_forward = transformer_feed_forward.unwrap_or_default();
    if let Some(rate) = transformer_rate
        && (!compare || !rate.is_finite() || rate <= 0.0)
    {
        return Err("--transformer-lr requires a Transformer run and a finite positive rate".into());
    }
    if resume_from.is_some() && (reference_from.is_some() || train_memory) {
        return Err("--resume-from uses the archive's model configuration and trains NERVA".into());
    }
    if head_reference_width.is_some() && (resume_from.is_some() || reference_from.is_some()) {
        return Err("--head-init-reference-width applies only to a new NERVA model".into());
    }
    if slow_state.is_some() && (reference_from.is_some() || compare) {
        return Err("--slow-state applies to standalone NERVA training".into());
    }
    if slow_retentions.is_some() && slow_state.is_none() {
        return Err("--slow-retentions requires --slow-state".into());
    }
    if train_memory && reference_from.is_some() {
        return Err("--train-memory applies only when training a new NERVA model".into());
    }
    if prefix_ablation.is_some() && (resume_from.is_none() || compare) {
        return Err("--prefix-ablation requires --resume-from and runs without a Transformer".into());
    }
    if bptt_window.is_some() && (prefix_ablation.is_some() || compare) {
        return Err("--bptt-window requires standalone NERVA training without prefix ablation".into());
    }
    if replay_segment.is_some()
        && (reference_from.is_some()
            || prefix_ablation.is_some()
            || bptt_window.is_some()
            || reset_training_every.is_some())
    {
        return Err("--replay-segment requires full NERVA sequence training".into());
    }
    if reset_training_every.is_some() && (compare || prefix_ablation.is_some() || bptt_window.is_some()) {
        return Err("--reset-training-every requires standalone NERVA training without prefix ablation or --bptt-window".into());
    }
    if reset_training_every.is_some_and(|window| window.get() > training_context) {
        return Err("--reset-training-every cannot exceed the training context".into());
    }
    if keep_validation_checkpoints && best_validation_every.is_none() {
        return Err("--keep-validation-checkpoints requires --best-validation-every".into());
    }
    if best_validation_every.is_some() && reference_from.is_some() {
        return Err("--best-validation-every requires NERVA training".into());
    }
    #[cfg(not(feature = "cuda"))]
    if cuda_device.is_some() {
        return Err("--cuda-device requires the cuda feature".into());
    }
    if prediction_budget == 0 || training_context == 0 || !prediction_budget.is_multiple_of(training_context) {
        return Err("training context must be a positive divisor of predictions per update".into());
    }
    let batch_size = prediction_budget / training_context;
    let test_offset = 2 + training_paths.len();
    let mut paths_seen = BTreeSet::new();
    let mut documents = Vec::new();
    for path in [validation.as_str(), test.as_str()]
        .into_iter()
        .chain(training_paths)
        .chain(extra_tests.iter().copied())
    {
        let path = fs::canonicalize(path)?;
        if !paths_seen.insert(path.clone()) {
            return Err("provide distinct corpus files".into());
        }
        let text = normalize(&fs::read_to_string(path)?);
        if text.len() <= CONTEXT || documents.contains(&text) {
            return Err(
                "corpus splits must contain distinct text and at least one full context".into(),
            );
        }
        documents.push(text);
    }
    let training_documents = &documents[2..test_offset];
    let resume = resume_from.map(load_training_file).transpose()?;
    let reference_model = reference_from.map(|path| reference_readout.load(path)).transpose()?;
    let base = Tokenizer::from_text(ALPHABET);
    if bpe_merges > 0 && vocabulary_target.is_some() {
        return Err("select either --bpe-merges or --vocab-size".into());
    }
    if tokenizer_from.is_some() && (vocabulary_target.is_none() || resume.is_some()) {
        return Err("--tokenizer-from requires --vocab-size and a new training run".into());
    }
    let tokenizer = if let Some(target) = vocabulary_target {
        let merges = target.checked_sub(base.vocab_size())
            .ok_or("vocabulary target is smaller than the base alphabet")?;
        let tokenizer = if let Some((_, vocabulary)) = &resume {
            vocabulary.clone()
        } else if let Some(path) = tokenizer_from {
            let (_, vocabulary) = load_exported_model(path)?;
            vocabulary
        } else if let Some((_, vocabulary, _)) = &reference_model {
            vocabulary.clone()
        } else {
            Tokenizer::train_bpe(ALPHABET, training_documents, merges)?
        };
        if tokenizer.vocab_size() != target {
            return Err("the corpus or checkpoint did not yield the requested vocabulary size".into());
        }
        tokenizer
    } else if bpe_merges == 0 {
        base
    } else {
        Tokenizer::train_bpe(ALPHABET, training_documents, bpe_merges)?
    };
    let eval_context = evaluation_context.unwrap_or(NonZeroUsize::new(CONTEXT).unwrap());
    let generation_prompts = compare_prompts.as_deref().map(|source| -> TokenResult<_> {
        let prompts = source.lines().map(|prompt| {
            let tokens = tokenizer.encode(prompt)?;
            if tokens.is_empty() || tokens.len().saturating_add(COMPARISON_CONTINUATION) > eval_context.get() {
                return Err("comparison prompt and continuation must fit in the evaluation context".into());
            }
            Ok((prompt, tokens))
        }).collect::<TokenResult<Vec<_>>>()?;
        if prompts.is_empty() {
            return Err("comparison needs at least one prompt".into());
        }
        Ok(prompts)
    }).transpose()?;
    let validation_tokens = tokenizer.encode(&documents[0])?;
    let test_tokens = tokenizer.encode(&documents[1])?;
    if validation_tokens.len() <= eval_context.get() || test_tokens.len() <= eval_context.get() {
        return Err("validation and primary test documents need more tokens than the evaluation context".into());
    }
    let preview_windows = |tokens: &[usize]| -> Vec<Vec<usize>> {
        if let Some(context) = evaluation_context {
            windows_with_context(tokens, context).take(16).map(<[_]>::to_vec).collect()
        } else {
            evaluation_windows(tokens).map(|w| w.to_vec()).collect()
        }
    };
    let validation_windows = preview_windows(&validation_tokens);
    let test_windows = preview_windows(&test_tokens);
    let train_tokens = training_documents
        .iter()
        .map(|text| tokenizer.encode(text))
        .collect::<TokenResult<Vec<_>>>()?;
    let prefix = prefix_ablation.map_or(0, |_| training_context);
    let sampled_context = training_context + prefix;
    let supervision_start = prefix_ablation.map_or(0, |arm| arm.retained_prefix(prefix));
    let discarded_prefix = prefix - supervision_start;
    let training_token_count: usize = train_tokens.iter().map(Vec::len).sum();
    if train_tokens
        .iter()
        .any(|tokens| tokens.len() <= sampled_context)
    {
        return Err("each training document needs more tokens than the sampled window context".into());
    }
    let training_windows = training_token_count - sampled_context * train_tokens.len();
    println!(
        "training_context={training_context} batch_size={batch_size} predictions_per_update={prediction_budget}"
    );
    if evaluation_context.is_some() {
        println!("evaluation_context={eval_context}");
    }
    if let Some(window) = bptt_window {
        println!("bptt_window={window}");
    }
    if let Some(segment) = replay_segment {
        println!("replay_segment={segment}");
    }
    if let Some(window) = reset_training_every {
        println!("training_state_reset_every={window}");
    }
    if let Some(arm) = prefix_ablation {
        println!("prefix_ablation={arm:?} sampled_context={sampled_context} prefix_tokens={prefix}");
    }
    let output = PathBuf::from(output);
    if reference_from.is_none() {
        fs::create_dir(&output)?;
    }

    let size = ModelSize {
        neurons: neurons.unwrap_or(3072),
        layers: 4,
        degree: 24,
        steps: 2,
        context_length: training_context as u64,
        vocabulary_size: tokenizer.vocab_size() as u64,
    };
    let mut completed_updates = 0;
    let mut inference_readout = DeclarativeReadout::Backbone;
    let mut model = if let Some((model, loaded_tokenizer)) = resume {
        if tokenizer != loaded_tokenizer {
            return Err("training archive must use the pilot tokenizer".into());
        }
        let config = model.config();
        if seed.is_some_and(|seed| seed != config.seed)
            || backbone_rate.is_some_and(|rate| rate != config.backbone_learning_rate)
            || head_rate.is_some_and(|rate| rate != config.head_learning_rate)
        {
            return Err("seed and learning rates must match the training archive".into());
        }
        seed = Some(config.seed);
        completed_updates = usize::try_from(model.training_checkpoint()?.backbone_updates())?;
        if completed_updates >= updates.get() {
            return Err("target updates must exceed the archive's completed updates".into());
        }
        println!("resumed_after_update={completed_updates}");
        model
    } else if let Some((model, loaded_tokenizer, readout)) = reference_model {
        if tokenizer != loaded_tokenizer {
            return Err("reference archive must use the pilot vocabulary".into());
        }
        inference_readout = readout;
        model
    } else {
        let seed = seed.unwrap_or(17);
        let defaults = TokenConfig::default();
        let backbone_rate = backbone_rate.unwrap_or(defaults.backbone_learning_rate);
        let head_rate = head_rate.unwrap_or(defaults.head_learning_rate);
        if let Some(width) = head_reference_width {
            println!("head_init_reference_width={width}");
            TokenModel::from_size_with_width_scaled_head(size, seed, backbone_rate, head_rate, width)?
                .into_model()
        } else {
            TokenModel::from_size_with_learning_rates(size, seed, backbone_rate, head_rate)?
                .into_model()
        }
    };
    if neurons.is_some_and(|count| count != model.execution().neuron_ids().len() as u64) {
        return Err("neuron count does not match the loaded model".into());
    }
    if let Some(slow) = slow_state {
        model.use_backbone_slow_state(slow)?;
        println!("slow_state_retention={} input_gain={} coupling={}",
                 slow.retention, slow.input_gain, slow.coupling);
        if let Some(retentions) = slow_retentions {
            let offsets: Vec<_> = retentions.iter().map(|retention| retention - slow.retention).collect();
            let groups = nerva_token::SlowRetentionGroup::interleaved(
                model.execution().neuron_ids(), &offsets,
            )?;
            model.use_slow_retention_groups(groups)?;
            println!("slow_retention_group_initial={retentions:?}");
        }
    }

    #[cfg(feature = "cuda")]
    if let Some(device) = cuda_device {
        model.use_cuda(device)?;
        println!("backend=cuda device={device}");
    }
    if train_memory {
        let offsets = model
            .execution()
            .neuron_ids()
            .iter()
            .map(|&id| (id, 0.0))
            .collect();
        model.use_trainable_memory_offsets(offsets)?;
    }
    let memory_parameters = model.execution().continuous_memory_offsets().len();
    if memory_parameters > 0 {
        println!("trainable_memory_offsets={memory_parameters}");
    }
    let config = model.config();
    println!(
        "backbone_lr={} head_lr={}",
        config.backbone_learning_rate, config.head_learning_rate
    );
    let coefficients = model.execution().edges().len()
        + memory_parameters
        + tokenizer.vocab_size() * (config.embedding_dim + config.readout_width + 1);
    println!(
        "synapses_embedding_head={} train_chars={} validation_chars={} test_chars={}",
        coefficients - memory_parameters,
        training_documents.iter().map(String::len).sum::<usize>(),
        documents[0].len(),
        documents[1].len()
    );
    if bpe_merges > 0 || vocabulary_target.is_some() {
        println!(
            "vocab={} train_tokens={training_token_count} validation_tokens={} test_tokens={} loss_units=nats_per_token",
            tokenizer.vocab_size(),
            validation_tokens.len(),
            test_tokens.len()
        );
    }
    if reference_from.is_none() {
        println!(
            "validation_before={:.6}",
            evaluation(&mut model, &validation_windows)?
        );
    }
    let mut best_validation = best_validation_every.map(|every| BestValidation {
        #[cfg(feature = "cuda")]
        cuda_device,
        every,
        keep_all: keep_validation_checkpoints,
        windows: windows_with_context(&validation_tokens, eval_context)
            .map(<[_]>::to_vec)
            .collect(),
        best: None,
    });
    if let Some(selection) = &mut best_validation {
        selection.observe(&mut model, &tokenizer, &output, completed_updates)?;
    }
    let vocabulary = tokenizer.vocab_size();
    let seed = seed.unwrap_or(17);
    let maximum_width = match transformer_feed_forward {
        FeedForward::Relu => 1024,
        FeedForward::SwiGlu => 4096,
    };
    let width = if vocabulary_target.is_some() {
        (2..=maximum_width).step_by(2)
            .take_while(|&width| {
                let hidden = 8 * width / transformer_feed_forward.projections();
                Transformer::parameters_for(width, hidden, vocabulary, transformer_feed_forward) <= coefficients
            })
            .last()
            .unwrap_or(2)
    } else {
        128
    };
    let fixed = Transformer::parameters(width, 0, vocabulary);
    let hidden_stride = transformer_feed_forward.projections() * width;
    let hidden = ((coefficients.saturating_sub(fixed) + hidden_stride / 2) / hidden_stride).max(1);
    let reference_identity = (transformer_resume.is_some() || transformer_checkpoint.is_some())
        .then(|| {
            transformer_checkpoint::Identity::new(
                seed,
                [width, hidden, vocabulary],
                sampled_context,
                batch_size,
                &tokenizer,
                &train_tokens,
                transformer_feed_forward,
            ).map(|identity| identity.scheduled(transformer_schedule))
        })
        .transpose()?;
    let mut reference = compare
        .then(|| {
            if let Some(path) = &transformer_resume {
                let identity = reference_identity
                    .as_ref()
                    .ok_or("missing Transformer training identity")?;
                identity.load(path, transformer_rate.unwrap_or(0.003), transformer_weight_decay)
            } else if transformer_feed_forward == FeedForward::SwiGlu {
                Transformer::with_feed_forward(
                    width, hidden, vocabulary, seed, transformer_rate.unwrap_or(0.003), transformer_feed_forward,
                )
            } else if let Some(rate) = transformer_rate {
                Transformer::with_learning_rate(width, hidden, vocabulary, seed, rate)
            } else {
                Transformer::new(width, hidden, vocabulary, seed)
            }
        })
        .transpose()?;
    if transformer_resume.is_none()
        && let Some(transformer) = &mut reference
    {
        transformer.set_initial_weight_decay(transformer_weight_decay)?;
    }
    #[cfg(feature = "cuda")]
    if let Some(ordinal) = transformer_cuda_device
        && let Some(transformer) = &mut reference
    {
        transformer.use_cuda(ordinal)?;
        println!("transformer_cuda_linear_device={ordinal}");
    }
    let reference_updates = reference
        .as_ref()
        .map(|model| usize::try_from(model.checkpoint_parts().1.steps()))
        .transpose()?
        .unwrap_or(0);
    if paired_evaluation_only && reference_updates != updates.get() {
        return Err("--paired-evaluation-only requires the archived Transformer update count".into());
    }
    if transformer_resume.is_some() {
        if reference_updates > updates.get() {
            return Err(
                "target updates cannot be lower than the Transformer checkpoint's completed updates"
                    .into(),
            );
        }
        println!("transformer_resumed_after_update={reference_updates}");
    }
    if let Some(transformer) = &reference {
        println!("transformer_lr={}", transformer_rate.unwrap_or(0.003));
        println!("transformer_feed_forward={transformer_feed_forward:?}");
        println!("transformer_weight_decay={transformer_weight_decay}");
        if let Some(schedule) = transformer_schedule {
            println!("transformer_schedule={schedule:?}");
        }
        println!(
            "seed={seed} transformer_parameters={} transformer_width={width} transformer_ff={hidden}",
            Transformer::parameters_for(width, hidden, vocabulary, transformer_feed_forward)
        );
        if paired_needle_recall {
            if needle_readout_override {
                match &mut inference_readout {
                    DeclarativeReadout::AddressedAssociative(readout)
                    | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => {
                        if needle_additive_writes {
                            readout.options.write_rule = nerva_token::AssociativeWriteRule::Additive;
                        }
                        if let Some(retention) = needle_retention {
                            readout.options.retention = retention;
                        }
                        if let Some(mix) = needle_memory_mix {
                            readout.options.mix = mix;
                        }
                        if let Some(shift) = needle_gate_bias_shift {
                            let gate = readout.gate.as_mut().ok_or("gate bias shift requires an archived write gate")?;
                            gate.bias += shift;
                            if !gate.bias.is_finite() {
                                return Err("shifted gate bias must be finite".into());
                            }
                        }
                        if needle_empty_memory {
                            let gate = readout.gate.as_mut().ok_or("empty-memory control requires an archived write gate")?;
                            gate.weights.fill(0.0);
                            // Sigmoid at this bias rounds to an exact zero write.
                            gate.bias = -1000.0;
                        }
                    }
                    _ => return Err("needle readout overrides require an addressed associative readout".into()),
                }
            }
            let control = if needle_single_write {
                needle_recall::WriteControl::SingleWrite { aligned_query: needle_aligned_query }
            } else if needle_mask_filler {
                needle_recall::WriteControl::MaskFiller
            } else {
                needle_recall::WriteControl::Unrestricted
            };
            if needle_validation_only {
                return needle_recall::run(
                    &mut model, transformer, &tokenizer, eval_context, &inference_readout,
                    control, [(validation.as_str(), &documents[0])],
                );
            }
            let texts = std::iter::once(&documents[1]).chain(&documents[test_offset..]);
            let paths = std::iter::once(test.as_str()).chain(extra_tests.iter().copied());
            return needle_recall::run(
                &mut model, transformer, &tokenizer, eval_context, &inference_readout,
                control, paths.zip(texts),
            );
        }
        if paired_boundary_swaps {
            let texts = std::iter::once(&documents[1]).chain(&documents[test_offset..]);
            let paths = std::iter::once(test.as_str()).chain(extra_tests.iter().copied());
            return score_paired_boundary_swaps(&mut model, transformer, &tokenizer, eval_context, paths.zip(texts));
        }
        if generation_only {
            if reference_updates != updates.get() {
                return Err("--generation-only requires the archived Transformer update count".into());
            }
            return print_comparison(
                &mut model, transformer, generation_prompts.ok_or("missing comparison prompts")?,
                &tokenizer, eval_context.get(), comparison_sampling, &inference_readout,
            );
        }
        println!(
            "transformer_validation_before={:.6}",
            transformer.evaluate(&validation_windows)?.0
        );
    }
    let workers = NonZeroUsize::new(batch_size).unwrap();
    let mut rng = SplitMix64::new(29);
    let mut nerva_time = std::time::Duration::ZERO;
    let mut transformer_time = std::time::Duration::ZERO;
    let previous_updates = match (reference_from.is_some(), reference.is_some()) {
        (true, _) => reference_updates,
        (false, true) => completed_updates.min(reference_updates),
        (false, false) => completed_updates,
    };
    for _ in 0..previous_updates {
        for _ in 0..batch_size {
            rng.next_u64();
        }
    }
    let first_update = previous_updates + 1;
    for update in first_update..=updates.get() {
        let batch: Vec<_> = (0..batch_size)
            .map(|_| {
                let position = (rng.next_u64() % training_windows as u64) as usize;
                let window = training_window(&train_tokens, sampled_context, position)
                    .expect("sampled training index in range");
                window[discarded_prefix..].to_vec()
            })
            .collect();
        if reference_from.is_none() && update > completed_updates {
            let start = Instant::now();
            let report = match (prefix_ablation, bptt_window, reset_training_every, replay_segment) {
                (Some(_), _, _, _) => model.train_batch_supervised_suffix(&batch, supervision_start)?,
                (None, Some(window), _, _) => {
                    model.train_batch_truncated(&batch, window, Some(workers), None, None)?
                }
                (None, None, Some(window), _) => {
                    let reset_batch: Vec<_> = batch
                        .iter()
                        .flat_map(|sequence| windows_with_context(sequence, window))
                        .map(<[_]>::to_vec)
                        .collect();
                    model.train_batch_through_sequence_parallel(&reset_batch, workers, None, None)?
                }
                (None, None, None, Some(segment)) => {
                    model.train_batch_checkpointed(&batch, segment, None, None)?
                }
                (None, None, None, None) => {
                    model.train_batch_through_sequence_parallel(&batch, workers, None, None)?
                }
            };
            nerva_time += start.elapsed();
            if report.tokens != prediction_budget {
                return Err("training scored a different number of targets than planned".into());
            }
            if update == completed_updates + 1 || update % 8 == 0 || update == updates.get() {
                println!("update={update} train_loss={:.6}", report.loss);
            }
            if let Some(selection) = &mut best_validation
                && (update.is_multiple_of(selection.every.get()) || update == updates.get())
            {
                selection.observe(&mut model, &tokenizer, &output, update)?;
            }
        }
        if update > reference_updates
            && let Some(transformer) = &mut reference
        {
            let start = Instant::now();
            if let Some(schedule) = transformer_schedule {
                transformer.set_learning_rate(schedule.rate(transformer_rate.unwrap_or(0.003), update as u64));
            }
            let loss = transformer.train(&batch)?;
            transformer_time += start.elapsed();
            if reference_from.is_some()
                && (update == reference_updates + 1 || update % 128 == 0 || update == updates.get())
            {
                println!("transformer_update={update} train_loss={loss:.6}");
            }
            if update < updates.get()
                && transformer_checkpoint_every.is_some_and(|every| update.is_multiple_of(every.get()))
                && let (Some(identity), Some(path)) = (&reference_identity, &transformer_checkpoint)
            {
                let mut numbered = path.as_os_str().to_os_string();
                numbered.push(format!(".update-{update}"));
                let numbered = PathBuf::from(numbered);
                identity.save(transformer, &numbered)?;
                println!("transformer_checkpoint_update={update} path={numbered:?}");
            }
        }
        if reference_from.is_none()
            && reference.is_some()
            && (update == updates.get()
                || update.is_multiple_of(256)
                || best_validation_every.is_some_and(|every| update.is_multiple_of(every.get()))
                || transformer_checkpoint_every.is_some_and(|every| update.is_multiple_of(every.get())))
        {
            let nerva_predictions = update.saturating_sub(completed_updates) as u128 * prediction_budget as u128;
            let transformer_predictions = update.saturating_sub(reference_updates) as u128 * prediction_budget as u128;
            println!(
                "paired_update_budget={update} nerva_start={completed_updates} transformer_start={reference_updates} \
                 nerva_predictions={nerva_predictions} transformer_predictions={transformer_predictions} \
                 nerva_milliseconds={} transformer_milliseconds={}",
                nerva_time.as_millis(), transformer_time.as_millis(),
            );
        }
        if reference_from.is_none()
            && update > completed_updates
            && update % 256 == 0
            && let Some(transformer) = &reference
        {
            println!(
                "validation_update={update} nerva={:.6} transformer={:.6}",
                evaluation(&mut model, &validation_windows)?,
                transformer.evaluate(&validation_windows)?.0
            );
        }
    }
    if let Some(path) = &transformer_checkpoint {
        let identity = reference_identity
            .as_ref()
            .ok_or("missing Transformer training identity")?;
        identity.save(reference.as_ref().ok_or("missing Transformer model")?, path)?;
        println!("transformer_checkpoint={path:?}");
    }
    if let Some((update, loss)) = best_validation.and_then(|selection| selection.best) {
        println!("best_validation_update={update} loss={loss:.9}");
    }
    if train_memory {
        let offsets = model.execution().continuous_memory_offsets();
        let changed = offsets.values().filter(|&&value| value != 0.0).count();
        let maximum = offsets.values().map(|value| value.abs()).fold(0.0, f32::max);
        println!("memory_offsets_changed={changed} memory_offset_max_abs={maximum:.9}");
    }
    println!("train_seconds={:.3}", nerva_time.as_secs_f64());
    if !model.slow_retention_groups().is_empty() {
        let base = model.execution().continuous_params()
            .and_then(|params| params.slow)
            .ok_or("grouped slow state requires continuous dynamics")?
            .retention;
        let final_retentions: Vec<_> = model.slow_retention_groups().iter()
            .map(|group| base + group.offset)
            .collect();
        println!("slow_retention_group_final={final_retentions:?}");
    }
    println!(
        "validation_after={:.6}",
        evaluation(&mut model, &validation_windows)?
    );
    let test_loss = evaluation(&mut model, &test_windows)?;
    println!("test_after={test_loss:.6}");
    println!(
        "test_bigram={:.6}",
        bigram_loss_for_pairs(&train_tokens, test_windows.iter().flat_map(|w| w.windows(2)), vocabulary)
    );

    let transformer_test_loss = if let Some(transformer) = &reference {
        println!(
            "transformer_train_seconds={:.3}",
            transformer_time.as_secs_f64()
        );
        println!(
            "transformer_validation_after={:.6}",
            transformer.evaluate(&validation_windows)?.0
        );
        let loss = transformer.evaluate(&test_windows)?.0;
        println!("transformer_test_after={loss:.6}");
        Some(loss)
    } else {
        None
    };

    if reference_from.is_some() || !extra_tests.is_empty() {
        for (index, (path, text)) in [test.as_str()]
            .into_iter()
            .chain(extra_tests)
            .zip(std::iter::once(&documents[1]).chain(&documents[test_offset..]))
            .enumerate()
        {
            let tokens = tokenizer.encode(text)?;
            let windows: Vec<_> = windows_with_context(&tokens, eval_context)
                .map(<[_]>::to_vec)
                .collect();
            let reuse_preview = index == 0 && windows == test_windows;
            let (count, nerva_loss) = if reuse_preview {
                (tokens.len() - 1, test_loss)
            } else {
                let (count, _, loss) =
                    score_windows(&mut model, &windows, &DeclarativeReadout::Backbone)?;
                (count, loss)
            };
            let bigram = bigram_loss_for_pairs(&train_tokens, tokens.windows(2), vocabulary);
            let result = format!("full_document={path:?} predictions={count} nerva={nerva_loss:.9}");
            if let Some(transformer) = &reference {
                let transformer_loss = match transformer_test_loss {
                    Some(loss) if reuse_preview => loss,
                    _ => transformer.evaluate_with_tail(&windows, 0)?.0,
                };
                println!("{result} transformer={transformer_loss:.9} bigram={bigram:.9}");
            } else {
                println!("{result} bigram={bigram:.9}");
            }
        }
    }
    if let Some((prompts, transformer)) = generation_prompts.zip(reference.as_ref()) {
        print_comparison(&mut model, transformer, prompts, &tokenizer,
                         eval_context.get(), comparison_sampling, &inference_readout)?;
    }
    if reference_from.is_some() {
        return Ok(());
    }

    save_training_file(&model, &tokenizer, output.join("training.nt"))?;
    let archive = output.join("model.nt");
    export_model(&model, &tokenizer, &archive)?;
    let (mut inference, vocabulary) = load_exported_model(&archive)?;
    #[cfg(feature = "cuda")]
    if let Some(device) = cuda_device {
        inference.use_cuda(device)?;
    }
    if vocabulary != tokenizer || evaluation(&mut inference, &test_windows)? != test_loss {
        return Err("loaded model changed tokenizer or test loss".into());
    }
    if !preview {
        return Ok(());
    }
    for prompt in [0, CONTEXT] {
        let end = (prompt + 12).min(test_tokens.len());
        let Some(prompt_tokens) = test_tokens
            .get(prompt..end)
            .filter(|tokens| !tokens.is_empty())
        else {
            continue;
        };
        if let Some(transformer) = &reference {
            let nerva = inference.greedy_declarative(prompt_tokens, 64, None)?;
            let baseline = transformer.greedy(prompt_tokens, 64, eval_context.get())?;
            println!(
                "greedy_prompt={:?} nerva={:?} transformer={:?}",
                vocabulary.decode(prompt_tokens)?,
                vocabulary.decode(&nerva[prompt_tokens.len()..])?,
                vocabulary.decode(&baseline[prompt_tokens.len()..])?
            );
        }
        let generated = sample(&mut inference, prompt_tokens, 64, 0.8)?;
        println!(
            "prompt={:?} continuation={:?}",
            vocabulary.decode(prompt_tokens)?,
            vocabulary.decode(&generated[prompt_tokens.len()..])?
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_stays_inside_the_fixed_vocabulary() {
        let text = normalize("NERVA\nCells — state 2! ä");
        assert_eq!(text, "nerva cells state 2!");
        assert!(Tokenizer::from_text(ALPHABET).encode(&text).is_ok());
    }

    #[test]
    fn training_windows_never_cross_documents() {
        let documents = vec![vec![0; CONTEXT + 2], vec![1; CONTEXT + 1]];
        assert_eq!(
            training_window(&documents, CONTEXT, 1),
            Some(&[0; CONTEXT + 1][..])
        );
        assert_eq!(
            training_window(&documents, CONTEXT, 2),
            Some(&[1; CONTEXT + 1][..])
        );
        assert!(training_window(&documents, CONTEXT, 3).is_none());
    }

    #[test]
    fn prefix_ablation_scores_the_same_target_transitions() {
        let documents = vec![(0..2 * CONTEXT + 2).collect::<Vec<_>>()];
        let window = training_window(&documents, 2 * CONTEXT, 1).unwrap();
        let warm = PrefixAblation::Warm.retained_prefix(CONTEXT);
        let cold = PrefixAblation::Cold.retained_prefix(CONTEXT);
        assert_eq!(warm, CONTEXT);
        assert_eq!(cold, 0);
        let warm_pairs = window.windows(2).skip(warm).collect::<Vec<_>>();
        let cold_pairs = window[CONTEXT - cold..].windows(2).collect::<Vec<_>>();
        assert_eq!(warm_pairs.len(), CONTEXT);
        assert_eq!(warm_pairs, cold_pairs);
    }

    #[test]
    fn best_validation_publishes_a_checkpoint_pair_and_retains_the_earliest_tie() -> TokenResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "nerva-train-text-validation-test-{}",
            std::process::id()
        ));
        fs::create_dir(&directory)?;
        let result: TokenResult<()> = (|| {
            let tokenizer = Tokenizer::from_text("abc ");
            let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
            model.use_continuous_backbone(nerva::core::continuous::ContinuousParams::default())?;
            let tokens = tokenizer.encode(&"abc ".repeat(8))?;
            let mut selected = BestValidation {
                #[cfg(feature = "cuda")]
                cuda_device: None,
                every: NonZeroUsize::MIN,
                keep_all: false,
                windows: full_evaluation_windows(&tokens).map(<[_]>::to_vec).collect(),
                best: None,
            };
            selected.observe(&mut model, &tokenizer, &directory, 0)?;
            selected.observe(&mut model, &tokenizer, &directory, 1)?;
            assert_eq!(selected.best.unwrap().0, 0);
            let archived = directory.join("validation-0");
            let (restored, vocabulary) = load_training_file(archived.join("training.nt"))?;
            assert_eq!(restored.training_checkpoint()?.backbone_updates(), 0);
            assert_eq!(vocabulary, tokenizer);
            assert!(archived.join("model.nt").is_file());
            assert!(!directory.join("validation-1").exists());
            selected.keep_all = true;
            selected.observe(&mut model, &tokenizer, &directory, 2)?;
            assert_eq!(selected.best.unwrap().0, 0);
            let retained = directory.join("validation-2");
            let (_, vocabulary) = load_training_file(retained.join("training.nt"))?;
            assert_eq!(vocabulary, tokenizer);
            assert!(retained.join("model.nt").is_file());
            assert!(!directory.join(".validation-0.pending").exists());
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(directory);
        result?;
        cleanup?;
        Ok(())
    }

    #[test]
    fn paired_training_accepts_exact_segment_replay_and_updates_both_models() -> TokenResult<()> {
        let directory = std::env::temp_dir().join(format!(
            "nerva-train-text-replay-test-{}",
            std::process::id()
        ));
        fs::create_dir(&directory)?;
        let result: TokenResult<()> = (|| {
            let documents = [
                directory.join("train"),
                directory.join("validation"),
                directory.join("test"),
            ];
            for (file, text) in documents.iter().zip([
                "the bird waits near the river. the mouse walks to its nest. ",
                "the bird watched as the mouse walked past the river. ",
                "the mouse watched the bird wait beside the nest. ",
            ]) {
                fs::write(file, text.repeat(8))?;
            }
            for variant in ["retained", "replay"] {
                let mut args: Vec<_> = documents.iter()
                    .map(|path| path.to_string_lossy().into_owned()).collect();
                args.push(directory.join(variant).to_string_lossy().into_owned());
                args.extend([
                    "2", "--seed=17", "--neurons=32", "--train-context=12", "--eval-context=12",
                    "--predictions-per-update=24", "--transformer", "--transformer-feed-forward=swiglu",
                    "--transformer-schedule=1,2", "--no-preview",
                ].map(str::to_owned));
                let reference = directory.join(format!("{variant}.nt"));
                args.push(format!("--transformer-checkpoint={}", reference.display()));
                if variant == "replay" {
                    args.push("--replay-segment=5".to_owned());
                }
                run(args)?;
            }
            assert_eq!(
                fs::read(directory.join("retained.nt"))?,
                fs::read(directory.join("replay.nt"))?
            );
            let (mut retained, vocabulary) = load_training_file(directory.join("retained/training.nt"))?;
            let (mut replay, replay_vocabulary) = load_training_file(directory.join("replay/training.nt"))?;
            assert_eq!(vocabulary, replay_vocabulary);
            assert_eq!(retained.training_checkpoint()?.backbone_updates(), 2);
            assert_eq!(replay.training_checkpoint()?.backbone_updates(), 2);
            for token in vocabulary.encode("the bird watches the river")? {
                let retained = retained.forward(token)?.logits;
                let replay = replay.forward(token)?.logits;
                assert!(retained.iter().zip(replay).all(|(&a, b)| (a - b).abs() <= 2e-6));
            }
            Ok(())
        })();
        let cleanup = fs::remove_dir_all(directory);
        result?;
        cleanup?;
        Ok(())
    }

    #[test]
    fn warm_boundary_windows_preserve_cold_targets_and_short_tail() {
        let tokens: Vec<_> = (0..10).collect();
        let context = NonZeroUsize::new(4).unwrap();
        let targets = NonZeroUsize::new(2).unwrap();
        let cold = boundary_windows(&tokens, context, targets, 0, context.get());
        let warm = boundary_windows(&tokens, context, targets, context.get(), context.get());
        assert_eq!(cold, [vec![4, 5, 6], vec![8, 9]]);
        assert_eq!(warm, [vec![0, 1, 2, 3, 4, 5, 6], vec![4, 5, 6, 7, 8, 9]]);
        for (cold, warm) in cold.iter().zip(warm) {
            assert_eq!(cold, &warm[context.get()..]);
        }
    }

    #[test]
    fn swapping_boundary_prefixes_preserves_the_recent_input_and_targets() {
        let mut windows = vec![vec![1, 2, 3, 4, 5, 6], vec![7, 8, 9, 10, 11, 12]];
        swap_boundary_prefixes(&mut windows, 3, NonZeroUsize::new(2).unwrap());
        assert_eq!(windows, [vec![7, 8, 3, 4, 5, 6], vec![1, 2, 9, 10, 11, 12]]);
    }

    #[test]
    fn longer_boundary_histories_keep_the_same_aligned_target_positions() {
        let tokens: Vec<_> = (0..15).collect();
        let context = NonZeroUsize::new(4).unwrap();
        let targets = NonZeroUsize::new(2).unwrap();
        let longest = 7;
        let positions: Vec<_> = boundary_targets(tokens.len(), context, longest).collect();
        assert_eq!(positions, [9, 13]);
        for history in [0, 4, longest] {
            let windows = boundary_windows(&tokens, context, targets, history, longest);
            let suffixes: Vec<_> = windows.iter().map(|window| &window[history..]).collect();
            assert_eq!(suffixes, [&[8, 9, 10][..], &[12, 13, 14][..]]);
        }
    }

    #[test]
    fn slow_state_requires_finite_gains_and_a_decaying_retention() {
        assert_eq!(
            parse_slow_state("0.995,0.005,0.02").unwrap(),
            SlowState { retention: 0.995, input_gain: 0.005, coupling: 0.02 },
        );
        for value in ["1,0.01,0.02", "-1,0.01,0.02", "0.995,NaN,0.02", "0.995,0.01"] {
            assert!(parse_slow_state(value).is_err());
        }
    }

    #[test]
    fn full_evaluation_scores_every_transition_once() {
        let tokens: Vec<_> = (0..2 * CONTEXT + 7).collect();
        for context in [1, CONTEXT, 2 * CONTEXT, usize::MAX] {
            let context = NonZeroUsize::new(context).unwrap();
            let recovered: Vec<_> = windows_with_context(&tokens, context)
                .flat_map(|window| window.windows(2))
                .collect();
            assert_eq!(recovered, tokens.windows(2).collect::<Vec<_>>());
        }
        assert_eq!(full_evaluation_windows(&tokens[..1]).count(), 0);
    }
}
