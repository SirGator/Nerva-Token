//! Held-out character copy comparison. Run with `cargo run --release --example compare -- 60`.

#[path = "compare/transformer.rs"]
mod transformer;

use std::{num::NonZeroUsize, time::{Duration, Instant}};

use nerva::{core::continuous::ContinuousParams, runtime::iterative::HaltingConfig, training::LocalOja};
use nerva_token::{AttentionReadout, ModelSize, SplitMix64, TokenConfig, TokenModel, TokenResult, TokenStep};
use transformer::Transformer;

const VOCABULARY: usize = 4;
const COPY_WIDTH: usize = 4;
const SPLIT_SEED: u64 = 20261220;
const SEEDS: [u64; 3] = [7, 19, 41];
const EVALUATIONS: usize = 10;

fn data() -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    delayed_copy_data(0)
}

fn delayed_copy_data(delay: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let samples = 3_usize.pow(COPY_WIDTH as u32);
    let mut sequences = Vec::with_capacity(samples);
    for mut id in 0..samples {
        let payload = std::array::from_fn::<_, COPY_WIDTH, _>(|_| {
            let symbol = id % 3;
            id /= 3;
            symbol
        });
        let mut sequence = payload.to_vec();
        sequence.extend(std::iter::repeat_n(3, delay + 1));
        sequence.extend(payload);
        sequences.push(sequence);
    }
    let mut rng = SplitMix64::new(SPLIT_SEED);
    for index in (1..sequences.len()).rev() {
        let swap = (rng.next_u64() % (index as u64 + 1)) as usize;
        sequences.swap(index, swap);
    }
    let test = sequences.split_off(60);
    (sequences, test)
}

const SHORT_COPY_DELAY: usize = 16;

fn mixed_delay_copy_data(long_delay: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let (mut train, mut test) = delayed_copy_data(long_delay);
    let (short_train, short_test) = delayed_copy_data(SHORT_COPY_DELAY);
    for (group, short) in [(&mut train, short_train), (&mut test, short_test)] {
        group.extend(short.into_iter().map(|sequence| {
            let mut padded = vec![3; long_delay - SHORT_COPY_DELAY];
            padded.extend(sequence);
            padded
        }));
    }
    (train, test)
}

const PROSE_WIDTH: usize = 48;
const PROSE_TRAIN_BLOCKS: usize = 64;
const PROSE_TEST_BLOCKS: usize = 16;
const PROSE_VOCABULARY: usize = 27;

/// Maps ASCII letters to a fixed alphabet and collapses all separators.
fn prose_data(text: &str) -> TokenResult<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
    let count = (PROSE_TRAIN_BLOCKS + PROSE_TEST_BLOCKS) * PROSE_WIDTH;
    let mut tokens = Vec::with_capacity(count);
    let mut separated = true;
    for byte in text.bytes() {
        let byte = byte.to_ascii_lowercase();
        if byte.is_ascii_lowercase() {
            tokens.push(usize::from(byte - b'a'));
            separated = false;
        } else if !separated {
            tokens.push(26);
            separated = true;
        }
        if tokens.len() == count {
            break;
        }
    }
    if tokens.len() != count {
        return Err(format!("prose benchmark requires {count} normalized characters").into());
    }
    let mut blocks: Vec<_> = tokens
        .chunks_exact(PROSE_WIDTH)
        .map(<[usize]>::to_vec)
        .collect();
    let test = blocks.split_off(PROSE_TRAIN_BLOCKS);
    Ok((blocks, test))
}

fn token_loss(model: &mut TokenModel, data: &[Vec<usize>]) -> TokenResult<(f64, f64)> {
    let scores = token_scores(model, data)?;
    Ok((scores.loss, scores.tail_loss))
}

struct TokenScores {
    loss: f64,
    tail_loss: f64,
    mean_steps: f64,
    fraction_at_limit: f64,
}

fn token_scores(model: &mut TokenModel, data: &[Vec<usize>]) -> TokenResult<TokenScores> {
    token_scores_with_attention(model, data, None)
}

fn token_scores_with_attention(
    model: &mut TokenModel,
    data: &[Vec<usize>],
    attention: Option<AttentionReadout>,
) -> TokenResult<TokenScores> {
    token_scores_with_tail(model, data, attention, COPY_WIDTH)
}

fn token_scores_with_tail(
    model: &mut TokenModel,
    data: &[Vec<usize>],
    attention: Option<AttentionReadout>,
    tail_start: usize,
) -> TokenResult<TokenScores> {
    let limit = model.config().steps;
    let mut steps = 0_u64;
    let mut at_limit = 0_u64;
    let mut loss = 0.0;
    let mut copy_loss = 0.0;
    let mut tokens = 0;
    let mut score = |sequence: &[usize], forward: &mut dyn FnMut(usize) -> TokenResult<TokenStep>| -> TokenResult<()> {
        for (position, pair) in sequence.windows(2).enumerate() {
            let step = forward(pair[0])?;
            steps += u64::from(step.steps);
            at_limit += u64::from(step.steps == limit);
            let max = step
                .logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = step.logits.iter().map(|logit| (*logit - max).exp()).sum();
            let token_loss = f64::from(max - step.logits[pair[1]] + sum.ln());
            loss += token_loss;
            if position >= tail_start {
                copy_loss += token_loss;
            }
            tokens += 1;
        }
        Ok(())
    };
    for sequence in data {
        if let Some(attention) = attention {
            let mut session = model.attention_session(attention)?;
            score(sequence, &mut |token| session.forward(token))?;
        } else {
            model.reset_state()?;
            score(sequence, &mut |token| model.forward(token))?;
        }
    }
    Ok(TokenScores {
        loss: loss / tokens as f64,
        tail_loss: copy_loss / (tokens - data.len() * tail_start) as f64,
        mean_steps: steps as f64 / tokens as f64,
        fraction_at_limit: at_limit as f64 / tokens as f64,
    })
}

fn bigram_loss(train: &[Vec<usize>], test: &[Vec<usize>], vocabulary: usize) -> f64 {
    let mut counts = vec![vec![1_u32; vocabulary]; vocabulary];
    for sequence in train {
        for pair in sequence.windows(2) {
            counts[pair[0]][pair[1]] += 1;
        }
    }
    let mut total = 0;
    let mut loss = 0.0;
    for sequence in test {
        for pair in sequence.windows(2) {
            let row = &counts[pair[0]];
            loss -= (f64::from(row[pair[1]]) / f64::from(row.iter().sum::<u32>())).ln();
            total += 1;
        }
    }
    loss / f64::from(total)
}

const VALIDATION_INTERVAL: usize = 5;

fn unigram_loss(train: &[Vec<usize>], validation: &[Vec<usize>], vocabulary: usize) -> f64 {
    let mut counts = vec![1_u64; vocabulary];
    for sequence in train {
        for &target in &sequence[1..] {
            counts[target] += 1;
        }
    }
    let total = counts.iter().sum::<u64>() as f64;
    let mut loss = 0.0;
    let mut tokens = 0;
    for sequence in validation {
        for &target in &sequence[1..] {
            loss -= (counts[target] as f64 / total).ln();
            tokens += 1;
        }
    }
    loss / tokens as f64
}

fn train_to_quality<Model>(
    model: &mut Model,
    cap: usize,
    target: f64,
    mut update: impl FnMut(&mut Model) -> TokenResult<()>,
    mut evaluate: impl FnMut(&mut Model) -> TokenResult<f64>,
) -> TokenResult<(usize, f64, f64)> {
    let start = Instant::now();
    for completed in 1..=cap {
        update(model)?;
        if completed % VALIDATION_INTERVAL == 0 || completed == cap {
            let loss = evaluate(model)?;
            if loss <= target || completed == cap {
                return Ok((completed, start.elapsed().as_secs_f64(), loss));
            }
        }
    }
    Err("quality mode requires a positive update cap".into())
}

#[derive(Clone, Copy)]
enum TrainingLimit {
    Updates(usize),
    Time(Duration),
}

fn train_until(
    limit: TrainingLimit,
    mut update: impl FnMut() -> TokenResult<()>,
) -> TokenResult<(usize, f64)> {
    let start = Instant::now();
    let mut updates = 0;
    while match limit {
        TrainingLimit::Updates(count) => updates < count,
        TrainingLimit::Time(time) => start.elapsed() < time,
    } {
        update()?;
        updates += 1;
    }
    Ok((updates, start.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn device_inference_comparison(
    model: &mut TokenModel,
    seed: u64,
    neurons: u64,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    window: NonZeroUsize,
) -> TokenResult<()> {
    const PASSES: usize = 5;
    let attention = AttentionReadout { window, mix: 0.5, rotary_base: Some(10_000.0) };
    model.enable_trainable_attention_scales()?;
    model.enable_trainable_attention_relative_bias(NonZeroUsize::new(8).unwrap())?;
    for _ in 0..updates {
        model.train_batch_with_attention(&train[..train.len().min(2)], attention)?;
    }
    let checkpoint = model.training_checkpoint()?;
    let predictions = test.iter().map(|sequence| sequence.len() - 1).sum::<usize>();
    let cuda_first = seed == SEEDS[1];
    let mut losses = [0.0; 2];
    let mut speeds = [0.0; 2];
    for cuda in [cuda_first, !cuda_first] {
        let mut candidate = TokenModel::from_checkpoint(&checkpoint)?;
        if cuda {
            candidate.use_cuda(0)?;
        }
        candidate.enter_inference();
        let warm = token_scores_with_attention(&mut candidate, test, Some(attention))?.loss;
        let mut durations = Vec::with_capacity(PASSES);
        for _ in 0..PASSES {
            let start = Instant::now();
            let loss = token_scores_with_attention(&mut candidate, test, Some(attention))?.loss;
            durations.push(start.elapsed());
            if loss != warm {
                return Err("streaming inference loss changed across identical test passes".into());
            }
        }
        durations.sort_unstable();
        let index = usize::from(cuda);
        losses[index] = warm;
        speeds[index] = predictions as f64 / durations[PASSES / 2].as_secs_f64();
    }
    if (losses[0] - losses[1]).abs() > 2e-5 {
        return Err("CPU and CUDA streaming inference disagree on test loss".into());
    }
    println!(
        "{seed},{neurons},{updates},{},{window},{predictions},{:.8},{:.8},{:.0},{:.0}",
        test[0].len(), losses[0], losses[1], speeds[0], speeds[1],
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn device_readout_comparison(
    baseline: &TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    window: NonZeroUsize,
    cuda_workers: Option<NonZeroUsize>,
    attention_only: bool,
) -> TokenResult<()> {
    use nerva_token::ReadoutNormalization;

    let checkpoint = baseline.training_checkpoint()?;
    let train = &train[..train.len().min(8)];
    let test = &test[..test.len().min(8)];
    let test_tokens: usize = test.iter().map(|sequence| sequence.len() - 1).sum();
    let attention = AttentionReadout {
        window,
        mix: 0.5,
        rotary_base: Some(10_000.0),
    };

    for contextual in [false, true].into_iter().filter(|&contextual| contextual || !attention_only) {
        let readout = contextual.then_some(attention);
        // Alternate test order across seeds so one device does not always
        // get the first run for a given configuration.
        let cuda_first = seed == SEEDS[1];
        for cuda in [cuda_first, !cuda_first] {
            let mut model = TokenModel::from_checkpoint(&checkpoint)?;
            if contextual {
                model.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
            }
            if cuda {
                model.use_cuda(0)?;
            }
            token_scores_with_attention(&mut model, &test[..1], readout)?;
            let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
                let workers = if cuda { cuda_workers } else { None };
                match (readout, workers) {
                    (Some(options), Some(workers)) => model.train_batch_with_attention_parallel(
                        train, options, 0, None, workers,
                    )?,
                    (Some(options), None) => model.train_batch_with_attention(train, options)?,
                    (None, Some(workers)) =>
                        model.train_batch_through_sequence_parallel(train, workers, None, None)?,
                    (None, None) => model.train_batch_through_sequence(train, None, None)?,
                };
                Ok(())
            })?;
            let start = Instant::now();
            let mut loss = 0.0;
            for _ in 0..EVALUATIONS {
                loss = token_scores_with_attention(&mut model, test, readout)?.loss;
            }
            let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
            let device = match (cuda, cuda_workers) {
                (true, Some(_)) => "cuda_packed",
                (true, None) => "cuda",
                (false, _) => "cpu",
            };
            let variant = if contextual { "layer_norm_attention" } else { "standard" };
            println!("{seed},{neurons},{parameters},{updates},{variant},{device},{loss:.6},{seconds:.6},{speed:.0}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn packed_readout_comparison(
    baseline: &TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    sequence_bptt: bool,
) -> TokenResult<()> {
    use nerva_token::ReadoutNormalization;

    let checkpoint = baseline.training_checkpoint()?;
    let train = &train[..8];
    let test = &test[..8];
    let test_tokens: usize = test.iter().map(|sequence| sequence.len() - 1).sum();
    let configurations: &[(&str, usize)] = if sequence_bptt {
        &[("cpu", 1), ("cuda", 1), ("cuda", 8)]
    } else {
        &[("cpu", 1), ("cuda", 1), ("cuda", 2), ("cuda", 4), ("cuda", 8)]
    };
    for &(device, lanes) in configurations.iter().cycle().skip((seed as usize) % configurations.len()).take(configurations.len()) {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        model.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
        if device == "cuda" {
            model.use_cuda(0)?;
        }
        let evaluate = |model: &mut TokenModel| -> TokenResult<f64> {
            let mut weighted = 0.0;
            if lanes == 1 {
                for sequence in test {
                    let report = model.evaluate(sequence)?;
                    weighted += f64::from(report.loss) * report.tokens as f64;
                }
            } else {
                for wave in test.chunks(lanes) {
                    for report in model.evaluate_batch_packed(wave)? {
                        weighted += f64::from(report.loss) * report.tokens as f64;
                    }
                }
            }
            Ok(weighted / test_tokens as f64)
        };
        evaluate(&mut model)?;
        let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
            let workers = NonZeroUsize::new(lanes).unwrap();
            match (sequence_bptt, lanes) {
                (true, 1) => model.train_batch_through_sequence(train, None, None)?,
                (true, _) => model.train_batch_through_sequence_parallel(train, workers, None, None)?,
                (false, 1) => model.train_batch(train)?,
                (false, _) => model.train_batch_parallel(train, workers, None, None)?,
            };
            Ok(())
        })?;
        let start = Instant::now();
        let mut loss = 0.0;
        for _ in 0..EVALUATIONS {
            loss = evaluate(&mut model)?;
        }
        let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
        println!("{seed},{neurons},{parameters},{updates},{device},{lanes},{loss:.6},{seconds:.6},{speed:.0}");
    }
    Ok(())
}

fn compare_dynamics(
    baseline: &TokenModel,
    seed: u64,
    neurons: u64,
    base_parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    use nerva::core::{
        continuous::SlowState,
        gated::UpdateGate,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    let checkpoint = baseline.training_checkpoint()?;
    let initial = baseline.execution().continuous_params()
        .ok_or("prose-dynamics requires a continuous backbone")?;
    let variants = [
        ("N0", ContinuousParams { memory: 0.0, ..initial }, base_parameters - 1),
        ("N1", initial, base_parameters),
        ("N2", ContinuousParams {
            gate: Some(UpdateGate { recurrent: 0.1, input: 0.2, bias: 1.0 }),
            ..initial
        }, base_parameters + 3),
        ("N3", ContinuousParams {
            noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.02 }),
            ..initial
        }, base_parameters + 1),
        ("N4", ContinuousParams {
            slow: Some(SlowState { retention: 0.7, input_gain: 0.2, coupling: 0.2 }),
            ..initial
        }, base_parameters + 3),
    ];
    let test_tokens: usize = test.iter().map(|sequence| sequence.len() - 1).sum();
    for (name, params, parameters) in variants {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        model.use_continuous_backbone(params)?;
        let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
            model.train_batch_through_sequence(train, None, None)?;
            if name == "N0" {
                let trained = model.execution().continuous_params().ok_or("missing trained cell")?;
                model.use_continuous_backbone(ContinuousParams { memory: 0.0, ..trained })?;
            }
            Ok(())
        })?;
        let start = Instant::now();
        let mut loss = 0.0;
        for _ in 0..EVALUATIONS {
            loss += token_scores(&mut model, test)?.loss;
        }
        loss /= EVALUATIONS as f64;
        let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
        println!("{seed},{neurons},{name},{parameters},{updates},{loss:.6},{seconds:.6},{speed:.0}");
    }
    Ok(())
}

fn compare_spike_drive(
    width: usize,
    vocabulary: usize,
    seed: u64,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    use nerva_token::ReadoutNormalization;

    let mut baseline = TokenModel::new(vocabulary, TokenConfig {
        embedding_dim: width,
        hidden_width: width,
        readout_width: width,
        connections_per_neuron: Some(4),
        seed,
        ..TokenConfig::default()
    })?;
    baseline.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
    let checkpoint = baseline.training_checkpoint()?;
    let parameters = baseline.execution().edges().len() + vocabulary * (2 * width + 1);
    let neurons = baseline.execution().neuron_ids().len();
    for drive in [1, 8, 16] {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        let scale = model.embedding_scale() * drive as f32;
        model.use_embedding_scale(scale)?;
        let start = Instant::now();
        let mut train_spikes = 0_u64;
        for _ in 0..updates {
            let report = model.train_batch(train)?;
            train_spikes += report.spikes as u64;
        }
        let seconds = start.elapsed().as_secs_f64();
        let mut loss = 0.0;
        let mut test_spikes = 0;
        let mut test_tokens = 0;
        for sequence in test {
            let report = model.evaluate(sequence)?;
            loss += f64::from(report.loss) * report.tokens as f64;
            test_spikes += report.spikes;
            test_tokens += report.tokens;
        }
        let loss = loss / test_tokens as f64;
        println!("{seed},{neurons},{parameters},{updates},{drive},{scale:.6},{loss:.6},{train_spikes},{test_spikes},{seconds:.6}");
    }
    Ok(())
}

fn compare_structure(
    baseline: &TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    use std::collections::BTreeSet;

    use nerva::{primitives::Weight, training::{GradientGrowth, GradientPruning}};

    let checkpoint = baseline.training_checkpoint()?;
    let growth = GradientGrowth {
        minimum_descent: 0.0,
        max_neurons: baseline.execution().neuron_ids().len() + 8,
        initial_weight: Weight::new(0.01)?,
    };
    let pruning = GradientPruning {
        max_weight: Weight::new(0.1)?,
        max_importance: 0.0001,
        max_removals: 2,
    };
    let initial_edges = baseline.execution().edges().len();
    for (policy, growth, pruning) in [
        ("fixed", None, None),
        ("growth", Some(growth), None),
        ("pruning", None, Some(pruning)),
        ("growth_pruning", Some(growth), Some(pruning)),
    ] {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        let mut keys: BTreeSet<_> = model.execution().edges().synapse_ids().iter().copied().collect();
        let mut created = 0;
        let mut removed = 0;
        let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
            model.train_batch_through_sequence(train, growth, pruning)?;
            let next: BTreeSet<_> = model.execution().edges().synapse_ids().iter().copied().collect();
            created += next.difference(&keys).count();
            removed += keys.difference(&next).count();
            keys = next;
            Ok(())
        })?;
        let (loss, _) = token_loss(&mut model, test)?;
        let final_neurons = model.execution().neuron_ids().len();
        let final_edges = model.execution().edges().len();
        let final_parameters = parameters - initial_edges + final_edges;
        println!("{seed},{neurons},{updates},{policy},{final_neurons},{initial_edges},{final_edges},{created},{removed},{final_parameters},{loss:.6},{seconds:.6}");
    }
    Ok(())
}

fn compare_cell_offsets(
    baseline: &TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    memory: bool,
) -> TokenResult<()> {
    let checkpoint = baseline.training_checkpoint()?;
    for (policy, ids) in [
        ("shared", &[][..]),
        ("readout", baseline.readout_ids()),
        ("all", baseline.execution().neuron_ids()),
    ] {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        if !ids.is_empty() {
            let offsets = ids.iter().map(|&id| (id, 0.0)).collect();
            if memory {
                model.use_trainable_memory_offsets(offsets)?;
            } else {
                model.use_trainable_bias_offsets(offsets)?;
            }
        }
        let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
            model.train_batch_through_sequence(train, None, None).map(|_| ())
        })?;
        let (loss, _) = token_loss(&mut model, test)?;
        let execution = model.execution();
        let offsets = if memory {
            execution.continuous_memory_offsets()
        } else {
            execution.continuous_bias_offsets()
        };
        let offset_l2 = offsets.values().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
        let trainable = parameters + ids.len() - usize::from(!ids.is_empty());
        let certificate = if memory {
            let external = model.embedding_scale() * model.config().embedding_bound;
            let factor = nerva::runtime::iterative::stability::continuous_bounds(execution, external)?
                .contraction_factor.ok_or("prose-memory requires a smooth routing bound")?;
            format!(",{factor:.6}")
        } else {
            String::new()
        };
        println!("{seed},{neurons},{updates},{policy},{trainable},{},{offset_l2:.9},{loss:.6},{seconds:.6}{certificate}", ids.len());
    }
    Ok(())
}

fn compare_bptt_window(
    model: &mut TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    window: Option<NonZeroUsize>,
    replay: bool,
) -> TokenResult<()> {
    let (_, seconds) = train_until(TrainingLimit::Updates(updates), || {
        match window {
            Some(window) if replay => model.train_batch_checkpointed(train, window, None, None)?,
            Some(window) => model.train_batch_truncated(train, window, None, None, None)?,
            None => model.train_batch_through_sequence(train, None, None)?,
        };
        Ok(())
    })?;
    let (loss, _) = token_loss(model, test)?;
    let train_predictions: usize = train.iter().map(|sequence| sequence.len() - 1).sum();
    let test_predictions: usize = test.iter().map(|sequence| sequence.len() - 1).sum();
    let label = window.map_or_else(|| "full".to_owned(), |window| window.to_string());
    println!("{seed},{neurons},{parameters},{updates},{label},{train_predictions},{test_predictions},{loss:.6},{seconds:.6}");
    Ok(())
}

fn compare_quantized_readout(
    model: &mut TokenModel,
    seed: u64,
    neurons: u64,
    parameters: usize,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    round_synapses: bool,
) -> TokenResult<()> {
    for _ in 0..updates {
        model.train_batch_through_sequence(&train[..8], None, None)?;
    }
    let (mut quantized, fp32_bytes, int8_bytes) = if round_synapses {
        let (candidate, storage) = model.inference_with_rounded_synapses()?;
        (candidate, storage.fp32_bytes, storage.int8_bytes)
    } else {
        let mut candidate = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let storage = candidate.quantize_inference()?;
        (candidate, storage.fp32_bytes, storage.int8_bytes)
    };
    model.enter_inference();

    let budgeted_routing = round_synapses && model.execution().config().routing.incoming_budget.is_some();
    let backbone_budget = if round_synapses && !budgeted_routing {
        Some(model.synapse_perturbation_bounds(&quantized, 1.0)?)
    } else {
        None
    };
    let probe = if round_synapses {
        Some(model.synapse_coordinate_probe(&quantized, 1.0)?)
    } else {
        None
    };
    let mut changed_gate_positions = 0;
    let mut max_probed_budget = 0.0_f64;
    let mut probed_margin_passes = 0;
    let mut coordinate_margin_passes = 0;
    let mut centered_activity_margin_passes = 0;
    let mut max_coordinate_readout_budget = 0.0_f64;
    let mut max_activity_delta = 0.0_f64;
    let mut max_activity_budget = 0.0_f64;
    let mut backbone_margin_passes = 0;

    let mut same_top1 = 0;
    let mut margin_passes = 0;
    let mut pairwise_margin_passes = 0;
    let mut max_feature_delta = 0.0_f64;
    let mut largest_logit_delta = 0.0_f32;
    let mut test_tokens = 0;
    let top1 = |logits: &[f32]| {
        logits.iter().enumerate().max_by(|a, b| {
            a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))
        }).expect("nonempty vocabulary").0
    };
    for sequence in test {
        model.reset_state()?;
        quantized.reset_state()?;
        let mut trajectory_error = 0.0;
        let mut probed_error = 0.0;
        let mut coordinates = probe.as_ref().map(|probe| probe.equal_initial_coordinates());
        for &token in &sequence[..sequence.len() - 1] {
            let fp32 = if let (Some(probe), Some(coordinates)) = (&probe, &mut coordinates) {
                if backbone_budget.is_some() {
                    let (step, error) =
                        model.forward_with_coordinate_probe(token, probe, probed_error, coordinates)?;
                    probed_error = error;
                    step
                } else {
                    model.forward_with_synapse_coordinates(token, probe, coordinates)?
                }
            } else {
                model.forward(token)?
            };
            let int8 = quantized.forward(token)?;
            let expected = top1(&fp32.logits);
            let actual = top1(&int8.logits);
            same_top1 += usize::from(expected == actual);
            if round_synapses {
                if fp32.steps != int8.steps {
                    return Err("synapse error benchmark requires equally many internal steps".into());
                }
                let activity_delta = model.execution().outputs().iter().zip(quantized.execution().outputs())
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).fold(0.0, f64::max);
                max_activity_delta = max_activity_delta.max(activity_delta);
                if budgeted_routing {
                    changed_gate_positions += usize::from(model.execution().gates().iter()
                        .zip(quantized.execution().gates())
                        .any(|(&a, &b)| (a > 0.0) != (b > 0.0)));
                }
                if let Some(budget) = backbone_budget {
                    trajectory_error = budget.error_after(trajectory_error, u64::from(fp32.steps));
                    let activity_budget = trajectory_error.min(2.0);
                    if activity_delta > activity_budget + 1e-5 {
                        return Err("measured activity exceeds the real-arithmetic estimate and comparison tolerance".into());
                    }
                    max_activity_budget = max_activity_budget.max(activity_budget);
                    // The default centered readout subtracts a row mean and
                    // divides by a fixed scale. Both terms vary by at most d.
                    let centered_budget = 2.0 * activity_budget / f64::from(model.readout_scale());
                    if let Some(winner) = model.readout_margin_winner(&fp32.features, centered_budget)? {
                        if winner != expected || winner != actual {
                            return Err("backbone margin prediction and measured logits disagree".into());
                        }
                        backbone_margin_passes += 1;
                    }
                    let probed_budget = probed_error.min(2.0);
                    if activity_delta > probed_budget + 1e-5 {
                        return Err("measured activity exceeds the reference trajectory budget and comparison tolerance".into());
                    }
                    max_probed_budget = max_probed_budget.max(probed_budget);
                    let probed_feature_budget = 2.0 * probed_budget / f64::from(model.readout_scale());
                    let probed_features = vec![probed_feature_budget; fp32.features.len()];
                    if let Some(winner) = model.readout_pairwise_margin_winner(&fp32.features, &probed_features)? {
                        if winner != expected || winner != actual {
                            return Err("reference trajectory margin and measured logits disagree".into());
                        }
                        probed_margin_passes += 1;
                    }
                }
                let feature_errors: Vec<_> = fp32.features.iter().zip(&int8.features)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).collect();
                let coordinates = coordinates.as_ref().expect("rounded synapses use a coordinate budget");
                if model.execution().outputs().iter().zip(quantized.execution().outputs())
                    .zip(coordinates.activity())
                    .any(|((&a, &b), &bound)| (f64::from(a) - f64::from(b)).abs() > bound + 1e-5)
                {
                    return Err("measured activity exceeds the coordinate budget and comparison tolerance".into());
                }
                let errors = model.centered_readout_error_bounds(coordinates)?;
                if feature_errors.iter().zip(&errors).any(|(&observed, &bound)| observed > bound + 1e-5) {
                    return Err("measured feature change exceeds coordinate budget and comparison tolerance".into());
                }
                max_coordinate_readout_budget = max_coordinate_readout_budget.max(
                    errors.iter().copied().fold(0.0, f64::max),
                );
                if let Some(winner) = model.readout_pairwise_margin_winner(&fp32.features, &errors)? {
                    if winner != expected || winner != actual {
                        return Err("coordinate margin and measured logits disagree".into());
                    }
                    coordinate_margin_passes += 1;
                }
                if let Some(winner) = model.centered_activity_margin_winner(&fp32.features, coordinates)? {
                    if winner != expected || winner != actual {
                        return Err("centered activity margin and measured logits disagree".into());
                    }
                    centered_activity_margin_passes += 1;
                }
                let feature_delta = feature_errors.iter().copied().fold(0.0, f64::max);
                max_feature_delta = max_feature_delta.max(feature_delta);
                if let Some(winner) = model.readout_margin_winner(&fp32.features, feature_delta)? {
                    if winner != expected || winner != actual {
                        return Err("real-arithmetic margin prediction and measured logits disagree".into());
                    }
                    margin_passes += 1;
                }
                if let Some(winner) = model.readout_pairwise_margin_winner(&fp32.features, &feature_errors)? {
                    if winner != expected || winner != actual {
                        return Err("pairwise margin prediction and measured logits disagree".into());
                    }
                    pairwise_margin_passes += 1;
                }
            }
            for (&a, &b) in fp32.logits.iter().zip(&int8.logits) {
                largest_logit_delta = largest_logit_delta.max((a - b).abs());
            }
            test_tokens += 1;
        }
    }

    let measure = |model: &mut TokenModel| -> TokenResult<(f64, f64)> {
        let start = Instant::now();
        let mut loss = 0.0;
        for _ in 0..EVALUATIONS {
            loss = token_scores(model, test)?.loss;
        }
        let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
        Ok((loss, speed))
    };
    let ((fp32_loss, fp32_speed), (int8_loss, int8_speed)) = if seed == SEEDS[1] {
        let int8 = measure(&mut quantized)?;
        (measure(model)?, int8)
    } else {
        (measure(model)?, measure(&mut quantized)?)
    };
    let margin = if let Some(budget) = backbone_budget {
        format!(",{max_feature_delta:.8},{margin_passes},{pairwise_margin_passes},{:.8},{:.8},{max_activity_budget:.8},{max_activity_delta:.8},{backbone_margin_passes},{max_probed_budget:.8},{probed_margin_passes},{max_coordinate_readout_budget:.8},{coordinate_margin_passes},{centered_activity_margin_passes}",
            budget.gain, budget.step_difference)
    } else if budgeted_routing {
        format!(",{changed_gate_positions},{max_activity_delta:.8},{max_feature_delta:.8},{max_coordinate_readout_budget:.8},{coordinate_margin_passes},{centered_activity_margin_passes}")
    } else {
        String::new()
    };
    println!(
        "{seed},{neurons},{parameters},{updates},{},{},{test_tokens},{same_top1},{largest_logit_delta:.6},{fp32_loss:.6},{int8_loss:.6},{fp32_speed:.0},{int8_speed:.0}{margin}",
        fp32_bytes, int8_bytes,
    );
    Ok(())
}

#[cfg(feature = "checkpoint")]
fn compare_compact_synapse_inference(
    mut model: TokenModel,
    seed: u64,
    neurons: u64,
    updates: usize,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
    archive_dir: &std::path::Path,
    cuda_aggregation: bool,
) -> TokenResult<()> {
    for _ in 0..updates {
        model.train_batch_through_sequence(&train[..8], None, None)?;
    }
    let tokenizer = nerva_token::Tokenizer::from_text("abcdefghijklmnopqrstuvwxyz ");
    let path = archive_dir.join(format!("synapses-{neurons}-{seed}.nt"));
    nerva_token::export_model_with_quantized_synapses(&model, &tokenizer, &path)?;
    let (mut compact, _) = nerva_token::load_exported_model(&path)?;
    let (mut dense, _) = model.inference_with_rounded_synapses()?;
    #[cfg(feature = "cuda")]
    if cuda_aggregation {
        (dense, _) = nerva_token::load_exported_model(&path)?;
        dense.use_cuda(0)?;
        compact.use_cuda_with_compact_synapse_aggregation(0)?;
    }
    let evaluations = if cuda_aggregation { 3 } else { EVALUATIONS };
    let dense_bytes = dense.execution().edges().amplitude_storage_bytes();
    let compact_bytes = compact.execution().edges().amplitude_storage_bytes();

    for sequence in test {
        dense.reset_state()?;
        compact.reset_state()?;
        for &token in &sequence[..sequence.len() - 1] {
            if dense.forward(token)? != compact.forward(token)? {
                return Err("compact synapse inference diverged from its reference".into());
            }
        }
    }

    let predictions: usize = test.iter().map(|sequence| sequence.len() - 1).sum();
    let measure = |model: &mut TokenModel| -> TokenResult<(f64, f64)> {
        let start = Instant::now();
        let mut loss = 0.0;
        for _ in 0..evaluations {
            loss = token_scores(model, test)?.loss;
        }
        let speed = (evaluations * predictions) as f64 / start.elapsed().as_secs_f64();
        Ok((loss, speed))
    };
    let ((dense_loss, dense_speed), (compact_loss, compact_speed)) = if seed == SEEDS[1] {
        let first = measure(&mut compact)?;
        (measure(&mut dense)?, first)
    } else {
        (measure(&mut dense)?, measure(&mut compact)?)
    };
    println!(
        "{seed},{neurons},{updates},{predictions},{dense_bytes},{compact_bytes},{dense_loss:.6},{compact_loss:.6},{dense_speed:.0},{compact_speed:.0}",
    );
    Ok(())
}

fn matched_transformer_shape(parameters: usize, vocabulary: usize) -> (usize, usize) {
    (2..=64)
        .step_by(2)
        .flat_map(|width| (width..=5 * width).map(move |hidden| (width, hidden)))
        .min_by_key(|&(width, hidden)| {
            (
                Transformer::parameters(width, hidden, vocabulary).abs_diff(parameters),
                hidden.abs_diff(2 * width),
            )
        })
        .expect("at least one transformer width")
}

fn train_edge_budget<Model, Snapshot>(
    model: &mut Model,
    limit: TrainingLimit,
    validation: Option<&[Vec<usize>]>,
    mut update: impl FnMut(&mut Model) -> TokenResult<()>,
    mut evaluate: impl FnMut(&mut Model, &[Vec<usize>]) -> TokenResult<f64>,
    mut capture: impl FnMut(&Model) -> TokenResult<Snapshot>,
    restore: impl FnOnce(&mut Model, Snapshot) -> TokenResult<()>,
) -> TokenResult<(usize, f64, String)> {
    let Some(validation) = validation else {
        let (updates, seconds) = train_until(limit, || update(model))?;
        return Ok((updates, seconds, String::new()));
    };
    let TrainingLimit::Time(duration) = limit else {
        return Err("validation-based edge-budget training requires a time limit".into());
    };
    let start = Instant::now();
    let mut best_loss = evaluate(model, validation)?;
    let mut best = capture(model)?;
    let mut selected = 0;
    let mut updates = 0;
    while start.elapsed() < duration {
        update(model)?;
        updates += 1;
        if updates % VALIDATION_INTERVAL == 0 || start.elapsed() >= duration {
            let loss = evaluate(model, validation)?;
            if loss < best_loss {
                best_loss = loss;
                best = capture(model)?;
                selected = updates;
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    restore(model, best)?;
    Ok((updates, seconds, format!(",{selected},{best_loss:.8}")))
}

fn compare_edge_budget(
    base_neurons: u64,
    seed: u64,
    vocabulary: usize,
    limit: TrainingLimit,
    select_checkpoint: bool,
    train: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let validation = if select_checkpoint {
        Some(train.get(8..16).ok_or("edge-budget validation requires 16 training blocks")?)
    } else {
        None
    };
    let train = &train[..train.len().min(8)];
    let edge_budget = u128::from(base_neurons) * 32;
    let predictions = test.iter().map(|sequence| sequence.len() - 1).sum::<usize>();
    let specs = [
        (base_neurons / 2, 8, 8),
        (base_neurons, 4, 8),
        (base_neurons, 8, 4),
        (base_neurons, 16, 2),
        (base_neurons * 2, 8, 2),
    ];
    let mut baseline_parameters = 0;
    for (neurons, degree, steps) in specs {
        let mut model = TokenModel::from_size_with_seed(
            ModelSize {
                neurons, layers: 4, degree, steps,
                context_length: train[0].len() as u64,
                vocabulary_size: vocabulary as u64,
            },
            seed,
        )?.into_model();
        let cost = model.backbone_cost().ok_or("backbone costs overflowed")?;
        if cost.edge_visits_per_token != edge_budget {
            return Err("scaling pair has a different edge budget".into());
        }
        let config = model.config();
        let parameters = model.execution().edges().len()
            + vocabulary * (config.embedding_dim + config.readout_width + 1) + 2;
        if steps == 4 {
            baseline_parameters = parameters;
        }
        let (updates, seconds, selection) = train_edge_budget(
            &mut model, limit, validation,
            |model| model.train_batch_through_sequence(train, None, None).map(|_| ()),
            |model, data| Ok(token_scores(model, data)?.loss),
            TokenModel::training_checkpoint,
            |model, checkpoint| model.restore_training_checkpoint(&checkpoint),
        )?;
        let loss = token_scores(&mut model, test)?.loss;
        let start = Instant::now();
        for _ in 0..EVALUATIONS {
            token_scores(&mut model, test)?;
        }
        let speed = (EVALUATIONS * predictions) as f64 / start.elapsed().as_secs_f64();
        println!(
            "nerva,{seed},{edge_budget},{neurons},{degree},{steps},{},{},{parameters},{updates},{predictions},{loss:.8},{seconds:.6},{speed:.0},,{selection}",
            cost.synapse_weights, cost.neuron_updates_per_token,
        );
    }

    let (width, hidden) = matched_transformer_shape(baseline_parameters, vocabulary);
    let mut model = Transformer::new(width, hidden, vocabulary, seed)?;
    let parameters = Transformer::parameters(width, hidden, vocabulary);
    let (updates, seconds, selection) = train_edge_budget(
        &mut model, limit, validation,
        |model| model.train(train).map(|_| ()),
        |model, data| Ok(model.evaluate(data)?.0),
        |model| Ok(model.clone()),
        |model, checkpoint| { *model = checkpoint; Ok(()) },
    )?;
    let (loss, _) = model.evaluate(test)?;
    let start = Instant::now();
    for _ in 0..EVALUATIONS {
        model.evaluate(test)?;
    }
    let speed = (EVALUATIONS * predictions) as f64 / start.elapsed().as_secs_f64();
    println!(
        "transformer,{seed},{edge_budget},,,,,,{parameters},{updates},{predictions},{loss:.8},{seconds:.6},{speed:.0},{width},{hidden}{selection}",
    );
    Ok(())
}

fn main() -> TokenResult<()> {
    let epochs = std::env::args()
        .nth(1)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(60);
    let mode = std::env::args().nth(2);
    let (through_sequence, sizes, architecture): (bool, &[u64], &str) = match mode.as_deref() {
        Some("ladder") => (true, &[24, 48, 96], "nerva_sized"),
        Some("prose") => (true, &[24, 48, 96], "nerva_prose"),
        Some("prose-time") => (true, &[24, 48, 96], "nerva_prose_time"),
        Some("prose-context") => (true, &[96, 384], "nerva_prose_context"),
        Some("prose-compact-synapses") => (true, &[96, 384, 1536], "nerva_prose_compact_synapses"),
        Some("prose-synapses-top-k") => (true, &[96, 384, 1536], "nerva_prose_synapses_top_k"),
        Some("prose-synapses-int8") => (true, &[96, 384, 1536], "nerva_prose_synapses_int8"),
        Some("prose-int8") => (true, &[96, 384, 1536], "nerva_prose_int8"),
        Some("prose-replay") => (true, &[384], "nerva_prose_replay"),
        Some("prose-truncated") => (true, &[384], "nerva_prose_truncated"),
        Some("prose-memory") => (true, &[24, 96], "nerva_prose_memory"),
        Some("prose-bias") => (true, &[24, 96], "nerva_prose_bias"),
        Some("prose-structure") => (true, &[24, 96], "nerva_prose_structure"),
        Some("prose-spikes") => (false, &[4, 8], "nerva_prose_spikes"),
        Some("prose-dynamics") => (true, &[24, 48, 96], "nerva_prose_dynamics"),
        Some("prose-packed-bptt") => (true, &[96, 384, 1536], "nerva_prose_packed_bptt"),
        Some("prose-packed") => (true, &[24, 96], "nerva_prose_packed"),
        Some("prose-device-inference") => (true, &[96, 384, 1536], "nerva_prose_device_inference"),
        Some("prose-device-scale") => (true, &[96, 384, 1536], "nerva_prose_device_scale"),
        Some("prose-device") => (true, &[24, 96], "nerva_prose_device"),
        Some("prose-attention-replay") => (true, &[384], "nerva_prose_attention_replay"),
        Some("prose-attention") => (true, &[24, 48, 96], "nerva_prose_attention"),
        Some("prose-halting") => (true, &[24, 48, 96], "nerva_prose_halting"),
        Some("prose-edge-budget" | "prose-edge-budget-time" | "prose-edge-budget-validated") => (true, &[96, 384], "nerva_prose_edge_budget"),
        Some("prose-depth") => (true, &[24, 48, 96], "nerva_prose_depth"),
        Some("prose-hybrid") => (true, &[24, 48, 96], "nerva_prose_hybrid"),
        Some("prose-quality") => (true, &[24, 48, 96], "nerva_prose_quality"),
        Some("delayed-copy") => (true, &[96], "nerva_delayed_copy"),
        Some("delayed-copy-position-prior") => (true, &[96], "nerva_delayed_copy_position_prior"),
        Some("mixed-copy-position-bias") => (true, &[96], "nerva_mixed_copy_position_bias"),
        Some("delayed-copy-position-bias") => (true, &[96], "nerva_delayed_copy_position_bias"),
        Some("delayed-copy-learned-attention") => (true, &[96], "nerva_delayed_copy_learned_attention"),
        Some("delayed-copy-attention") => (true, &[96], "nerva_delayed_copy_attention"),
        Some("delayed-copy-suffix") => (true, &[96], "nerva_delayed_copy_suffix"),
        Some("sequence") => (true, &[0], "nerva_sequence_bptt"),
        None => (false, &[0], "nerva_cycle"),
        Some(_) => {
            return Err(
                "optional second argument must be sequence, ladder, delayed-copy, delayed-copy-suffix, delayed-copy-attention, delayed-copy-learned-attention, delayed-copy-position-bias, delayed-copy-position-prior, mixed-copy-position-bias, prose, prose-time, prose-quality, prose-hybrid, prose-depth, prose-edge-budget, prose-edge-budget-time, prose-edge-budget-validated, prose-halting, prose-attention, prose-attention-replay, prose-device, prose-device-scale, prose-device-inference, prose-packed, prose-packed-bptt, prose-dynamics, prose-spikes, prose-structure, prose-bias, prose-memory, prose-truncated, prose-replay, prose-int8, prose-synapses-int8, prose-synapses-top-k, prose-compact-synapses or prose-context".into(),
            );
        }
    };
    let learned_attention = mode.as_deref() == Some("delayed-copy-learned-attention");
    let position_prior = mode.as_deref() == Some("delayed-copy-position-prior");
    let mixed_copy = mode.as_deref() == Some("mixed-copy-position-bias");
    let position_bias = mixed_copy || position_prior || mode.as_deref() == Some("delayed-copy-position-bias");
    let separate_bias_rate = if position_bias && !position_prior {
        std::env::args().nth(4).map(|rate| rate.parse::<f32>()).transpose()?
    } else {
        None
    };
    let attention_workers = if separate_bias_rate.is_some() {
        std::env::args().nth(6).map(|workers| workers.parse::<NonZeroUsize>()).transpose()?
    } else {
        None
    };
    let mut bias_diagnostics = if separate_bias_rate.is_some() {
        std::env::args_os().nth(5).map(std::fs::File::create).transpose()?
    } else {
        None
    };
    if let Some(file) = &mut bias_diagnostics {
        use std::io::Write;
        writeln!(file, "seed,delay,updates,bias_rate,expected_distance,peak_distance,expected_bias,peak_other_bias,copy_loss,zero_bias_copy_loss")?;
    }
    let copy_attention = learned_attention || position_bias || mode.as_deref() == Some("delayed-copy-attention");
    let suffix_training = copy_attention || mode.as_deref() == Some("delayed-copy-suffix");
    let delay = if suffix_training || mode.as_deref() == Some("delayed-copy") {
        let delay: usize = std::env::args().nth(3).ok_or("delayed-copy requires a delay")?.parse()?;
        if mixed_copy && delay <= SHORT_COPY_DELAY {
            return Err("mixed-copy requires the long delay to exceed 16".into());
        }
        if delay > 512 {
            return Err("delayed-copy accepts delays from zero to 512".into());
        }
        Some(delay)
    } else {
        None
    };
    let tail_start = COPY_WIDTH + delay.unwrap_or(0);
    let copy_readout = copy_attention.then(|| AttentionReadout {
        window: NonZeroUsize::new(tail_start + COPY_WIDTH).unwrap(),
        mix: 0.5,
        rotary_base: Some(10_000.0),
    });
    let timed = mode.as_deref() == Some("prose-time");
    let limit = if timed {
        if epochs == 0 {
            return Err("prose-time requires a positive budget in milliseconds".into());
        }
        TrainingLimit::Time(Duration::from_millis(u64::try_from(epochs)?))
    } else {
        TrainingLimit::Updates(epochs)
    };
    let quality = mode.as_deref() == Some("prose-quality");
    let hybrid = mode.as_deref() == Some("prose-hybrid");
    let depth = mode.as_deref() == Some("prose-depth");
    let halting = mode.as_deref() == Some("prose-halting");
    let attention = mode.as_deref() == Some("prose-attention");
    let attention_replay = mode.as_deref() == Some("prose-attention-replay");
    let attention_segment = if attention_replay {
        let value = std::env::args().nth(4).ok_or("prose-attention-replay requires full or a segment length")?;
        if value == "full" { None } else { Some(value.parse::<NonZeroUsize>()?) }
    } else {
        None
    };
    let device_scale = mode.as_deref() == Some("prose-device-scale");
    let device_inference = mode.as_deref() == Some("prose-device-inference");
    let device = device_scale || device_inference || mode.as_deref() == Some("prose-device");
    let packed = matches!(mode.as_deref(), Some("prose-packed" | "prose-packed-bptt"));
    let dynamics = mode.as_deref() == Some("prose-dynamics");
    let spikes = mode.as_deref() == Some("prose-spikes");
    let structure = mode.as_deref() == Some("prose-structure");
    let bias = mode.as_deref() == Some("prose-bias");
    let memory = mode.as_deref() == Some("prose-memory");
    let compact_synapses = mode.as_deref() == Some("prose-compact-synapses");
    #[cfg(not(feature = "checkpoint"))]
    if compact_synapses {
        return Err("prose-compact-synapses requires the checkpoint feature".into());
    }
    #[cfg(feature = "checkpoint")]
    let archive_dir = if compact_synapses {
        Some(std::path::PathBuf::from(
            std::env::args_os().nth(4).ok_or("prose-compact-synapses requires an archive directory")?,
        ))
    } else {
        None
    };
    #[cfg(feature = "checkpoint")]
    let cuda_aggregation = if compact_synapses {
        match std::env::args().nth(5).as_deref() {
            None => false,
            Some("cuda") if cfg!(feature = "cuda") => true,
            _ => return Err("select cuda with both checkpoint and cuda features enabled".into()),
        }
    } else {
        false
    };
    let top_k = mode.as_deref() == Some("prose-synapses-top-k");
    let round_synapses = top_k || mode.as_deref() == Some("prose-synapses-int8");
    let int8 = round_synapses || mode.as_deref() == Some("prose-int8");
    let explicit_context = mode.as_deref() == Some("prose-context");
    let context = if explicit_context || device {
        let context = std::env::args().nth(4).map(|length| length.parse()).transpose()?;
        if explicit_context && context.is_none() {
            return Err("prose-context requires 48, 128, or 512".into());
        }
        if context.is_some_and(|length| !matches!(length, 48 | 128 | 512)) {
            return Err("select a prose context of 48, 128, or 512".into());
        }
        context.or(device_inference.then_some(512))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let device_window = if device {
        std::env::args().nth(5).map(|width| width.parse::<NonZeroUsize>()).transpose()?
            .unwrap_or(NonZeroUsize::new(if device_inference { 512 } else { 8 }).unwrap())
    } else {
        NonZeroUsize::new(8).unwrap()
    };
    #[cfg(feature = "cuda")]
    let cuda_workers = if device {
        std::env::args().nth(6).map(|workers| workers.parse::<NonZeroUsize>()).transpose()?
    } else {
        None
    };
    let replay = mode.as_deref() == Some("prose-replay");
    let windowed = replay || mode.as_deref() == Some("prose-truncated");
    let window = if windowed {
        let value = std::env::args().nth(4).ok_or("the BPTT window benchmark requires a positive size or full")?;
        if value == "full" { None } else { Some(value.parse::<NonZeroUsize>()?) }
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    if device || packed {
        return Err("the device and packed benchmarks require the cuda feature".into());
    }
    let edge_budget_validated = mode.as_deref() == Some("prose-edge-budget-validated");
    let edge_budget_time = edge_budget_validated || mode.as_deref() == Some("prose-edge-budget-time");
    let edge_budget = edge_budget_time || mode.as_deref() == Some("prose-edge-budget");
    let edge_training = if edge_budget_time {
        if epochs == 0 {
            return Err("timed edge-budget comparison requires a positive duration in milliseconds".into());
        }
        TrainingLimit::Time(Duration::from_millis(u64::try_from(epochs)?))
    } else {
        TrainingLimit::Updates(epochs)
    };
    let prose = edge_budget || timed || quality || hybrid || depth || halting || attention || attention_replay || device || packed || dynamics || spikes || structure || bias || memory || windowed || int8 || compact_synapses || context.is_some() || mode.as_deref() == Some("prose");
    let (mut train, mut test, vocabulary) = if prose {
        let path = std::env::args()
            .nth(3)
            .ok_or("prose mode requires a UTF-8 input file")?;
        let (train, test) = prose_data(&std::fs::read_to_string(path)?)?;
        (train, test, PROSE_VOCABULARY)
    } else {
        let (train, test) = if mixed_copy {
            mixed_delay_copy_data(delay.expect("mixed copy requires a long delay"))
        } else {
            delay.map_or_else(data, delayed_copy_data)
        };
        (train, test, VOCABULARY)
    };
    if (hybrid || depth || halting || attention || attention_replay || device || packed || dynamics || spikes || structure || bias || memory || windowed || int8 || compact_synapses || context.is_some()) && epochs == 0 {
        return Err("prose ablations require at least one update".into());
    }
    if let Some(context) = context.or((windowed || attention_replay).then_some(512)) {
        for split in [&mut train, &mut test] {
            let tokens: Vec<_> = split.iter().flatten().copied().collect();
            *split = tokens.chunks(context).map(<[usize]>::to_vec).collect();
        }
    }
    let validation = quality.then(|| train.split_off(PROSE_TRAIN_BLOCKS - 8));
    let target = validation
        .as_ref()
        .map(|validation| unigram_loss(&train, validation, vocabulary));
    if let Some(target) = target {
        eprintln!("validation target {target:.6}, checked every {VALIDATION_INTERVAL} updates");
    }
    let test_tokens = test
        .iter()
        .map(|sequence| sequence.len() - 1)
        .sum::<usize>();
    eprintln!(
        "{}; {} train and {} held-out sequences; smoothed bigram reference loss {:.6}",
        if prose {
            format!("prose width up to {}, contiguous split", train[0].len())
        } else if mixed_copy {
            format!("copy width {COPY_WIDTH}, mixed delays {SHORT_COPY_DELAY} and {}, split seed {SPLIT_SEED}", delay.unwrap())
        } else {
            format!("copy width {COPY_WIDTH}, delay {}, split seed {SPLIT_SEED}", delay.unwrap_or(0))
        },
        train.len(),
        test.len(),
        bigram_loss(&train, validation.as_deref().unwrap_or(&test), vocabulary),
    );
    if edge_budget {
        let selection = if edge_budget_validated { ",selected_updates,validation_loss" } else { "" };
        println!("architecture,seed,nerva_edge_budget,neurons,degree,steps,synapses,neuron_updates,parameters,updates,test_predictions,test_loss,train_seconds,test_tokens_per_second,transformer_width,transformer_hidden{selection}");
    } else if compact_synapses {
        #[cfg(feature = "checkpoint")]
        if cuda_aggregation {
            println!("seed,neurons,updates,test_predictions,host_path_amplitude_bytes,device_path_host_amplitude_bytes,host_loss,device_loss,host_tokens_per_second,device_tokens_per_second");
        } else {
            println!("seed,neurons,updates,test_predictions,dense_amplitude_bytes,compact_amplitude_bytes,dense_loss,compact_loss,dense_tokens_per_second,compact_tokens_per_second");
        }
    } else if int8 {
        let kind = if round_synapses { "synapse" } else { "matrix" };
        let margin = if top_k { ",changed_gate_positions,max_activity_delta,max_feature_delta,max_coordinate_readout_budget,coordinate_margin_passes,centered_activity_margin_passes" } else if round_synapses { ",max_feature_delta,margin_passes,pairwise_margin_passes,backbone_gain,backbone_step_error,backbone_max_activity_budget,backbone_max_activity_delta,backbone_margin_passes,probed_max_activity_budget,probed_margin_passes,max_coordinate_readout_budget,coordinate_margin_passes,centered_activity_margin_passes" } else { "" };
        println!("seed,neurons,parameters,updates,fp32_{kind}_bytes,int8_{kind}_bytes,test_tokens,same_top1,max_logit_delta,fp32_test_loss,int8_test_loss,fp32_test_tokens_per_second,int8_test_tokens_per_second{margin}");
    } else if windowed {
        println!("seed,neurons,parameters,updates,window,train_predictions,test_predictions,test_loss,train_seconds");
    } else if bias || memory {
        let extra = if memory { ",contraction_bound" } else { "" };
        println!("seed,neurons,updates,policy,trainable_parameters,offsets,offset_l2,test_loss,train_seconds{extra}");
    } else if structure {
        println!("seed,initial_neurons,updates,policy,final_neurons,initial_edges,final_edges,created_edges,removed_edges,final_parameters,test_loss,train_seconds");
    } else if spikes {
        println!("seed,neurons,parameters,updates,drive_multiplier,embedding_scale,test_loss,train_spikes,test_spikes,train_seconds");
    } else if dynamics {
        println!("seed,neurons,variant,parameters,updates,test_loss,train_seconds,test_tokens_per_second");
    } else if packed {
        println!("seed,neurons,parameters,updates,device,lanes,test_loss,train_seconds,test_tokens_per_second");
    } else if device_inference {
        println!("seed,neurons,updates,context,window,test_predictions,cpu_loss,cuda_loss,cpu_tokens_per_second,cuda_tokens_per_second");
    } else if device {
        println!("seed,neurons,parameters,updates,readout,device,test_loss,train_seconds,test_tokens_per_second");
    } else if attention_replay {
        println!("seed,neurons,parameters,updates,segment,test_loss,train_seconds");
    } else if attention {
        println!("seed,neurons,parameters,updates,window,rope,test_loss,train_seconds,test_tokens_per_second");
    } else if halting {
        println!("seed,neurons,parameters,updates,policy,tolerance,test_loss,mean_test_steps,fraction_at_limit,train_seconds,test_tokens_per_second");
    } else if depth {
        println!("seed,neurons,parameters,updates,iterations,edge_visits_per_token,train_loss,test_loss,train_seconds");
    } else if hybrid {
        println!("seed,neurons,parameters,updates,local_learning_rate,train_loss,test_loss,train_seconds");
    } else {
        println!(
            "architecture,seed,{},width_or_neurons,feed_forward_width,parameters,train_loss,test_loss,{},test_perplexity,train_seconds,test_tokens_per_second{}",
            if timed || quality {
                "updates"
            } else {
                "epochs"
            },
            if prose {
                "test_tail_loss"
            } else {
                "test_copy_loss"
            },
            if quality {
                ",validation_loss,target_loss,reached"
            } else {
                ""
            },
        );
    }
    for (neurons, seed) in sizes
        .iter()
        .copied()
        .flat_map(|neurons| SEEDS.map(|seed| (neurons, seed)))
    {
        if edge_budget {
            compare_edge_budget(neurons, seed, vocabulary, edge_training, edge_budget_validated, &train, &test)?;
            continue;
        }
        if spikes {
            compare_spike_drive(neurons as usize, vocabulary, seed, epochs, &train, &test)?;
            continue;
        }
        let mut nerva = if neurons > 0 {
            TokenModel::from_size_with_seed(
                ModelSize {
                    neurons,
                    layers: 4,
                    degree: 8,
                    steps: 4,
                    context_length: train[0].len() as u64,
                    vocabulary_size: vocabulary as u64,
                },
                seed,
            )?
            .into_model()
        } else {
            let config = TokenConfig {
                connections_per_neuron: Some(4),
                backbone_learning_rate: 0.003,
                head_learning_rate: 0.01,
                seed,
                ..TokenConfig::default()
            };
            let mut model = TokenModel::new(vocabulary, config)?;
            model.calibrate_continuous_backbone(
                ContinuousParams {
                    memory: 0.3,
                    ..ContinuousParams::default()
                },
                0.9,
                0.95,
            )?;
            model
        };
        if top_k {
            let config = TokenConfig {
                routing: nerva.config().routing.with_incoming_budget(NonZeroUsize::new(4).unwrap()),
                ..nerva.config().clone()
            };
            nerva = TokenModel::from_network(
                vocabulary,
                config,
                nerva.execution().network().clone(),
                nerva.input_ids().to_vec(),
                nerva.readout_ids().to_vec(),
                nerva.execution().continuous_params().expect("sized model uses continuous cells"),
                0.9,
            )?;
        }
        if learned_attention {
            nerva.enable_trainable_attention_scales()?;
        }
        let bias_bins = if position_bias {
            let bins = copy_readout.expect("position bias uses attention").window;
            if position_prior {
                let mut initial_bias = vec![0.0; bins.get()];
                // Prediction at tail_start + i retrieves payload row i.
                initial_bias[tail_start] = 12.0;
                nerva.initialize_attention_relative_bias(initial_bias)?;
            } else {
                nerva.enable_trainable_attention_relative_bias(bins)?;
            }
            bins.get()
        } else {
            0
        };
        let config = nerva.config();
        let parameters = nerva.execution().edges().len()
            + vocabulary * (config.embedding_dim + config.readout_width + 1)
            + 2
            + bias_bins
            + if learned_attention { 3 * config.readout_width } else { 0 };
        #[cfg(feature = "checkpoint")]
        if let Some(directory) = &archive_dir {
            compare_compact_synapse_inference(nerva, seed, neurons, epochs, &train, &test, directory, cuda_aggregation)?;
            continue;
        }
        if int8 {
            compare_quantized_readout(&mut nerva, seed, neurons, parameters, epochs, &train, &test, round_synapses)?;
            continue;
        }
        if windowed {
            compare_bptt_window(&mut nerva, seed, neurons, parameters, epochs, &train, &test, window, replay)?;
            continue;
        }
        if bias || memory {
            compare_cell_offsets(&nerva, seed, neurons, parameters, epochs, &train, &test, memory)?;
            continue;
        }
        if structure {
            compare_structure(&nerva, seed, neurons, parameters, epochs, &train, &test)?;
            continue;
        }
        if dynamics {
            compare_dynamics(&nerva, seed, neurons, parameters, epochs, &train, &test)?;
            continue;
        }
        #[cfg(feature = "cuda")]
        if packed {
            packed_readout_comparison(
                &nerva, seed, neurons, parameters, epochs, &train, &test,
                mode.as_deref() == Some("prose-packed-bptt"),
            )?;
            continue;
        }
        #[cfg(feature = "cuda")]
        if device_inference {
            device_inference_comparison(&mut nerva, seed, neurons, epochs, &train, &test, device_window)?;
            continue;
        }
        #[cfg(feature = "cuda")]
        if device {
            device_readout_comparison(&nerva, seed, neurons, parameters, epochs, &train, &test, device_window, cuda_workers, device_scale)?;
            continue;
        }
        if attention_replay {
            nerva.use_readout_normalization(nerva_token::ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
            let options = AttentionReadout {
                window: NonZeroUsize::new(72).unwrap(),
                mix: 0.5,
                rotary_base: Some(10_000.0),
            };
            let (_, seconds) = train_until(limit, || {
                if let Some(segment) = attention_segment {
                    nerva.train_batch_with_attention_checkpointed(&train, options, 0, segment)?;
                } else {
                    nerva.train_batch_with_attention(&train, options)?;
                }
                Ok(())
            })?;
            let loss = token_scores_with_attention(&mut nerva, &test, Some(options))?.loss;
            let segment = attention_segment.map_or_else(|| "full".to_owned(), |segment| segment.to_string());
            println!("{seed},{neurons},{parameters},{epochs},{segment},{loss:.6},{seconds:.6}");
            continue;
        }
        if attention {
            let checkpoint = nerva.training_checkpoint()?;
            for (window, rope) in [(0, false), (8, false), (8, true), (16, true)] {
                let readout = NonZeroUsize::new(window).map(|window| AttentionReadout {
                    window,
                    mix: 0.5,
                    rotary_base: rope.then_some(10_000.0),
                });
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let (_, seconds) = train_until(limit, || {
                    match readout {
                        Some(options) => model.train_batch_with_attention(&train, options)?,
                        None => model.train_batch_through_sequence(&train, None, None)?,
                    };
                    Ok(())
                })?;
                let start = Instant::now();
                let mut loss = 0.0;
                for _ in 0..EVALUATIONS {
                    loss = token_scores_with_attention(&mut model, &test, readout)?.loss;
                }
                let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
                println!("{seed},{neurons},{parameters},{epochs},{window},{rope},{loss:.6},{seconds:.6},{speed:.0}");
            }
            continue;
        }
        if halting {
            let checkpoint = nerva.training_checkpoint()?;
            for (policy, tolerance) in [
                ("fixed2", None),
                ("fixed4", None),
                ("convergence", Some(0.02)),
                ("convergence", Some(0.05)),
                ("convergence", Some(0.1)),
            ] {
                let snapshot = checkpoint.clone().with_iteration_depth(if policy == "fixed2" { 2 } else { 4 })?;
                let mut model = TokenModel::from_checkpoint(&snapshot)?;
                if let Some(tolerance) = tolerance {
                    model.use_halting(HaltingConfig::convergence(1, 4, tolerance))?;
                }
                let (_, seconds) = train_until(limit, || {
                    model.train_batch_through_sequence(&train, None, None).map(|_| ())
                })?;
                let start = Instant::now();
                let mut scores = token_scores(&mut model, &test)?;
                for _ in 1..EVALUATIONS {
                    scores = token_scores(&mut model, &test)?;
                }
                let speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
                let tolerance = tolerance.map_or_else(String::new, |value| value.to_string());
                println!(
                    "{seed},{neurons},{parameters},{epochs},{policy},{tolerance},{:.6},{:.6},{:.6},{seconds:.6},{speed:.0}",
                    scores.loss, scores.mean_steps, scores.fraction_at_limit,
                );
            }
            continue;
        }
        if depth {
            let checkpoint = nerva.training_checkpoint()?;
            for steps in [1, 2, 4, 8] {
                let snapshot = checkpoint.clone().with_iteration_depth(steps)?;
                let mut model = TokenModel::from_checkpoint(&snapshot)?;
                let edge_visits = model.execution().edges().len() as u128 * u128::from(steps);
                let (_, seconds) = train_until(limit, || {
                    model.train_batch_through_sequence(&train, None, None).map(|_| ())
                })?;
                let (train_loss, _) = token_loss(&mut model, &train)?;
                let (test_loss, _) = token_loss(&mut model, &test)?;
                println!("{seed},{neurons},{parameters},{epochs},{steps},{edge_visits},{train_loss:.6},{test_loss:.6},{seconds:.6}");
            }
            continue;
        }
        if hybrid {
            let checkpoint = nerva.training_checkpoint()?;
            for rate in [0.0, 0.001, 0.01] {
                let mut model = TokenModel::from_checkpoint(&checkpoint)?;
                let start = Instant::now();
                for _ in 0..epochs {
                    if rate == 0.0 {
                        model.train_batch_through_sequence(&train, None, None)?;
                    } else {
                        model.train_batch_hybrid(&train, LocalOja { learning_rate: rate })?;
                    }
                }
                let seconds = start.elapsed().as_secs_f64();
                let (train_loss, _) = token_loss(&mut model, &train)?;
                let (test_loss, _) = token_loss(&mut model, &test)?;
                println!("{seed},{neurons},{parameters},{epochs},{rate},{train_loss:.6},{test_loss:.6},{seconds:.6}");
            }
            continue;
        }
        let width = (2..=64)
            .step_by(2)
            .min_by_key(|width| {
                Transformer::parameters(*width, 2 * *width, vocabulary).abs_diff(parameters)
            })
            .unwrap();
        let feed_forward = (width..=4 * width)
            .min_by_key(|hidden| {
                (
                    Transformer::parameters(width, *hidden, vocabulary).abs_diff(parameters),
                    hidden.abs_diff(2 * width),
                )
            })
            .unwrap();
        let (width, feed_forward) = if neurons > 0 {
            matched_transformer_shape(parameters, vocabulary)
        } else {
            (width, feed_forward)
        };
        let mut transformer = Transformer::new(width, feed_forward, vocabulary, seed)?;
        let token_update = |model: &mut TokenModel| -> TokenResult<()> {
            if let Some(readout) = copy_readout {
                if let Some(workers) = attention_workers {
                    model.train_batch_with_attention_parallel(
                        &train, readout, tail_start, separate_bias_rate, workers,
                    )?;
                } else if let Some(rate) = separate_bias_rate {
                    model.train_batch_with_attention_on_suffix_and_bias_rate(
                        &train, readout, tail_start, rate,
                    )?;
                } else {
                    model.train_batch_with_attention_on_suffix(&train, readout, tail_start)?;
                }
            } else if suffix_training {
                model.train_batch_supervised_suffix(&train, tail_start)?;
            } else if through_sequence {
                model.train_batch_through_sequence(&train, None, None)?;
            } else {
                model.train_batch(&train)?;
            }
            Ok(())
        };
        let transformer_update = |model: &mut Transformer| {
            if suffix_training {
                model.train_suffix(&train, tail_start)
            } else {
                model.train(&train)
            }.map(|_| ())
        };
        let (
            nerva_updates,
            token_training,
            token_quality,
            transformer_updates,
            transformer_training,
            transformer_quality,
        ) = if let (Some(validation), Some(target)) = (&validation, target) {
            let (nu, nt, nl) =
                train_to_quality(&mut nerva, epochs, target, token_update, |model| {
                    Ok(token_loss(model, validation)?.0)
                })?;
            let (tu, tt, tl) = train_to_quality(
                &mut transformer,
                epochs,
                target,
                transformer_update,
                |model| Ok(model.evaluate(validation)?.0),
            )?;
            let fields = |loss: f64| format!(",{loss:.6},{target:.6},{}", loss <= target);
            (nu, nt, fields(nl), tu, tt, fields(tl))
        } else {
            let (nu, nt) = train_until(limit, || token_update(&mut nerva))?;
            let (tu, tt) = train_until(limit, || transformer_update(&mut transformer))?;
            (nu, nt, String::new(), tu, tt, String::new())
        };

        let token_train_loss = token_scores_with_attention(&mut nerva, &train, copy_readout)?.loss;
        let (transformer_train_loss, _) = transformer.evaluate(&train)?;
        let mut token_test = (0.0, 0.0);
        let mut transformer_test = (0.0, 0.0);
        let start = Instant::now();
        for _ in 0..EVALUATIONS {
            let scores = token_scores_with_tail(&mut nerva, &test, copy_readout, tail_start)?;
            token_test = (scores.loss, scores.tail_loss);
        }
        let token_speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();
        let start = Instant::now();
        for _ in 0..EVALUATIONS {
            transformer_test = transformer.evaluate_with_tail(&test, tail_start)?;
        }
        let transformer_speed = (EVALUATIONS * test_tokens) as f64 / start.elapsed().as_secs_f64();

        let (token_test_loss, token_copy_loss) = token_test;
        if let (Some(file), Some(options), Some(rate)) =
            (&mut bias_diagnostics, copy_readout, separate_bias_rate)
        {
            use std::io::Write;
            let bias = nerva.attention_relative_bias().to_vec();
            let peak_distance = (0..bias.len()).max_by(|&a, &b| bias[a].total_cmp(&bias[b]))
                .ok_or("position bias diagnostics require a bias table")?;
            let mut ablated = TokenModel::from_checkpoint(&nerva.training_checkpoint()?)?;
            ablated.initialize_attention_relative_bias(vec![0.0; bias.len()])?;
            let delay = delay.expect("position bias diagnostics use delayed copy");
            let groups = if mixed_copy {
                let (long, short) = test.split_at(test.len() / 2);
                vec![(delay, long), (SHORT_COPY_DELAY, short)]
            } else {
                vec![(delay, test.as_slice())]
            };
            for (delay, group) in groups {
                let expected_distance = COPY_WIDTH + delay;
                let peak_other = bias.iter().enumerate()
                    .filter_map(|(distance, &value)| (distance != expected_distance).then_some(value))
                    .max_by(f32::total_cmp).ok_or("position bias diagnostics require another distance")?;
                let trained_bias = bias[expected_distance];
                let copy_loss = if mixed_copy {
                    token_scores_with_tail(&mut nerva, group, Some(options), tail_start)?.tail_loss
                } else {
                    token_copy_loss
                };
                let ablated_loss =
                    token_scores_with_tail(&mut ablated, group, Some(options), tail_start)?.tail_loss;
                writeln!(
                    file,
                    "{seed},{delay},{nerva_updates},{rate},{expected_distance},{peak_distance},{trained_bias:.8},{peak_other:.8},{copy_loss:.6},{ablated_loss:.6}",
                )?;
            }
        }
        let (transformer_test_loss, transformer_copy_loss) = transformer_test;
        println!(
            "{architecture},{seed},{nerva_updates},{},,{parameters},{token_train_loss:.6},{token_test_loss:.6},{token_copy_loss:.6},{:.6},{token_training:.6},{token_speed:.0}{token_quality}",
            nerva.execution().neuron_ids().len(),
            token_test_loss.exp(),
        );
        println!(
            "transformer,{seed},{transformer_updates},{width},{feed_forward},{},{transformer_train_loss:.6},{transformer_test_loss:.6},{transformer_copy_loss:.6},{:.6},{transformer_training:.6},{transformer_speed:.0}{transformer_quality}",
            Transformer::parameters(width, feed_forward, vocabulary),
            transformer_test_loss.exp(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delayed_copy_preserves_payload_split_and_suffix_alignment() {
        let (original_train, original_test) = data();
        let (train, test) = delayed_copy_data(16);
        for (original, delayed) in original_train.iter().chain(&original_test).zip(train.iter().chain(&test)) {
            assert_eq!(&delayed[..COPY_WIDTH], &original[..COPY_WIDTH]);
            assert_eq!(&delayed[COPY_WIDTH..COPY_WIDTH + 17], &[3; 17]);
            assert_eq!(&delayed[COPY_WIDTH + 17..], &original[..COPY_WIDTH]);
            let tail_start = COPY_WIDTH + 16;
            for (position, pair) in delayed.windows(2).enumerate().skip(tail_start) {
                assert_eq!(pair[1], delayed[position - tail_start]);
            }
        }
    }

    #[test]
    fn mixed_delay_copy_aligns_targets_and_keeps_payloads_across_the_same_split() {
        let long_delay = 64;
        let (train, test) = mixed_delay_copy_data(long_delay);
        let target_start = COPY_WIDTH + long_delay + 1;
        let mut payloads = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
        for ((split, expected_len), payloads) in [(&train, 120), (&test, 42)]
            .into_iter().zip(&mut payloads)
        {
            assert_eq!(split.len(), expected_len);
            let half = split.len() / 2;
            for (long, short) in split[..half].iter().zip(&split[half..]) {
                let payload = &long[target_start..];
                assert_eq!(long.len(), short.len());
                assert_eq!(payload, &short[target_start..]);
                assert_eq!(&long[..COPY_WIDTH], payload);
                let offset = long_delay - SHORT_COPY_DELAY;
                assert_eq!(&short[offset..offset + COPY_WIDTH], payload);
                assert!(short[..offset].iter().all(|&token| token == 3));
                assert!(payloads.insert(payload.to_vec()));
            }
        }
        assert!(payloads[0].is_disjoint(&payloads[1]));
    }

    #[test]
    fn training_limits_count_only_completed_updates() -> TokenResult<()> {
        let mut calls = 0;
        let (updates, _) = train_until(TrainingLimit::Updates(3), || {
            calls += 1;
            Ok(())
        })?;
        assert_eq!((calls, updates), (3, 3));
        let (updates, _) = train_until(TrainingLimit::Time(Duration::ZERO), || {
            panic!("exhausted budget must not start an update")
        })?;
        assert_eq!(updates, 0);
        Ok(())
    }

    #[test]
    fn quality_limit_uses_validation_intervals_and_reports_unreached_caps() -> TokenResult<()> {
        let mut model = 0;
        let update = |model: &mut usize| {
            *model += 1;
            Ok(())
        };
        let evaluate = |model: &mut usize| Ok(20.0 - *model as f64);
        let (updates, _, loss) = train_to_quality(&mut model, 13, 12.0, update, evaluate)?;
        assert_eq!((updates, loss), (10, 10.0));
        model = 0;
        let (updates, _, loss) = train_to_quality(&mut model, 7, 0.0, update, evaluate)?;
        assert_eq!((updates, loss), (7, 13.0));
        Ok(())
    }

    #[test]
    fn prose_split_keeps_held_out_characters_out_of_training() -> TokenResult<()> {
        let training_length = PROSE_WIDTH * PROSE_TRAIN_BLOCKS;
        let test_length = PROSE_WIDTH * PROSE_TEST_BLOCKS;
        let text = "A".repeat(training_length) + &"b".repeat(test_length);
        let (training, test) = prose_data(&text)?;
        assert_eq!(training, vec![vec![0; PROSE_WIDTH]; PROSE_TRAIN_BLOCKS]);
        assert_eq!(test, vec![vec![1; PROSE_WIDTH]; PROSE_TEST_BLOCKS]);
        assert!(prose_data("too short").is_err());
        Ok(())
    }
}
