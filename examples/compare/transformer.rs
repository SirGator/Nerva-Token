//! Single-block pre-norm causal Transformer reference for the comparison.

use std::ops::Range;

use nerva::{
    compute::tensor::{
        attention::{Attention, AttentionMask},
        normalization::Normalization,
        positions::{rotary, rotary_backward},
    },
    training::{AdamW, Gradients, Optimizer, ParameterBuffers},
};
use nerva_token::{SamplingOptions, SplitMix64, TokenResult};

const EPSILON: f32 = 1e-5;
const ROPE_BASE: f64 = 10_000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeedForward {
    #[default]
    Relu,
    SwiGlu,
}

impl FeedForward {
    pub fn projections(self) -> usize {
        match self {
            Self::Relu => 2,
            Self::SwiGlu => 3,
        }
    }
}

#[derive(Clone)]
pub struct Transformer {
    width: usize,
    feed_forward: usize,
    vocabulary: usize,
    layout: Layout,
    weights: ParameterBuffers,
    optimizer: AdamW,
    unit_scale: Vec<f32>,
    #[cfg(feature = "cuda")]
    cuda_linear: Option<std::sync::Arc<nerva::compute::cuda::CudaLinear>>,
}

#[derive(Clone)]
struct Layout {
    embedding: Range<usize>,
    query: Range<usize>,
    key: Range<usize>,
    value: Range<usize>,
    attention: Range<usize>,
    expand: Range<usize>,
    gate: Option<Range<usize>>,
    contract: Range<usize>,
    head: Range<usize>,
    bias: Range<usize>,
}

impl Layout {
    fn new(width: usize, feed_forward: usize, vocabulary: usize, kind: FeedForward) -> Self {
        let mut next = 0;
        let mut take = |count| {
            let start = next;
            next += count;
            start..next
        };
        Self {
            embedding: take(vocabulary * width),
            query: take(width * width),
            key: take(width * width),
            value: take(width * width),
            attention: take(width * width),
            expand: take(feed_forward * width),
            gate: (kind.projections() == 3).then(|| take(feed_forward * width)),
            contract: take(feed_forward * width),
            head: take(vocabulary * width),
            bias: take(vocabulary),
        }
    }
}

impl Transformer {
    pub fn parameters(width: usize, feed_forward: usize, vocabulary: usize) -> usize {
        Self::parameters_for(width, feed_forward, vocabulary, FeedForward::Relu)
    }

    pub fn parameters_for(width: usize, feed_forward: usize, vocabulary: usize, kind: FeedForward) -> usize {
        Layout::new(width, feed_forward, vocabulary, kind).bias.end
    }

    pub fn new(
        width: usize,
        feed_forward: usize,
        vocabulary: usize,
        seed: u64,
    ) -> TokenResult<Self> {
        Self::with_learning_rate(width, feed_forward, vocabulary, seed, 0.003)
    }

    pub fn with_learning_rate(
        width: usize,
        feed_forward: usize,
        vocabulary: usize,
        seed: u64,
        learning_rate: f32,
    ) -> TokenResult<Self> {
        Self::with_feed_forward(width, feed_forward, vocabulary, seed, learning_rate, FeedForward::Relu)
    }

    pub fn with_feed_forward(
        width: usize,
        feed_forward: usize,
        vocabulary: usize,
        seed: u64,
        learning_rate: f32,
        kind: FeedForward,
    ) -> TokenResult<Self> {
        let optimizer = AdamW::new(learning_rate, 0.9, 0.999, 1e-8, 0.0)?;
        let layout = Layout::new(width, feed_forward, vocabulary, kind);
        let mut rng = SplitMix64::new(seed);
        let scale = (width as f32).sqrt().recip();
        let mut weights = (0..layout.bias.start)
            .map(|_| rng.range(-scale, scale))
            .collect::<Vec<_>>();
        // The bias and the positional optimizer's unused routing slots start at zero.
        weights.resize(layout.bias.end + 3, 0.0);
        Ok(Self {
            width,
            feed_forward,
            vocabulary,
            weights: ParameterBuffers::from_values(weights, layout.bias.end),
            layout,
            optimizer,
            unit_scale: vec![1.0; width],
            #[cfg(feature = "cuda")]
            cuda_linear: None,
        })
    }

    #[cfg(feature = "checkpoint")]
    #[allow(
        dead_code,
        reason = "checkpoint serialization is used by the text trainer"
    )]
    pub(super) fn checkpoint_parts(&self) -> (&[f32], &AdamW) {
        (self.weights.values(), &self.optimizer)
    }

    #[cfg(feature = "checkpoint")]
    #[allow(dead_code, reason = "checkpoint loading is used by the text trainer")]
    pub(super) fn from_checkpoint(
        width: usize,
        feed_forward: usize,
        vocabulary: usize,
        values: Vec<f32>,
        optimizer: AdamW,
        kind: FeedForward,
    ) -> TokenResult<Self> {
        let layout = Layout::new(width, feed_forward, vocabulary, kind);
        let shape = layout.bias.end + 3;
        let steps = optimizer.steps();
        let moments = if steps == 0 { 0 } else { shape };
        AdamW::new(
            optimizer.learning_rate,
            optimizer.beta1,
            optimizer.beta2,
            optimizer.epsilon,
            optimizer.weight_decay,
        )?;
        if values.len() != shape
            || values.iter().any(|value| !value.is_finite())
            || optimizer.first_moments().len() != moments
            || optimizer.second_moments().len() != moments
            || optimizer.parameter_updates().len() != moments
            || !optimizer.moment_synapse_ids().is_empty()
            || optimizer
                .first_moments()
                .iter()
                .any(|value| !value.is_finite())
            || optimizer
                .second_moments()
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || optimizer
                .parameter_updates()
                .iter()
                .any(|&count| count != steps)
        {
            return Err("invalid Transformer checkpoint parameter or optimizer state".into());
        }
        Ok(Self {
            width,
            feed_forward,
            vocabulary,
            weights: ParameterBuffers::from_values(values, layout.bias.end),
            layout,
            optimizer,
            unit_scale: vec![1.0; width],
            #[cfg(feature = "cuda")]
            cuda_linear: None,
        })
    }

    #[cfg(all(feature = "cuda", any(feature = "checkpoint", test)))]
    #[allow(dead_code, reason = "CUDA selection is configured by the text trainer")]
    pub(super) fn use_cuda(&mut self, ordinal: usize) -> TokenResult<()> {
        self.cuda_linear = Some(std::sync::Arc::new(nerva::compute::cuda::CudaLinear::new(ordinal)?));
        Ok(())
    }

    fn project(&self, input: &[f32], weights: &[f32], width: usize) -> TokenResult<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda_linear {
            return Ok(cuda.forward(input, weights, width)?);
        }
        Ok(linear(input, weights, width))
    }

    fn project_backward(
        &self, input: &[f32], weights: &[f32], width: usize, seed: &[f32], gradient: &mut [f32],
    ) -> TokenResult<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda_linear {
            return Ok(cuda.backward(input, weights, width, seed, gradient)?);
        }
        Ok(linear_backward(input, weights, width, seed, gradient))
    }

    #[allow(dead_code, reason = "learning-rate schedules are configured by the text trainer")]
    pub(super) fn set_learning_rate(&mut self, rate: f32) {
        self.optimizer.learning_rate = rate;
    }

    #[allow(dead_code, reason = "weight decay is configured by the text trainer")]
    pub(super) fn set_initial_weight_decay(&mut self, weight_decay: f32) -> TokenResult<()> {
        if self.optimizer.steps() != 0 || !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err("Transformer weight decay requires an untrained model and a finite nonnegative value".into());
        }
        self.optimizer.weight_decay = weight_decay;
        Ok(())
    }

    pub fn train(&mut self, data: &[Vec<usize>]) -> TokenResult<f64> {
        self.train_suffix(data, 0)
    }

    pub fn train_suffix(&mut self, data: &[Vec<usize>], first: usize) -> TokenResult<f64> {
        if data.is_empty() || data.iter().any(|sequence| first >= sequence.len().saturating_sub(1)) {
            return Err("each training sequence requires a supervised target".into());
        }
        let mut gradients = Gradients::zeros(self.layout.bias.end);
        let mut loss = 0.0;
        let mut tokens = 0;
        for sequence in data {
            loss += self.sequence(sequence, Some(gradients.edge_weights_mut()), first)?.1;
            tokens += sequence.len() - 1 - first;
        }
        gradients.scale(1.0 / tokens as f32);
        gradients.clip_global_norm(50.0);
        self.optimizer.step(&mut self.weights, &gradients)?;
        Ok(loss / tokens as f64)
    }

    pub fn evaluate(&self, data: &[Vec<usize>]) -> TokenResult<(f64, f64)> {
        self.evaluate_with_tail(data, super::COPY_WIDTH)
    }

    pub fn evaluate_with_tail(
        &self, data: &[Vec<usize>], tail_start: usize,
    ) -> TokenResult<(f64, f64)> {
        let workers = std::env::var("NERVA_TRANSFORMER_EVAL_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1);
        self.evaluate_with_workers(data, tail_start, workers)
    }

    fn evaluate_with_workers(
        &self, data: &[Vec<usize>], tail_start: usize, workers: usize,
    ) -> TokenResult<(f64, f64)> {
        #[cfg(feature = "cuda")]
        let workers = if self.cuda_linear.is_some() { 1 } else { workers };
        let workers = workers.clamp(1, data.len().max(1));
        let evaluate = |sequence: &Vec<usize>| self.sequence(sequence, None, tail_start);
        let mut loss = 0.0;
        let mut copy_loss = 0.0;
        let mut add_loss = |(total, suffix)| {
            loss += total;
            copy_loss += suffix;
        };
        if workers == 1 {
            for sequence in data {
                add_loss(evaluate(sequence)?);
            }
        } else {
            // Sum in document order exactly as in the serial path.
            std::thread::scope(|scope| -> TokenResult<()> {
                let tasks: Vec<_> = data.chunks(data.len().div_ceil(workers))
                    .map(|chunk| scope.spawn(move || {
                        chunk.iter().map(|sequence| evaluate(sequence).map_err(|error| error.to_string()))
                            .collect::<Result<Vec<_>, _>>()
                    }))
                    .collect();
                for task in tasks {
                    for row in task.join().map_err(|_| "Transformer evaluation worker panicked")?? {
                        add_loss(row);
                    }
                }
                Ok(())
            })?;
        }
        let tokens: usize = data.iter().map(|sequence| sequence.len() - 1).sum();
        Ok((
            loss / tokens as f64,
            copy_loss / (tokens - data.len() * tail_start) as f64,
        ))
    }

    /// Score only the requested suffix while keeping the entire causal prefix
    /// available as keys and values.
    #[allow(dead_code, reason = "suffix scoring is used by the text pilot, not every benchmark")]
    pub fn score_suffix(&self, tokens: &[usize], first_prediction: usize) -> TokenResult<f64> {
        let predictions = tokens.len().saturating_sub(1);
        if first_prediction >= predictions || tokens.iter().any(|&token| token >= self.vocabulary) {
            return Err("suffix scoring requires in-vocabulary tokens and at least one target".into());
        }
        let (_, loss) = self.sequence_impl(
            &tokens[..predictions], &tokens[1..], None, first_prediction, first_prediction, None,
        )?;
        Ok(loss / (predictions - first_prediction) as f64)
    }

    /// Generate within a capped rolling context using the same causal
    /// forward path as training. Ties use the smaller token id.
    #[allow(dead_code, reason = "decoding is used by the text pilot, not every benchmark")]
    pub fn greedy(&self, prompt: &[usize], count: usize, context: usize) -> TokenResult<Vec<usize>> {
        self.generate(prompt, count, context, |logits, _| {
            (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then_with(|| b.cmp(&a)))
                .ok_or_else(|| "missing transformer logits".into())
        })
    }

    #[allow(dead_code, reason = "sampling is used by the text pilot, not every benchmark")]
    pub fn sample(
        &self,
        prompt: &[usize],
        count: usize,
        context: usize,
        options: SamplingOptions,
        rng: &mut SplitMix64,
    ) -> TokenResult<Vec<usize>> {
        self.generate(prompt, count, context, |logits, history| {
            options.draw_from_logits(logits, history, rng)
        })
    }

    fn generate(
        &self,
        prompt: &[usize],
        count: usize,
        context: usize,
        mut choose: impl FnMut(&[f32], &[usize]) -> TokenResult<usize>,
    ) -> TokenResult<Vec<usize>> {
        if context == 0 || prompt.is_empty() || prompt.iter().any(|&token| token >= self.vocabulary) {
            return Err("decoding requires a nonempty in-vocabulary prompt and context".into());
        }
        let mut output = prompt.to_vec();
        let mut logits = Vec::new();
        for _ in 0..count {
            let input = &output[output.len().saturating_sub(context)..];
            self.sequence_impl(input, &[], None, 0, input.len() - 1, Some(&mut logits))?;
            let next = choose(&logits, &output)?;
            output.push(next);
        }
        Ok(output)
    }

    fn sequence(&self, tokens: &[usize], gradient: Option<&mut [f32]>, tail_start: usize) -> TokenResult<(f64, f64)> {
        self.sequence_impl(&tokens[..tokens.len() - 1], &tokens[1..], gradient, tail_start, 0, None)
    }

    fn sequence_impl(
        &self,
        input: &[usize],
        targets: &[usize],
        gradient: Option<&mut [f32]>,
        tail_start: usize,
        query_offset: usize,
        last_logits: Option<&mut Vec<f32>>,
    ) -> TokenResult<(f64, f64)> {
        let d = self.width;
        let feed_forward = self.feed_forward;
        let w = self.weights.values();
        let l = &self.layout;
        let norm = Normalization::RmsNorm;

        let mut embedding = Vec::new();
        for &token in input {
            let start = l.embedding.start + token * d;
            embedding.extend_from_slice(&w[start..start + d]);
        }
        let normalized = norm.forward(&embedding, &self.unit_scale, None, EPSILON)?;
        let q = rotary(
            &self.project(&normalized[query_offset * d..], &w[l.query.clone()], d)?,
            d,
            query_offset,
            ROPE_BASE,
        )?;
        let k = rotary(&self.project(&normalized, &w[l.key.clone()], d)?, d, 0, ROPE_BASE)?;
        let v = self.project(&normalized, &w[l.value.clone()], d)?;
        let attention =
            Attention::forward(&q, &k, &v, d, d, AttentionMask::Causal { query_offset })?;
        let mut hidden = self.project(attention.output(), &w[l.attention.clone()], d)?;
        add(&mut hidden, &embedding[query_offset * d..]);

        let normalized_hidden = norm.forward(&hidden, &self.unit_scale, None, EPSILON)?;
        let expanded = self.project(&normalized_hidden, &w[l.expand.clone()], d)?;
        let gating = l.gate.as_ref()
            .map(|range| self.project(&normalized_hidden, &w[range.clone()], d))
            .transpose()?;
        let activation: Vec<f32> = if let Some(gating) = &gating {
            expanded.iter().zip(gating).map(|(&value, &gate)| value * silu(gate)).collect()
        } else {
            expanded.iter().map(|value| value.max(0.0)).collect()
        };
        let mut state = self.project(&activation, &w[l.contract.clone()], feed_forward)?;
        add(&mut state, &hidden);
        let mut logits = self.project(&state, &w[l.head.clone()], d)?;
        if let Some(last) = last_logits {
            add(&mut logits, &w[l.bias.clone()]);
            *last = logits;
            return Ok((0.0, 0.0));
        }

        let mut loss = 0.0_f64;
        let mut copy_loss = 0.0_f64;
        for (position, (row, &target)) in logits
            .chunks_exact_mut(self.vocabulary)
            .zip(&targets[query_offset..])
            .enumerate()
        {
            add(row, &w[l.bias.clone()]);
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let logit = row[target];
            for v in row.iter_mut() {
                *v = (*v - max).exp();
            }
            let sum = row.iter().sum::<f32>();
            let token_loss = f64::from(max - logit + sum.ln());
            loss += token_loss;
            if position + query_offset >= tail_start {
                copy_loss += token_loss;
            }
            if gradient.is_some() && position + query_offset < tail_start {
                row.fill(0.0);
            } else {
                for v in row.iter_mut() {
                    *v /= sum;
                }
                row[target] -= 1.0;
            }
        }
        if let Some(g) = gradient {
            for row in logits.chunks_exact(self.vocabulary) {
                add(&mut g[l.bias.clone()], row);
            }
            let state_seed = self.project_backward(
                &state,
                &w[l.head.clone()],
                d,
                &logits,
                &mut g[l.head.clone()],
            )?;
            let mut expansion_seed = self.project_backward(
                &activation,
                &w[l.contract.clone()],
                feed_forward,
                &state_seed,
                &mut g[l.contract.clone()],
            )?;
            let gate_seed = if let Some(gating) = &gating {
                Some(expansion_seed.iter_mut().zip(&expanded).zip(gating)
                    .map(|((seed, &value), &gate)| {
                        let sigmoid = sigmoid(gate);
                        let gate_gradient = *seed * value * sigmoid * (1.0 + gate * (1.0 - sigmoid));
                        *seed *= gate * sigmoid;
                        gate_gradient
                    }).collect::<Vec<_>>())
            } else {
                for (seed, &pre_activation) in expansion_seed.iter_mut().zip(&expanded) {
                    if pre_activation <= 0.0 {
                        *seed = 0.0;
                    }
                }
                None
            };
            let mut normalized_seed = self.project_backward(
                &normalized_hidden,
                &w[l.expand.clone()],
                d,
                &expansion_seed,
                &mut g[l.expand.clone()],
            )?;
            if let (Some(range), Some(gate_seed)) = (&l.gate, gate_seed) {
                add(&mut normalized_seed, &self.project_backward(
                    &normalized_hidden, &w[range.clone()], d, &gate_seed, &mut g[range.clone()],
                )?);
            }
            let mut hidden_seed = norm
                .backward(&hidden, &self.unit_scale, None, EPSILON, &normalized_seed)?
                .input;
            add(&mut hidden_seed, &state_seed);

            let attention_seed = self.project_backward(
                attention.output(),
                &w[l.attention.clone()],
                d,
                &hidden_seed,
                &mut g[l.attention.clone()],
            )?;
            let seeds = attention.backward(&attention_seed)?;
            let q_seed = rotary_backward(&seeds.query, d, 0, ROPE_BASE)?;
            let k_seed = rotary_backward(&seeds.key, d, 0, ROPE_BASE)?;
            let mut normalized_seed = self.project_backward(
                &normalized,
                &w[l.query.clone()],
                d,
                &q_seed,
                &mut g[l.query.clone()],
            )?;
            add(
                &mut normalized_seed,
                &self.project_backward(
                    &normalized,
                    &w[l.key.clone()],
                    d,
                    &k_seed,
                    &mut g[l.key.clone()],
                )?,
            );
            add(
                &mut normalized_seed,
                &self.project_backward(
                    &normalized,
                    &w[l.value.clone()],
                    d,
                    &seeds.value,
                    &mut g[l.value.clone()],
                )?,
            );
            let mut embedding_seed = norm
                .backward(
                    &embedding,
                    &self.unit_scale,
                    None,
                    EPSILON,
                    &normalized_seed,
                )?
                .input;
            add(&mut embedding_seed, &hidden_seed);
            for (row, &token) in embedding_seed.chunks_exact(d).zip(input) {
                let start = l.embedding.start + token * d;
                add(&mut g[start..start + d], row);
            }
        }
        Ok((loss, copy_loss))
    }
}

// Keep each block of output weights hot while visiting the input rows.
const LINEAR_OUTPUT_BLOCK: usize = 32;

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn linear(input: &[f32], weights: &[f32], width: usize) -> Vec<f32> {
    let output_width = weights.len() / width;
    let mut output = vec![0.0; input.len() / width * output_width];
    for (block, weights) in weights.chunks(width * LINEAR_OUTPUT_BLOCK).enumerate() {
        let start = block * LINEAR_OUTPUT_BLOCK;
        let end = start + weights.len() / width;
        for (row, output_row) in input.chunks_exact(width).zip(output.chunks_exact_mut(output_width))
        {
            for (value, weight) in output_row[start..end]
                .iter_mut()
                .zip(weights.chunks_exact(width))
            {
                *value = row.iter().zip(weight).map(|(x, w)| x * w).sum();
            }
        }
    }
    output
}

fn linear_backward(
    input: &[f32],
    weights: &[f32],
    width: usize,
    seed: &[f32],
    gradient: &mut [f32],
) -> Vec<f32> {
    let mut input_seed = vec![0.0; input.len()];
    let output_width = weights.len() / width;
    let block_width = width * LINEAR_OUTPUT_BLOCK;
    for (block, (weights, gradient)) in weights
        .chunks(block_width)
        .zip(gradient.chunks_mut(block_width))
        .enumerate()
    {
        let start = block * LINEAR_OUTPUT_BLOCK;
        let end = start + weights.len() / width;
        for ((row, row_seed), input_gradient) in input
            .chunks_exact(width)
            .zip(seed.chunks_exact(output_width))
            .zip(input_seed.chunks_exact_mut(width))
        {
            for ((weight, dw), &delta) in weights
                .chunks_exact(width)
                .zip(gradient.chunks_exact_mut(width))
                .zip(&row_seed[start..end])
            {
                for ((dx, dw), (&x, &w)) in input_gradient
                    .iter_mut()
                    .zip(dw)
                    .zip(row.iter().zip(weight))
                {
                    *dx += delta * w;
                    *dw += delta * x;
                }
            }
        }
    }
    input_seed
}

fn add(values: &mut [f32], delta: &[f32]) {
    debug_assert_eq!(values.len(), delta.len());
    for (value, delta) in values.iter_mut().zip(delta) {
        *value += delta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformer_parallel_evaluation_preserves_document_order() -> TokenResult<()> {
        let model = Transformer::new(4, 8, 4, 7)?;
        let windows = vec![vec![0, 1, 2, 0], vec![2, 1, 0], vec![3, 0, 2, 1, 1]];
        assert_eq!(
            model.evaluate_with_workers(&windows, 1, 1)?,
            model.evaluate_with_workers(&windows, 1, 2)?,
        );
        Ok(())
    }

    #[test]
    fn transformer_suffix_queries_match_full_sequence_scores() -> TokenResult<()> {
        let tokens = vec![0, 1, 2, 0, 3, 1];
        for kind in [FeedForward::Relu, FeedForward::SwiGlu] {
            let model = Transformer::with_feed_forward(4, 8, 4, 7, 0.003, kind)?;
            for first in 0..tokens.len() - 1 {
                let (_, full_tail) = model.evaluate_with_tail(std::slice::from_ref(&tokens), first)?;
                assert_eq!(model.score_suffix(&tokens, first)?, full_tail);
            }
            assert!(model.score_suffix(&tokens, tokens.len() - 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn transformer_greedy_respects_rolling_context() -> TokenResult<()> {
        let model = Transformer::new(4, 8, 4, 7)?;
        let prompt = [0, 1, 2];
        let generated = model.greedy(&prompt, 5, 2)?;
        assert_eq!(&generated[..prompt.len()], &prompt);
        assert_eq!(generated, [0, 1, 2, 3, 1, 2, 3, 1]);
        assert_eq!(&generated[3..], &model.greedy(&prompt[1..], 5, 2)?[2..]);
        assert!(model.greedy(&[4], 1, 2).is_err());
        assert!(model.greedy(&prompt, 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn transformer_sampling_replays_and_a_small_nucleus_matches_greedy() -> TokenResult<()> {
        let model = Transformer::new(4, 8, 4, 7)?;
        let prompt = [0, 1, 2];
        let sample = |options, seed| model.sample(
            &prompt, 12, 4, options, &mut SplitMix64::new(seed)
        );
        let options = SamplingOptions::default();
        assert_eq!(sample(options, 23)?, sample(options, 23)?);
        assert_ne!(sample(options, 23)?, sample(options, 29)?);
        let narrow = SamplingOptions { top_p: 1e-6, ..options };
        assert_eq!(sample(narrow, 23)?, model.greedy(&prompt, 12, 4)?);
        Ok(())
    }

    #[test]
    fn transformer_gradient_matches_finite_differences() -> TokenResult<()> {
        check_gradient(FeedForward::Relu)
    }

    #[test]
    fn swiglu_gradient_matches_finite_differences() -> TokenResult<()> {
        check_gradient(FeedForward::SwiGlu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and cuBLAS; run explicitly with --ignored"]
    fn swiglu_cuda_matches_cpu_losses_and_gradients() -> TokenResult<()> {
        let mut cpu = Transformer::with_feed_forward(12, 17, 29, 73, 0.003, FeedForward::SwiGlu)?;
        let mut cuda = cpu.clone();
        cuda.use_cuda(0)?;
        let data = vec![vec![1, 2, 3, 5, 8, 13, 21], vec![21, 13, 8, 5]];
        let mut cpu_gradient = vec![0.0; cpu.layout.bias.end];
        let mut cuda_gradient = cpu_gradient.clone();
        for sequence in &data {
            let cpu_loss = cpu.sequence(sequence, Some(&mut cpu_gradient), 1)?;
            let cuda_loss = cuda.sequence(sequence, Some(&mut cuda_gradient), 1)?;
            assert!((cpu_loss.0 - cuda_loss.0).abs() < 1e-5);
            assert!((cpu_loss.1 - cuda_loss.1).abs() < 1e-5);
            let (_, cuda_tail) = cuda.evaluate_with_tail(std::slice::from_ref(sequence), 1)?;
            assert!((cuda.score_suffix(sequence, 1)? - cuda_tail).abs() < 1e-5);
        }
        for (index, (&cpu, &cuda)) in cpu_gradient.iter().zip(&cuda_gradient).enumerate() {
            assert!((cpu - cuda).abs() <= 2e-5 + 2e-6 * cpu.abs(), "gradient {index}: {cpu} vs {cuda}");
        }
        assert!((cpu.train_suffix(&data, 1)? - cuda.train_suffix(&data, 1)?).abs() < 1e-5);
        assert!((cpu.evaluate_with_tail(&data, 1)?.0 - cuda.evaluate_with_tail(&data, 1)?.0).abs() < 1e-5);
        assert_eq!(cpu.greedy(&[1, 2, 3], 8, 4)?, cuda.greedy(&[1, 2, 3], 8, 4)?);
        Ok(())
    }

    fn check_gradient(kind: FeedForward) -> TokenResult<()> {
        let mut model = Transformer::with_feed_forward(4, 8, LINEAR_OUTPUT_BLOCK + 3, 7, 0.003, kind)?;
        let tokens = [0, 1, 0, 2, 3, 0, 1, 0, 2];
        let mut gradient = vec![0.0; model.layout.bias.end];
        model.sequence(&tokens, Some(&mut gradient), 0)?;
        for range in [
            model.layout.embedding.clone(),
            model.layout.query.clone(),
            model.layout.key.clone(),
            model.layout.value.clone(),
            model.layout.attention.clone(),
            model.layout.expand.clone(),
            model.layout.contract.clone(),
            model.layout.head.clone(),
            model.layout.bias.clone(),
        ].into_iter().chain(model.layout.gate.clone()) {
            let index = range
                .max_by(|a, b| gradient[*a].abs().total_cmp(&gradient[*b].abs()))
                .unwrap();
            let value = model.weights.values()[index];
            let epsilon = 1e-3;
            model.weights.values_mut()[index] = value + epsilon;
            let plus = model.sequence(&tokens, None, super::super::COPY_WIDTH)?.0;
            model.weights.values_mut()[index] = value - epsilon;
            let minus = model.sequence(&tokens, None, super::super::COPY_WIDTH)?.0;
            model.weights.values_mut()[index] = value;
            let numeric = (plus - minus) / f64::from(2.0 * epsilon);
            assert!(
                (numeric - f64::from(gradient[index])).abs() < 2e-3,
                "parameter {index}: {numeric} vs {}",
                gradient[index]
            );
        }
        Ok(())
    }
}
