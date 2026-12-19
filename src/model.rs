//! The token model: embedding, cyclic backbone and readout head.
//!
//! Everything neuronal stays in the framework. This module owns only what the
//! framework deliberately does not know: tokens, an embedding table, a linear
//! head and the next-token objective.

use nerva::{
    config::NeuronConfig,
    core::{Network, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{ConnectionPlan, LayeredPlan, LayerSpec, select_targets},
    primitives::Weight,
    runtime::iterative::{
        EdgeTable, HaltingConfig, IterativeConfig, IterativeExecution, OutputReadout,
        RoutingConfig,
    },
    training::{
        AdamW, BackwardKernel, Gradients, Optimizer, OutputGradient, ParameterBuffers,
        StraightThroughBackward, Tape,
    },
};

use crate::{
    rng::SplitMix64,
    scaling::{self, Measurement},
    TokenResult,
};

/// Shape, scaling and step size of one token model.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenConfig {
    /// Width of the input layer and of one embedding row.
    pub embedding_dim: usize,
    /// Width of each of the two hidden layers.
    pub hidden_width: usize,
    /// Width of the readout layer and of one feature vector.
    pub readout_width: usize,
    /// Internal steps per token; also the hard limit of every run.
    pub steps: u32,
    /// Duration of one internal step in microseconds.
    pub step_us: u64,
    /// Cell parameters of every backbone neuron.
    pub cell: NeuronConfig,
    /// Trainable gate routing of the backbone.
    pub routing: RoutingConfig,
    /// Outgoing connections per source and connection kind.
    ///
    /// `None` builds every possible connection of a kind, which grows
    /// quadratically with the layer width. A bounded value keeps the edge
    /// count linear and is the lever against that blow-up.
    pub connections_per_neuron: Option<usize>,
    /// Lower bound of every weight magnitude during training.
    pub min_weight: f32,
    /// Upper bound of every weight magnitude during training.
    ///
    /// A safety net, not a scaling constant: the initial magnitudes follow
    /// from [`TokenConfig::drive_target`]. The construction fails if the
    /// calibrated weights would exceed this bound.
    pub max_weight: f32,
    /// Strongest mean incoming drive any neuron may receive per step, in mV.
    ///
    /// The initial weights are scaled until the measured drive hits this value,
    /// so the drive stays the same when the network grows. This replaces a
    /// hand-tuned weight bound with a quantity that is measured.
    pub drive_target: f32,
    /// Largest deviation the input layer may reach, in millivolts.
    ///
    /// The embedding scale is derived from it, so the input layer keeps the
    /// same distance to the firing threshold at every model size.
    pub input_target: f32,
    /// Largest absolute embedding entry.
    pub embedding_bound: f32,
    /// How far the incoming weight sum of a neuron may grow beyond its
    /// calibrated value.
    ///
    /// The calibration fixes the start, not the end: training can push the
    /// weights of a neuron until its recurrent loop gain exceeds one. Bounding
    /// the sum of incoming weight magnitudes per neuron keeps that loop
    /// contractive, at the price of a bound that has to be checked against the
    /// measured results.
    pub stability_factor: f32,
    /// Whether the readout scale follows the measured feature amplitude.
    ///
    /// With calibration the head sees features of roughly unit amplitude at
    /// every model size; without it `readout_scale` is used unchanged.
    pub calibrate_readout: bool,
    /// Divisor between a readout deviation in millivolts and a feature.
    ///
    /// Only used when `calibrate_readout` is false.
    pub readout_scale: f32,
    /// Embedding rows used by one measurement of the calibration.
    pub calibration_tokens: usize,
    /// Rounds of the calibration; one round searches the embedding scale and
    /// then the weight scale.
    pub calibration_rounds: usize,
    /// Bisection steps per search.
    pub calibration_iterations: usize,
    /// Relative distance between a measured quantity and its target that ends
    /// a search early.
    pub calibration_tolerance: f32,
    /// Whether the routing scalars are trained with the weights.
    ///
    /// Off by default: on a small corpus the gates pushed the recurrent loop
    /// gain above one, and a network that spikes loses the membrane signal a
    /// gradient needs. With the gates frozen, weight training stayed stable.
    pub train_routing: bool,
    /// Largest absolute value of a routing scalar after an update.
    ///
    /// Gates multiply every contribution of a step, so an unbounded gate bias
    /// can push the recurrent loop gain above one and drive the network into
    /// spiking, where a reset membrane removes the signal a gradient needs.
    pub routing_bound: f32,
    /// Step size of the backbone optimizer over weights and routing scalars.
    ///
    /// The straight-through reference kernel approximates the cell Jacobian by
    /// the identity, so its gradients are a rough estimate. On the reference
    /// corpus `1e-4` was the best of the tested values and `1e-9` freezes the
    /// backbone without special-casing it; larger values ran into spiking.
    pub backbone_learning_rate: f32,
    /// Step size of the optimizer over embedding, head and head bias.
    pub head_learning_rate: f32,
    /// Largest global gradient norm applied to the graph parameters.
    pub gradient_clip: f32,
    /// Seed of initialisation and sampling.
    pub seed: u64,
}

impl Default for TokenConfig {
    /// A small model that stays below the firing threshold.
    ///
    /// The amplitudes are not tuned by hand: the calibration scales weights
    /// and embedding until the measured drive and input deviation hit
    /// [`TokenConfig::drive_target`] and [`TokenConfig::input_target`], both far
    /// below the 15 mV between resting potential and threshold. Spiking would
    /// reset a membrane and remove the signal a gradient needs. The routing
    /// gates stay frozen; see [`TokenConfig::train_routing`].
    fn default() -> Self {
        Self {
            embedding_dim: 8,
            hidden_width: 12,
            readout_width: 12,
            steps: 4,
            step_us: 5_000,
            cell: NeuronConfig::default(),
            routing: RoutingConfig::soft(0.0, 0.5),
            connections_per_neuron: None,
            min_weight: 0.0,
            max_weight: 1.0,
            drive_target: 0.02,
            input_target: 1.8,
            embedding_bound: 1.0,
            stability_factor: 2.0,
            calibrate_readout: true,
            readout_scale: 0.02,
            calibration_tokens: 16,
            calibration_rounds: 4,
            calibration_iterations: 16,
            calibration_tolerance: 0.1,
            routing_bound: 2.0,
            train_routing: false,
            backbone_learning_rate: 1e-4,
            head_learning_rate: 0.02,
            gradient_clip: 50.0,
            seed: 7,
        }
    }
}

impl TokenConfig {
    /// Rejects configurations that could never run or train.
    pub fn validate(&self) -> TokenResult<()> {
        if self.embedding_dim == 0 || self.hidden_width == 0 || self.readout_width == 0 {
            return Err("layer widths must be at least one".into());
        }
        if self.steps == 0 || self.step_us == 0 {
            return Err("steps and step_us must be at least one".into());
        }
        if !(self.min_weight >= 0.0 && self.min_weight < self.max_weight) {
            return Err("weight bounds must satisfy 0 <= min < max".into());
        }
        for (name, value) in [
            ("drive_target", self.drive_target),
            ("input_target", self.input_target),
            ("embedding_bound", self.embedding_bound),
            ("stability_factor", self.stability_factor),
            ("readout_scale", self.readout_scale),
            ("routing_bound", self.routing_bound),
            ("backbone_learning_rate", self.backbone_learning_rate),
            ("head_learning_rate", self.head_learning_rate),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{name} must be finite and positive").into());
            }
        }
        if !self.gradient_clip.is_finite() || self.gradient_clip <= 0.0 {
            return Err("gradient_clip must be finite and positive".into());
        }
        let threshold_distance = self.cell.threshold - self.cell.resting_potential;
        if self.input_target >= threshold_distance {
            return Err(format!(
                "input_target must stay below the {threshold_distance} mV between resting potential and threshold"
            )
            .into());
        }
        if self.calibration_tokens == 0
            || self.calibration_rounds == 0
            || self.calibration_iterations == 0
        {
            return Err(
                "calibration_tokens, calibration_rounds and calibration_iterations must be at least one"
                    .into(),
            );
        }
        if !self.calibration_tolerance.is_finite() || self.calibration_tolerance <= 0.0 {
            return Err("calibration_tolerance must be finite and positive".into());
        }
        Ok(())
    }
}

/// What one processed token produced.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenStep {
    /// Next-token scores, one per vocabulary entry.
    pub logits: Vec<f32>,
    /// Readout features the head consumed.
    pub features: Vec<f32>,
    /// Spikes emitted while processing the token.
    pub spikes: usize,
    /// Internal steps spent on the token.
    pub steps: u32,
}

/// Outcome of one evaluated or trained sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SequenceReport {
    /// Number of predicted tokens.
    pub tokens: usize,
    /// Mean cross-entropy per predicted token.
    pub loss: f32,
    /// Spikes emitted over the whole sequence.
    pub spikes: usize,
}

/// A trainable autoregressive model over the iterative execution mode.
pub struct TokenModel {
    config: TokenConfig,
    vocab_size: usize,
    execution: IterativeExecution,
    routing: RoutingConfig,
    input_ids: Vec<NeuronId>,
    readout_ids: Vec<NeuronId>,
    input_rows: Vec<usize>,
    readout_rows: Vec<usize>,
    embedding: Vec<f32>,
    head: Vec<f32>,
    head_bias: Vec<f32>,
    /// Factor between an embedding entry and the amplitude it injects.
    embedding_scale: f32,
    /// Divisor between a readout deviation and a feature.
    readout_scale: f32,
    /// Largest sum of incoming weight magnitudes a neuron may reach.
    weight_budget: f32,
    /// What the calibration measured for the built backbone.
    measurement: Measurement,
    /// Pristine graph: every rebuild starts from it, so an update never carries
    /// the previous sequence's membrane potentials into the next one.
    template: Network,
    graph_optimizer: AdamW,
    host_optimizer: AdamW,
    rng: SplitMix64,
}

impl TokenModel {
    /// Builds a model for `vocab_size` tokens.
    pub fn new(vocab_size: usize, config: TokenConfig) -> TokenResult<Self> {
        if vocab_size == 0 {
            return Err("vocab_size must be at least one".into());
        }
        config.validate()?;
        let mut rng = SplitMix64::new(config.seed);

        let plan = LayeredPlan::new(
            vec![
                LayerSpec::new(config.embedding_dim, config.cell),
                LayerSpec::new(config.hidden_width, config.cell),
                LayerSpec::new(config.hidden_width, config.cell)
                    .with_polarity(Polarity::Inhibitory),
                LayerSpec::new(config.readout_width, config.cell),
            ],
            ConnectionPlan {
                forward: true,
                lateral: true,
                backward: true,
                self_recurrent: true,
                skip: true,
                fan_out: config.connections_per_neuron,
                weight: Weight::new(0.5)?,
                delay_us: 1,
                plastic: true,
            },
        );
        let layered = plan.build()?;
        let input_ids = layered
            .layer_neuron_ids(0)
            .ok_or("the plan has no input layer")?
            .to_vec();
        let readout_ids = layered
            .layer_neuron_ids(3)
            .ok_or("the plan has no readout layer")?
            .to_vec();
        let mut network = layered.into_network();

        // Residual edges from the input layer straight to the readout. The
        // plan's skip connections span two layers, so without them the readout
        // would only see the embedding after two attenuating hops. They reuse
        // the framework's target selection, so a bounded fan-out bounds them
        // as well instead of adding a second selection rule.
        let mut next_synapse = network
            .synapses()
            .map(|synapse| synapse.id().0)
            .max()
            .unwrap_or(0)
            + 1;
        for (source_index, source) in input_ids.iter().enumerate() {
            for target_index in select_targets(
                source_index,
                readout_ids.len(),
                config.connections_per_neuron,
            ) {
                network.add_synapse(Synapse::new(
                    SynapseId(next_synapse),
                    *source,
                    readout_ids[target_index],
                    Weight::new(0.5)?,
                    1,
                    true,
                )?)?;
                next_synapse += 1;
            }
        }

        // Symmetric magnitudes would make identical neurons diverge only through
        // their inputs, so the start values are spread over a range. Their
        // absolute size does not matter: the calibration scales them until the
        // measured drive hits its target.
        let synapse_ids: Vec<SynapseId> = network.synapses().map(|synapse| synapse.id()).collect();
        for id in synapse_ids {
            let magnitude = rng.range(0.5, 1.0);
            network
                .synapse_mut(id)
                .ok_or("synapse disappeared during initialisation")?
                .set_weight(Weight::new(magnitude)?)?;
        }

        let embedding: Vec<f32> = (0..vocab_size * config.embedding_dim)
            .map(|_| rng.range(-1.0, 1.0))
            .collect();
        let head = (0..vocab_size * config.readout_width)
            .map(|_| rng.range(-0.1, 0.1))
            .collect();
        let head_bias = vec![0.0_f32; vocab_size];

        let routing = config.routing;
        let calibrated = calibrate(
            &config,
            &network,
            routing,
            &embedding,
            &input_ids,
            &readout_ids,
        )?;
        let input_rows = rows_of(calibrated.execution.neuron_ids(), &input_ids)?;
        let readout_rows = rows_of(calibrated.execution.neuron_ids(), &readout_ids)?;

        Ok(Self {
            graph_optimizer: optimizer(config.backbone_learning_rate)?,
            host_optimizer: optimizer(config.head_learning_rate)?,
            config,
            vocab_size,
            execution: calibrated.execution,
            routing,
            input_ids,
            readout_ids,
            input_rows,
            readout_rows,
            embedding,
            head,
            head_bias,
            embedding_scale: calibrated.embedding_scale,
            readout_scale: calibrated.readout_scale,
            weight_budget: calibrated.weight_budget,
            measurement: calibrated.measurement,
            template: calibrated.network,
            rng,
        })
    }

    /// Number of tokens the model can read and write.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The configuration the model was built with.
    pub fn config(&self) -> &TokenConfig {
        &self.config
    }

    /// The backbone execution, including its graph and edge view.
    pub fn execution(&self) -> &IterativeExecution {
        &self.execution
    }

    /// Identities of the input neurons in embedding order.
    pub fn input_ids(&self) -> &[NeuronId] {
        &self.input_ids
    }

    /// Identities of the readout neurons in feature order.
    pub fn readout_ids(&self) -> &[NeuronId] {
        &self.readout_ids
    }

    /// What the calibration measured for the built backbone.
    pub fn measurement(&self) -> &Measurement {
        &self.measurement
    }

    /// Largest sum of incoming weight magnitudes a neuron may reach.
    pub fn weight_budget(&self) -> f32 {
        self.weight_budget
    }

    /// Largest sum of incoming weight magnitudes any neuron currently has.
    pub fn largest_incoming_weight_sum(&self) -> TokenResult<f32> {
        incoming_weight_sums(self.execution.network(), &self.execution)
    }

    /// Factor between an embedding entry and the amplitude it injects.
    pub fn embedding_scale(&self) -> f32 {
        self.embedding_scale
    }

    /// Divisor between a readout deviation and a feature.
    pub fn readout_scale(&self) -> f32 {
        self.readout_scale
    }

    /// Returns every neuron to its initial dynamical state.
    ///
    /// Timestamps keep advancing, so a new sequence starts from resting
    /// potentials without the simulation clock running backwards.
    pub fn reset_state(&mut self) -> TokenResult<()> {
        self.execution.reset()?;
        Ok(())
    }

    /// Processes one token and returns the scores for the next one.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        Ok(self.run_token(token)?.0)
    }

    /// Mean next-token loss of a sequence without changing any parameter.
    pub fn evaluate(&mut self, tokens: &[usize]) -> TokenResult<SequenceReport> {
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.0,
            spikes: 0,
        };
        self.reset_state()?;
        for window in tokens.windows(2) {
            let (step, _) = self.run_token(window[0])?;
            report.loss += cross_entropy(&step.logits, window[1]);
            report.tokens += 1;
            report.spikes += step.spikes;
        }
        if report.tokens == 0 {
            return Err("a sequence needs at least two tokens".into());
        }
        report.loss /= report.tokens as f32;
        Ok(report)
    }

    /// Trains one sequence and applies a single update afterwards.
    pub fn train_sequence(&mut self, tokens: &[usize]) -> TokenResult<SequenceReport> {
        self.train_batch(std::slice::from_ref(&tokens.to_vec()))
    }

    /// Trains a batch of sequences with one update over all of them.
    ///
    /// Every sequence starts from a reset backbone, and the gradients of all
    /// positions are averaged, so a short corpus produces one stable update per
    /// call. The backbone is rebuilt afterwards because the routing scalars are
    /// part of the execution configuration.
    pub fn train_batch(&mut self, sequences: &[Vec<usize>]) -> TokenResult<SequenceReport> {
        if sequences.is_empty() {
            return Err("a batch needs at least one sequence".into());
        }
        let mut batch = Batch::new(self.execution.edges().len(), self.host_parameters());
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.0,
            spikes: 0,
        };
        for sequence in sequences {
            self.accumulate(sequence, &mut batch, &mut report)?;
        }
        report.loss /= report.tokens as f32;
        let scale = 1.0 / report.tokens as f32;
        if !self.config.train_routing {
            *batch.graph.scalars_mut() = [0.0; 3];
        }
        batch.graph.scale(scale);
        batch.graph.clip_global_norm(self.config.gradient_clip);
        batch.host.scale(scale);
        self.apply(&batch)?;
        Ok(report)
    }

    /// Feeds one sequence through the model and adds its gradients to `batch`.
    fn accumulate(
        &mut self,
        tokens: &[usize],
        batch: &mut Batch,
        report: &mut SequenceReport,
    ) -> TokenResult<()> {
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        self.reset_state()?;

        for window in tokens.windows(2) {
            let (step, tape) = self.run_token(window[0])?;
            let target = window[1];
            report.loss += cross_entropy(&step.logits, target);
            report.tokens += 1;
            report.spikes += step.spikes;

            let mut delta = softmax(&step.logits);
            delta[target] -= 1.0;

            let mut feature_seeds = vec![0.0_f32; self.config.readout_width];
            for (feature, value) in feature_seeds.iter_mut().enumerate() {
                for (token, derivative) in delta.iter().enumerate() {
                    *value += self.head[token * self.config.readout_width + feature] * derivative;
                }
            }
            let seed_mean =
                feature_seeds.iter().sum::<f32>() / feature_seeds.len() as f32;
            let mut seed_rows = vec![0.0_f32; self.execution.edges().rows()];
            for (feature, row) in self.readout_rows.iter().enumerate() {
                seed_rows[*row] =
                    (feature_seeds[feature] - seed_mean) / self.readout_scale;
            }
            let seed = OutputGradient::new(seed_rows);

            let kernel = StraightThroughBackward::new(self.execution.edges(), &self.routing)?;
            batch.graph.accumulate(&kernel.backward(&tape, &seed)?)?;

            // The same external amplitude enters in every step, so the input
            // gradient sums the row seed of every recorded step.
            let row_seeds = kernel.row_seeds(&tape, &seed)?;
            let embedding_base = window[0] * self.config.embedding_dim;
            for step_seed in &row_seeds {
                for (index, row) in self.input_rows.iter().enumerate() {
                    batch.host.edge_weights_mut()[embedding_base + index] +=
                        step_seed[*row] * self.embedding_scale;
                }
            }

            let head_base = self.vocab_size * self.config.embedding_dim;
            let bias_base = head_base + self.vocab_size * self.config.readout_width;
            for (token, derivative) in delta.iter().enumerate() {
                for (feature, value) in step.features.iter().enumerate() {
                    batch.host.edge_weights_mut()
                        [head_base + token * self.config.readout_width + feature] +=
                        derivative * value;
                }
                batch.host.edge_weights_mut()[bias_base + token] += derivative;
            }
        }

        Ok(())
    }

    /// Draws the next token from the model's own generator.
    pub fn next_random(&mut self) -> f32 {
        self.rng.next_f32()
    }

    /// Runs the backbone for one token and records the tape of the run.
    fn run_token(&mut self, token: usize) -> TokenResult<(TokenStep, Tape)> {
        if token >= self.vocab_size {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        let row = &self.embedding
            [token * self.config.embedding_dim..(token + 1) * self.config.embedding_dim];
        let external: Vec<(NeuronId, f32)> = self
            .input_ids
            .iter()
            .zip(row)
            .map(|(id, value)| (*id, value * self.embedding_scale))
            .collect();

        let initial = self.execution.outputs().to_vec();
        let report = self.execution.run(&external)?;
        let tape = Tape::from_report(&report, &initial);
        // The readout carries a token-independent offset from the excitatory
        // residual edges. Centering removes it, so the head sees differences
        // instead of a large common mode.
        let raw: Vec<f32> = self
            .readout_rows
            .iter()
            .map(|row| report.outputs[*row])
            .collect();
        let offset = raw.iter().sum::<f32>() / raw.len() as f32;
        let features: Vec<f32> = raw
            .iter()
            .map(|value| (value - offset) / self.readout_scale)
            .collect();

        let mut logits = self.head_bias.clone();
        for (token, logit) in logits.iter_mut().enumerate() {
            let weights = &self.head
                [token * self.config.readout_width..(token + 1) * self.config.readout_width];
            *logit += weights
                .iter()
                .zip(&features)
                .map(|(weight, feature)| weight * feature)
                .sum::<f32>();
        }

        let step = TokenStep {
            logits,
            features,
            spikes: report
                .step_reports
                .iter()
                .map(|step| step.spikes.len())
                .sum(),
            steps: report.steps,
        };
        Ok((step, tape))
    }

    /// Number of host-side parameters: embedding, head and head bias.
    fn host_parameters(&self) -> usize {
        self.vocab_size * self.config.embedding_dim
            + self.vocab_size * self.config.readout_width
            + self.vocab_size
    }

    /// Applies one accumulated update to the graph and to the host parameters.
    fn apply(&mut self, batch: &Batch) -> TokenResult<()> {
        let edges = self.execution.edges().clone();
        let mut parameters =
            ParameterBuffers::from_execution(self.execution.network(), &edges, &self.routing)?;
        self.graph_optimizer.step(&mut parameters, &batch.graph)?;

        let mut network = self.template.clone();
        parameters.write_back(
            &mut network,
            &edges,
            &mut self.routing,
            Weight::new(self.config.min_weight)?,
            Weight::new(self.config.max_weight)?,
        )?;
        clamp_incoming_weights(&mut network, &edges, self.weight_budget)?;
        let bound = self.config.routing_bound;
        self.routing.gate_bias = self.routing.gate_bias.clamp(-bound, bound);
        self.routing.gate_gain = self.routing.gate_gain.clamp(-bound, bound);
        self.routing.adaptive_gain = self.routing.adaptive_gain.clamp(-bound, bound);
        self.execution =
            IterativeExecution::new(network, iterative_config(&self.config, self.routing))?;

        // The framework optimizer also serves the host parameters: they are
        // plain values without graph semantics, so they only need a buffer of
        // the right shape.
        let mut host = ParameterBuffers::from_values(self.host_values(), self.host_parameters());
        self.host_optimizer.step(&mut host, &batch.host)?;
        self.set_host_values(host.values());
        Ok(())
    }

    /// Host parameters followed by the three unused routing scalars.
    fn host_values(&self) -> Vec<f32> {
        let mut values =
            Vec::with_capacity(self.host_parameters() + 3);
        values.extend_from_slice(&self.embedding);
        values.extend_from_slice(&self.head);
        values.extend_from_slice(&self.head_bias);
        values.extend_from_slice(&[0.0; 3]);
        values
    }

    /// Splits an updated host buffer back into embedding, head and bias.
    ///
    /// Embedding entries are clamped afterwards: nothing in the loss bounds
    /// them, and an unbounded embedding drives the input layer above the firing
    /// threshold, where a reset membrane destroys the signal a gradient needs.
    fn set_host_values(&mut self, values: &[f32]) {
        let embedding_end = self.vocab_size * self.config.embedding_dim;
        let head_end = embedding_end + self.vocab_size * self.config.readout_width;
        for (target, source) in self
            .embedding
            .iter_mut()
            .zip(&values[..embedding_end])
        {
            *target = source.clamp(-self.config.embedding_bound, self.config.embedding_bound);
        }
        self.head.copy_from_slice(&values[embedding_end..head_end]);
        self.head_bias.copy_from_slice(&values[head_end..head_end + self.vocab_size]);
    }
}

/// Gradients accumulated over one sequence.
struct Batch {
    graph: Gradients,
    host: Gradients,
}

impl Batch {
    fn new(edges: usize, host_parameters: usize) -> Self {
        Self {
            graph: Gradients::zeros(edges),
            host: Gradients::zeros(host_parameters),
        }
    }
}

/// A calibrated backbone: the graph it runs on and what was measured.
struct Calibrated {
    network: Network,
    execution: IterativeExecution,
    embedding_scale: f32,
    readout_scale: f32,
    weight_budget: f32,
    measurement: Measurement,
}

/// Smallest and largest weight scale the calibration searches.
const WEIGHT_SCALE_BOUNDS: (f32, f32) = (1e-4, 1e2);
/// Smallest and largest embedding scale the calibration searches.
const EMBEDDING_SCALE_BOUNDS: (f32, f32) = (1e-4, 1e2);

/// Everything a calibration needs besides the backbone it measures.
struct Calibration<'a> {
    config: &'a TokenConfig,
    template: &'a Network,
    routing: RoutingConfig,
    embedding: &'a [f32],
    input_ids: &'a [NeuronId],
    readout_ids: &'a [NeuronId],
}

impl Calibration<'_> {
    /// Builds a backbone whose weights are the template's scaled by `weight_scale`.
    fn build(&self, weight_scale: f32) -> TokenResult<(Network, IterativeExecution)> {
        let mut network = self.template.clone();
        let ids: Vec<SynapseId> = network.synapses().map(|synapse| synapse.id()).collect();
        for id in ids {
            let synapse = network
                .synapse_mut(id)
                .ok_or("synapse disappeared while scaling")?;
            let magnitude = synapse.weight().get() * weight_scale;
            synapse.set_weight(Weight::new(magnitude)?)?;
        }
        let execution =
            IterativeExecution::new(network.clone(), iterative_config(self.config, self.routing))?;
        Ok((network, execution))
    }

    /// Measures one backbone over the calibration tokens.
    fn measure(
        &self,
        execution: &mut IterativeExecution,
        embedding_scale: f32,
    ) -> TokenResult<Measurement> {
        let inputs = scaling::Inputs {
            embedding: self.embedding,
            embedding_dim: self.config.embedding_dim,
            input_ids: self.input_ids,
            input_rows: &rows_of(execution.neuron_ids(), self.input_ids)?,
            readout_rows: &rows_of(execution.neuron_ids(), self.readout_ids)?,
            tokens: self.config.calibration_tokens,
        };
        scaling::measure(execution, &inputs, embedding_scale)
    }

    /// Builds and measures one candidate pair of scales.
    fn measure_at(&self, weight_scale: f32, embedding_scale: f32) -> TokenResult<Measurement> {
        let (_, mut execution) = self.build(weight_scale)?;
        self.measure(&mut execution, embedding_scale)
    }
}

/// Scales weights and embedding until the measured drive and input deviation
/// hit their targets.
///
/// Both quantities grow with both parameters and the response is steep: near
/// the stability limit a small weight change multiplies the drive. A fixed
/// point iteration oscillates across that knee, so every search is a bisection
/// in log space, and the two parameters are searched one after the other. The
/// returned backbone is built from the final scales and measured again, so the
/// returned [`Measurement`] describes the backbone the model actually runs.
fn calibrate(
    config: &TokenConfig,
    template: &Network,
    routing: RoutingConfig,
    embedding: &[f32],
    input_ids: &[NeuronId],
    readout_ids: &[NeuronId],
) -> TokenResult<Calibrated> {
    let calibration = Calibration {
        config,
        template,
        routing,
        embedding,
        input_ids,
        readout_ids,
    };
    let mut weight_scale = WEIGHT_SCALE_BOUNDS.0;
    let mut embedding_scale = EMBEDDING_SCALE_BOUNDS.1;

    for _ in 0..config.calibration_rounds {
        embedding_scale = bisect(
            config,
            |candidate| {
                Ok(calibration
                    .measure_at(weight_scale, candidate)?
                    .input_deviation)
            },
            EMBEDDING_SCALE_BOUNDS,
            config.input_target,
        )?;
        weight_scale = bisect(
            config,
            |candidate| Ok(calibration.measure_at(candidate, embedding_scale)?.drive),
            WEIGHT_SCALE_BOUNDS,
            config.drive_target,
        )?;
    }

    let (network, mut execution) = calibration.build(weight_scale)?;
    let measurement = calibration.measure(&mut execution, embedding_scale)?;
    execution.reset()?;

    let largest = network
        .synapses()
        .map(|synapse| synapse.weight().get())
        .fold(0.0_f32, f32::max);
    if largest > config.max_weight {
        return Err(format!(
            "the calibrated weights reach {largest:.4}, above max_weight {:.4}: lower drive_target or raise max_weight",
            config.max_weight
        )
        .into());
    }

    let readout_scale = if config.calibrate_readout {
        measurement.feature_rms.max(f32::MIN_POSITIVE)
    } else {
        config.readout_scale
    };
    let weight_budget = config.stability_factor * incoming_weight_sums(&network, &execution)?;

    Ok(Calibrated {
        network,
        execution,
        embedding_scale,
        readout_scale,
        weight_budget,
        measurement,
    })
}

/// Bisects a scale in log space until the measured quantity hits `target`.
fn bisect<F>(
    config: &TokenConfig,
    mut measure: F,
    bounds: (f32, f32),
    target: f32,
) -> TokenResult<f32>
where
    F: FnMut(f32) -> TokenResult<f32>,
{
    let (mut low, mut high) = bounds;
    let mut candidate = (low * high).sqrt();
    for _ in 0..config.calibration_iterations {
        candidate = (low * high).sqrt();
        let measured = measure(candidate)?;
        if !measured.is_finite() {
            return Err("calibration measured a non-finite quantity".into());
        }
        if (measured - target).abs() <= config.calibration_tolerance * target {
            return Ok(candidate);
        }
        if measured < target {
            low = candidate;
        } else {
            high = candidate;
        }
    }
    Ok(candidate)
}

/// Largest sum of incoming weight magnitudes over all neurons.
fn incoming_weight_sums(network: &Network, execution: &IterativeExecution) -> TokenResult<f32> {
    let edges = execution.edges();
    let mut sums = vec![0.0_f32; edges.rows()];
    for (index, id) in edges.synapse_ids().iter().enumerate() {
        let synapse = network
            .synapse(*id)
            .ok_or("an edge of the table is missing from the graph")?;
        sums[edges.targets()[index] as usize] += synapse.weight().get();
    }
    Ok(sums.iter().copied().fold(0.0_f32, f32::max))
}

/// Scales the incoming weights of every neuron whose sum exceeds `budget`.
fn clamp_incoming_weights(
    network: &mut Network,
    edges: &EdgeTable,
    budget: f32,
) -> TokenResult<()> {
    let mut sums = vec![0.0_f32; edges.rows()];
    for (index, id) in edges.synapse_ids().iter().enumerate() {
        let synapse = network
            .synapse_mut(*id)
            .ok_or("an edge of the table is missing from the graph")?;
        sums[edges.targets()[index] as usize] += synapse.weight().get();
    }
    for (index, id) in edges.synapse_ids().iter().enumerate() {
        let row = edges.targets()[index] as usize;
        if sums[row] <= budget {
            continue;
        }
        let synapse = network
            .synapse_mut(*id)
            .ok_or("an edge of the table is missing from the graph")?;
        let magnitude = synapse.weight().get() * budget / sums[row];
        synapse.set_weight(Weight::new(magnitude)?)?;
    }
    Ok(())
}

/// Execution configuration of one backbone.
fn iterative_config(config: &TokenConfig, routing: RoutingConfig) -> IterativeConfig {
    IterativeConfig {
        step_us: config.step_us,
        halting: HaltingConfig::fixed(config.steps),
        routing,
        readout: OutputReadout::RestingDeviation,
        decay_length: None,
        persistent_state: true,
        start_time: SimTime::ZERO,
    }
}

fn optimizer(learning_rate: f32) -> TokenResult<AdamW> {
    Ok(AdamW::new(learning_rate, 0.9, 0.999, 1e-8, 0.0)?)
}

fn rows_of(all: &[NeuronId], wanted: &[NeuronId]) -> TokenResult<Vec<usize>> {
    wanted
        .iter()
        .map(|id| {
            all.iter()
                .position(|candidate| candidate == id)
                .ok_or_else(|| format!("neuron {id:?} is missing from the edge table").into())
        })
        .collect()
}

/// Numerically stable softmax.
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<f32> = logits.iter().map(|logit| (logit - largest).exp()).collect();
    let total: f32 = exponentials.iter().sum();
    exponentials.into_iter().map(|value| value / total).collect()
}

/// Cross-entropy of one target token.
pub(crate) fn cross_entropy(logits: &[f32], target: usize) -> f32 {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = largest
        + logits
            .iter()
            .map(|logit| (logit - largest).exp())
            .sum::<f32>()
            .ln();
    log_sum - logits[target]
}
