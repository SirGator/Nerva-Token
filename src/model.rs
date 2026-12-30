//! The token model: embedding, cyclic backbone and readout head.
//!
//! Everything neuronal stays in the framework. This module owns only what the
//! framework deliberately does not know: tokens, an embedding table, a linear
//! head and the next-token objective.

mod declarative;
mod event_stream;
mod fast_training;
mod cell_updates;
use cell_updates::CellTraining;
mod fixed_batch;
mod graph_output;
pub use graph_output::GraphOutput;
pub use event_stream::{ActivityTrace, EventPoint, EventStream, EventTrace, ForecastMode};
pub use declarative::{DeclarativeReadout, DeclarativeSequenceProfile, GenerationSessionCommand, GreedySessionCommand, PackedGenerationProfile, RmsGateTraining, WindowAttentionSelection};
mod memory_training;
mod neural_token;
pub use neural_token::{NeuralBatchConfig, NeuralTokenCheckpoint, NeuralTokenConfig, NeuralTokenInference, NeuralTokenModel, NeuralTokenPoint, NeuralTokenSensitivity, NeuralTokenSession, OutputHomeostasis, RegionalContacts, ResponseContrast, ResponsePairLoss, SharedInput, StimulusTiming};
mod rebuild;
use rebuild::RebuildTemplate;
mod recall_probe;
pub use recall_probe::{RecallCondition, RecallProbe, RecallScores};
mod replay_head;
mod slow_retention;
pub use slow_retention::SlowRetentionGroup;

use std::{collections::{BTreeMap, BTreeSet}, num::NonZeroUsize};

#[cfg(feature = "cuda")]
use nerva::compute::{CudaCompute, cuda::CudaProjection};
use nerva::{
    compute::tensor::{
        normalization::Normalization,
        positions::Rotary,
    },
    compute::{parallel::for_each_ordered, tensor::quantization::QuantizedRows},
    config::NeuronConfig,
    core::{Network, NeuronId, Polarity, SimTime, Synapse, SynapseId, continuous::ContinuousParams},
    framework::{ConnectionPlan, LayeredPlan, LayerSpec, select_targets},
    ports::{
        indexed_neuron_drive, read_neuron_activities, resolve_neuron_port_rows as rows_of,
        validate_indexed_neuron_ports,
    },
    primitives::Weight,
    runtime::iterative::{
        EdgeTable, HaltingConfig, HaltingMode, IterativeConfig, IterativeExecution, OutputReadout, SignalChannel,
        RoutingConfig, StructuralPlan,
        stability::{
            FixedPointReport, StabilityBounds, continuous_plastic_weight_scale,
            continuous_weighted_bounds, run_to_fixed_point,
        },
    },
    training::{
        AdamW, BackwardKernel, ContinuousBackward, GradientGrowth, GradientPruning, Gradients, LocalOja, LocalUpdates, Optimizer, OutputGradient, ParameterBuffers,
        PhaseBudgets, PhaseEvidence, PhaseScheduler, PhaseSettings, PlasticityLevel,
        RoutingDynamics, Sgd, StraightThroughBackward, Tape, TopologyMode,
        TrainingCheckpoint, TrainingPhase, Transition,
    },
};

use crate::{
    attention::AttentionSelection,
    rng::SplitMix64,
    scaling::{self, Measurement},
    TokenResult,
};

/// Shape, scaling and step size of one token model.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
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
        if !(self.max_weight.is_finite() && self.min_weight >= 0.0 && self.min_weight < self.max_weight) {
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

#[derive(Clone, Debug)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct PhaseProgress {
    scheduler: PhaseScheduler,
    updates: u64,
    pending_changes: u64,
}

/// Host wall time and tape payload of one checkpointed training update.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckpointedTrainingProfile {
    pub preparation: std::time::Duration,
    pub accumulation: std::time::Duration,
    pub initial_forward: std::time::Duration,
    pub replay_forward: std::time::Duration,
    pub replay_backward: std::time::Duration,
    /// Number of recurrent steps recorded while replaying all windows.
    pub replay_recorded_steps: u128,
    /// Largest segment's gate and delivery payload, excluding other tape state.
    pub peak_replay_edge_field_bytes: u128,
    pub gradient_preparation: std::time::Duration,
    pub optimizer: std::time::Duration,
}

/// Transformation applied before the language-model readout.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum ReadoutNormalization {
    #[default]
    CalibratedCentering,
    RmsNorm { epsilon: f32 },
    LayerNorm { epsilon: f32 },
}

impl ReadoutNormalization {
    fn tensor(self) -> Option<(Normalization, f32)> {
        match self {
            Self::CalibratedCentering => None,
            Self::RmsNorm { epsilon } => Some((Normalization::RmsNorm, epsilon)),
            Self::LayerNorm { epsilon } => Some((Normalization::LayerNorm, epsilon)),
        }
    }

    fn validate(self) -> TokenResult<()> {
        if self.tensor().is_some_and(|(_, epsilon)| !epsilon.is_finite() || epsilon <= 0.0) {
            return Err("readout normalization epsilon must be finite and positive".into());
        }
        Ok(())
    }
}

/// Training state at a batch boundary. Restore with the same model configuration
/// and vocabulary. Sequence activity starts fresh on restore.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct TokenTrainingCheckpoint {
    config: TokenConfig,
    // The versioned file format stores this separately from its v1 payload.
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) halting: Option<HaltingConfig>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) gate_channels: BTreeSet<SynapseId>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) bias_offsets: BTreeMap<NeuronId, f32>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) memory_offsets: BTreeMap<NeuronId, f32>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    cell_training: Option<Box<CellTraining>>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) slow_retention_groups: Vec<SlowRetentionGroup>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) attention_scales: Option<crate::attention::AttentionScales>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) attention_relative_bias: Vec<f32>,
    #[cfg_attr(feature = "checkpoint", serde(skip))]
    pub(crate) readout_normalization: ReadoutNormalization,
    vocab_size: usize,
    pub(crate) graph: TrainingCheckpoint,
    pub(crate) topology: Network,
    input_ids: Vec<NeuronId>,
    readout_ids: Vec<NeuronId>,
    identity_maxima: (NeuronId, SynapseId),
    measurement: Measurement,
    embedding_scale: f32,
    readout_scale: f32,
    weight_budget: f32,
    continuous: Option<ContinuousParams>,
    noise_stream: u64,
    host_values: Vec<f32>,
    host_optimizer: Option<AdamW>,
    rng: SplitMix64,
    phase: Option<PhaseProgress>,
    inference: bool,
}

impl TokenTrainingCheckpoint {
    /// Changes the fixed number of internal steps used when restoring this
    /// checkpoint. Parameters, calibration and optimizer state are preserved.
    pub fn with_iteration_depth(mut self, steps: u32) -> TokenResult<Self> {
        self.config.steps = steps;
        self.config.validate()?;
        self.halting = None;
        Ok(self)
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct QuantizedTokenWeights {
    embedding: QuantizedRows,
    head: QuantizedRows,
}

/// Storage occupied by the embedding and readout matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizationReport {
    pub fp32_bytes: usize,
    pub int8_bytes: usize,
}

/// A trainable autoregressive model over the iterative execution mode.
pub struct TokenModel {
    config: TokenConfig,
    vocab_size: usize,
    execution: IterativeExecution,
    #[cfg(feature = "cuda")]
    cuda: Option<nerva::compute::CudaCompute>,
    routing: RoutingConfig,
    input_ids: Vec<NeuronId>,
    readout_ids: Vec<NeuronId>,
    input_rows: Vec<usize>,
    readout_rows: Vec<usize>,
    embedding: Vec<f32>,
    head: Vec<f32>,
    head_bias: Vec<f32>,
    quantized: Option<QuantizedTokenWeights>,
    /// Factor between an embedding entry and the amplitude it injects.
    embedding_scale: f32,
    /// Divisor between a readout deviation and a feature.
    readout_scale: f32,
    readout_normalization: ReadoutNormalization,
    /// Largest sum of incoming weight magnitudes a neuron may reach.
    weight_budget: f32,
    /// What the calibration measured for the built backbone.
    measurement: Measurement,
    /// Rebuild without carrying state from the previous training sequence.
    template: RebuildTemplate,
    identity_maxima: (NeuronId, SynapseId),
    graph_optimizer: AdamW,
    cell_training: Option<Box<CellTraining>>,
    host_optimizer: AdamW,
    rng: SplitMix64,
    phase: Option<PhaseProgress>,
    pub(crate) attention_scales: Option<crate::attention::AttentionScales>,
    pub(crate) attention_relative_bias: Vec<f32>,
    slow_retention_groups: Vec<SlowRetentionGroup>,
    inference: bool,
}

/// A six-variable model with an explicit context-window prediction API.
pub struct SizedTokenModel {
    model: TokenModel,
    context_length: usize,
}

impl SizedTokenModel {
    /// Accesses the underlying model for training and inspection.
    pub fn model(&mut self) -> &mut TokenModel {
        &mut self.model
    }

    /// Takes the underlying model for training with a caller-managed context.
    pub fn into_model(self) -> TokenModel {
        self.model
    }

    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Predicts from the newest context window using causal readout attention.
    pub fn predict_context_with_attention(
        &mut self,
        tokens: &[usize],
        options: crate::AttentionReadout,
    ) -> TokenResult<TokenStep> {
        if tokens.is_empty() {
            return Err("context prediction requires at least one token".into());
        }
        let window = &tokens[tokens.len().saturating_sub(self.context_length)..];
        if window.iter().any(|&token| token >= self.model.vocab_size()) {
            return Err("context contains an out-of-vocabulary token".into());
        }
        let mut session = self.model.attention_session(options)?;
        let (&last, prefix) = window.split_last().expect("nonempty context window");
        for &token in prefix {
            session.forward(token)?;
        }
        session.forward(last)
    }

    /// Predicts from the newest context window, starting from reset activity.
    pub fn predict_context(&mut self, tokens: &[usize]) -> TokenResult<TokenStep> {
        if tokens.is_empty() {
            return Err("context prediction requires at least one token".into());
        }
        let window = &tokens[tokens.len().saturating_sub(self.context_length)..];
        if window.iter().any(|&token| token >= self.model.vocab_size()) {
            return Err("context contains an out-of-vocabulary token".into());
        }
        self.model.reset_state()?;
        for &token in &window[..window.len() - 1] {
            self.model.forward(token)?;
        }
        self.model.forward(window[window.len() - 1])
    }
}

#[derive(Clone, Copy)]
enum Backpropagation {
    Token,
    Sequence,
    SupervisedSuffix(usize),
    Truncated(NonZeroUsize),
    Checkpointed { segment: NonZeroUsize, supervision_start: usize },
}

impl Backpropagation {
    fn window(self) -> Option<usize> {
        match self {
            Self::Token | Self::Checkpointed { .. } => None,
            Self::Sequence | Self::SupervisedSuffix(_) => Some(usize::MAX),
            Self::Truncated(window) => Some(window.get()),
        }
    }

    fn supervision_start(self) -> usize {
        match self {
            Self::SupervisedSuffix(start) | Self::Checkpointed { supervision_start: start, .. } => start,
            _ => 0,
        }
    }

}

#[derive(Clone, Copy)]
struct AttentionTraining {
    readout: crate::AttentionReadout,
    bias_learning_rate: Option<f32>,
    selection: AttentionSelection,
}

enum ContinuousStart {
    Calibrated(ContinuousParams),
    Imported { params: ContinuousParams, external_amplitude: f32 },
    Direct { params: ContinuousParams, external_amplitude: f32 },
}

impl TokenModel {
    /// Builds a model for `vocab_size` tokens.
    pub fn new(vocab_size: usize, config: TokenConfig) -> TokenResult<Self> {
        if vocab_size == 0 {
            return Err("vocab_size must be at least one".into());
        }
        config.validate()?;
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

        Self::initialize(vocab_size, config, network, input_ids, readout_ids, None)
    }

    /// Constructs a continuous model from N, L, d, K, C and V. Every neuron
    /// starts with d distinct outgoing edges on a directed cyclic topology.
    pub fn from_size(size: scaling::ModelSize) -> TokenResult<SizedTokenModel> {
        Self::from_size_with_seed(size, TokenConfig::default().seed)
    }

    /// Constructs the same topology with a specified initialization seed.
    pub fn from_size_with_seed(size: scaling::ModelSize, seed: u64) -> TokenResult<SizedTokenModel> {
        let defaults = TokenConfig::default();
        Self::from_size_with_learning_rates(
            size, seed, defaults.backbone_learning_rate, defaults.head_learning_rate,
        )
    }

    /// Construct a sized continuous model with independently chosen AdamW rates.
    pub fn from_size_with_learning_rates(
        size: scaling::ModelSize, seed: u64, backbone_learning_rate: f32, head_learning_rate: f32,
    ) -> TokenResult<SizedTokenModel> {
        let neurons = usize::try_from(size.neurons)?;
        let layers = usize::try_from(size.layers)?;
        let degree = usize::try_from(size.degree)?;
        let context_length = usize::try_from(size.context_length)?;
        let vocab = usize::try_from(size.vocabulary_size)?;
        let steps = u32::try_from(size.steps)?;
        if layers < 2 || neurons.checked_sub(layers).is_none_or(|extra| extra < 2)
            || neurons > u32::MAX as usize || degree == 0 || degree > neurons
            || context_length == 0 || vocab == 0 || steps == 0
        {
            return Err("size requires L >= 2, L + 2 <= N <= u32::MAX, 1 <= d <= N and positive K, C, V".into());
        }
        neurons.checked_mul(degree).ok_or("sized graph edge count overflows")?;
        let mut widths = vec![1; layers];
        widths[0] += 1;
        widths[layers - 1] += 1;
        let extra = neurons - layers - 2;
        for (index, width) in widths.iter_mut().enumerate() {
            *width += extra / layers + usize::from(index < extra % layers);
        }
        let config = TokenConfig {
            embedding_dim: widths[0],
            hidden_width: widths[1],
            readout_width: widths[layers - 1],
            steps,
            calibrate_readout: steps > 1,
            backbone_learning_rate,
            head_learning_rate,
            seed,
            ..TokenConfig::default()
        };
        config.validate()?;
        let specifications = widths.iter().enumerate().map(|(index, &width)| {
            let layer = LayerSpec::new(width, config.cell);
            if index > 0 && index < layers - 1 && index % 2 == 0 {
                layer.with_polarity(Polarity::Inhibitory)
            } else {
                layer
            }
        }).collect();
        let layered = LayeredPlan::new(specifications, ConnectionPlan {
            forward: false, lateral: false, backward: false, self_recurrent: false,
            skip: false, fan_out: None, weight: Weight::new(0.5)?, delay_us: 1, plastic: true,
        }).build()?;
        let layer_ids = (0..layers).map(|index| {
            layered.layer_neuron_ids(index).ok_or("missing sized graph layer")
        }).collect::<Result<Vec<_>, _>>()?;
        let input_ids = layer_ids[0].to_vec();
        let readout_ids = layer_ids[layers - 1].to_vec();

        // Interleave layer rows, placing readouts immediately after inputs.
        let mut ring = Vec::with_capacity(neurons);
        let order: Vec<_> = [0, layers - 1].into_iter().chain(1..layers - 1).collect();
        for row in 0..widths.into_iter().max().unwrap_or(0) {
            for &layer in &order {
                if let Some(&id) = layer_ids[layer].get(row) {
                    ring.push(id);
                }
            }
        }
        let mut network = layered.into_network();
        let weight = Weight::new(0.5)?;
        for (index, &source) in ring.iter().enumerate() {
            for offset in 1..=degree {
                let target = ring[(index + offset) % neurons];
                let id = u64::try_from(index * degree + offset)?;
                network.add_synapse(Synapse::new(SynapseId(id), source, target, weight, 1, true)?)?;
            }
        }
        let params = ContinuousParams { memory: 0.3, ..ContinuousParams::default() };
        let model = Self::initialize(vocab, config, network, input_ids, readout_ids, Some(ContinuousStart::Calibrated(params)))?;
        Ok(SizedTokenModel { model, context_length })
    }

    /// Initializes a sized model with the default head amplitude at the
    /// reference width, scaled by the square root of the fan-in ratio.
    pub fn from_size_with_width_scaled_head(
        size: scaling::ModelSize, seed: u64, backbone_learning_rate: f32, head_learning_rate: f32,
        reference_width: NonZeroUsize,
    ) -> TokenResult<SizedTokenModel> {
        let mut sized = Self::from_size_with_learning_rates(
            size, seed, backbone_learning_rate, head_learning_rate,
        )?;
        let scale = (reference_width.get() as f64 / sized.model.config.readout_width as f64)
            .sqrt() as f32;
        for weight in &mut sized.model.head {
            *weight *= scale;
        }
        Ok(sized)
    }

    /// Reuses a framework graph as a continuous backbone. Graph identities,
    /// synapse weights and biological parameters are kept. Only the Token
    /// embedding and head are initialized, and their scales are measured.
    pub fn from_network(
        vocab_size: usize,
        config: TokenConfig,
        network: Network,
        input_ids: Vec<NeuronId>,
        readout_ids: Vec<NeuronId>,
        params: ContinuousParams,
        external_amplitude: f32,
    ) -> TokenResult<Self> {
        config.validate()?;
        config.cell.validate()?;
        network.validate_indices()?;
        let roles = input_ids.iter().chain(&readout_ids);
        if vocab_size == 0
            || input_ids.len() != config.embedding_dim
            || readout_ids.len() != config.readout_width
            || roles.clone().collect::<BTreeSet<_>>().len() != input_ids.len() + readout_ids.len()
            || roles.clone().any(|id| network.neuron(*id).is_none())
        {
            return Err("import requires distinct live input and readout identities matching the configured widths and a nonempty vocabulary".into());
        }
        if network.synapses().any(|synapse| synapse.weight().get() > config.max_weight) {
            return Err("imported synapse exceeds the configured maximum magnitude".into());
        }

        Self::initialize(
            vocab_size, config, network, input_ids, readout_ids,
            Some(ContinuousStart::Imported { params, external_amplitude }),
        )
    }

    fn initialize(
        vocab_size: usize,
        config: TokenConfig,
        mut network: Network,
        input_ids: Vec<NeuronId>,
        readout_ids: Vec<NeuronId>,
        continuous: Option<ContinuousStart>,
    ) -> TokenResult<Self> {
        let mut rng = SplitMix64::new(config.seed);
        let direct = matches!(continuous, Some(ContinuousStart::Direct { .. }));
        let embedding_len = if direct { 0 } else {
            vocab_size.checked_mul(config.embedding_dim).ok_or("embedding size overflows")?
        };
        let head_len = if direct { 0 } else {
            vocab_size.checked_mul(config.readout_width).ok_or("readout size overflows")?
        };
        // Symmetric magnitudes would make identical neurons diverge only through
        // their inputs, so the start values are spread over a range. Their
        // absolute size does not matter: the calibration scales them until the
        // measured drive hits its target.
        if !matches!(continuous, Some(ContinuousStart::Imported { .. } | ContinuousStart::Direct { .. })) {
            let synapse_ids: Vec<SynapseId> = network.synapses().map(|synapse| synapse.id()).collect();
            for id in synapse_ids {
                let magnitude = rng.range(0.5, 1.0);
                network
                    .synapse_mut(id)
                    .ok_or("synapse disappeared during initialisation")?
                    .set_weight(Weight::new(magnitude)?)?;
            }
        }

        let embedding: Vec<f32> = (0..embedding_len)
            .map(|_| rng.range(-1.0, 1.0))
            .collect();
        let head = (0..head_len)
            .map(|_| rng.range(-0.1, 0.1))
            .collect();
        let head_bias = if direct { Vec::new() } else { vec![0.0_f32; vocab_size] };

        let routing = config.routing;
        let calibrated = if let Some(continuous) = continuous {
            let calibration = Calibration {
                config: &config, template: &network, routing, embedding: &embedding,
                channels: &BTreeMap::new(),
                bias_offsets: &BTreeMap::new(),
                memory_offsets: &BTreeMap::new(),
                slow_retention_offsets: &BTreeMap::new(),
                input_ids: &input_ids, readout_ids: &readout_ids,
            };
            match continuous {
                ContinuousStart::Calibrated(params) => {
                    calibration.continuous(params, 0.9, 0.95, Some(1.0), |execution| execution)?.0
                }
                ContinuousStart::Imported { params, external_amplitude } => {
                    let execution = IterativeExecution::new_continuous(
                        network.clone(), iterative_config(&config, routing), params,
                    )?;
                    let embedding_scale = calibration.continuous_embedding_scale(external_amplitude)?.0;
                    calibration.finish_continuous(execution, embedding_scale)?
                }
                ContinuousStart::Direct { params, external_amplitude } => {
                    // A calibration probe must not age cells born in the first
                    // training batch. Drop its transient state before cloning
                    // the immutable template and keep the original port order.
                    let mut probe = IterativeExecution::new_continuous(
                        network, iterative_config(&config, routing), params,
                    )?;
                    probe.set_noise_stream_state(!config.seed);
                    let measurement = measure_backbone(
                        &config, &mut probe, &embedding, &input_ids, &readout_ids, external_amplitude,
                    )?;
                    let execution = probe.continuous_template()?.spawn(!config.seed)?;
                    drop(probe);
                    let weight_budget = incoming_weight_sums(execution.network(), execution.edges())?;
                    Calibrated {
                        network: RebuildTemplate::capture(execution.network(), true),
                        execution,
                        embedding_scale: external_amplitude,
                        readout_scale: config.readout_scale,
                        weight_budget,
                        measurement,
                    }
                }
            }
        } else {
            calibrate(&config, &network, routing, &embedding, &input_ids, &readout_ids)?
        };
        let input_rows = rows_of(calibrated.execution.neuron_ids(), &input_ids)?;
        let readout_rows = rows_of(calibrated.execution.neuron_ids(), &readout_ids)?;

        let identity_maxima = (
            calibrated.execution.neuron_ids().last().copied().unwrap_or(NeuronId(0)),
            calibrated.execution.edges().synapse_ids().last().copied().unwrap_or(SynapseId(0)),
        );

        Ok(Self {
            graph_optimizer: optimizer(config.backbone_learning_rate)?,
            cell_training: None,
            host_optimizer: optimizer(config.head_learning_rate)?,
            config,
            vocab_size,
            execution: calibrated.execution,
            #[cfg(feature = "cuda")]
            cuda: None,
            routing,
            input_ids,
            readout_ids,
            input_rows,
            readout_rows,
            embedding,
            head,
            head_bias,
            quantized: None,
            attention_scales: None,
            attention_relative_bias: Vec::new(),
            slow_retention_groups: Vec::new(),
            embedding_scale: calibrated.embedding_scale,
            readout_scale: calibrated.readout_scale,
            readout_normalization: ReadoutNormalization::default(),
            weight_budget: calibrated.weight_budget,
            measurement: calibrated.measurement,
            template: calibrated.network,
            identity_maxima,
            rng,
            phase: None,
            inference: false,
        })
    }

    /// Number of tokens the model can read and write.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn is_direct(&self) -> bool {
        self.quantized.is_none() && self.embedding.is_empty()
    }

    /// The configuration the model was built with.
    pub fn config(&self) -> &TokenConfig {
        &self.config
    }

    /// Backbone cost of the live topology at the configured step limit.
    pub fn backbone_cost(&self) -> Option<scaling::BackboneCost> {
        scaling::BackboneCost::from_counts(
            self.execution.network().neuron_count() as u64,
            self.execution.network().synapse_count() as u128,
            u64::from(self.config.steps),
        )
    }

    /// Selects CUDA for cell transitions. The selection applies to subsequent
    /// executions rebuilt by training or checkpoint restore.
    #[cfg(feature = "cuda")]
    pub fn use_cuda(&mut self, ordinal: usize) -> TokenResult<()> {
        let backend = nerva::compute::CudaCompute::new(ordinal)?;
        self.execution.set_backend(Box::new(backend.clone()));
        self.cuda = Some(backend);
        Ok(())
    }

    /// Selects CUDA for cell transitions and compact synapse aggregation.
    /// The aggregation kernel is used for unrecorded continuous inference.
    #[cfg(feature = "cuda")]
    pub fn use_cuda_with_compact_synapse_aggregation(&mut self, ordinal: usize) -> TokenResult<()> {
        let backend = nerva::compute::CudaCompute::new(ordinal)?.with_compact_synapse_aggregation();
        self.execution.set_backend(Box::new(backend.clone()));
        self.cuda = Some(backend);
        Ok(())
    }

    /// Selects the reference CPU backend for future transitions.
    #[cfg(feature = "cuda")]
    pub fn use_cpu(&mut self) {
        self.execution.set_backend(Box::new(nerva::compute::CpuCompute));
        self.cuda = None;
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_backend(&self) -> Option<&nerva::compute::CudaCompute> {
        self.cuda.as_ref()
    }

    fn attach_backend(&self, execution: IterativeExecution) -> IterativeExecution {
        #[cfg(feature = "cuda")]
        if let Some(backend) = &self.cuda {
            return execution.with_backend(Box::new(backend.clone()));
        }
        execution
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
        incoming_weight_sums(self.execution.network(), self.execution.edges())
    }

    /// Factor between an embedding entry and the amplitude it injects.
    pub fn embedding_scale(&self) -> f32 {
        self.embedding_scale
    }

    /// Install a row-major FP32 input table before the first optimizer step.
    /// Each row follows [Self::input_ids]. External drive still multiplies the
    /// entries by [Self::embedding_scale]. Calibration measurements describe
    /// the original table. Use [Self::train_activity_language_fixed_input] to
    /// keep the table fixed on each Fast update.
    pub fn initialize_token_inputs(&mut self, values: &[f32]) -> TokenResult<()> {
        if self.inference || self.quantized.is_some()
            || self.graph_optimizer.steps() != 0 || self.host_optimizer.steps() != 0
        {
            return Err("input initialization requires an untrained FP32 model".into());
        }
        if values.len() != self.embedding.len()
            || !values.iter().all(|&x| (x * self.embedding_scale).is_finite())
        {
            return Err("expected one finite input row per token with finite scaled drive".into());
        }
        self.embedding.copy_from_slice(values);
        Ok(())
    }

    /// Overrides the embedding amplitude for subsequent tokens. Callers
    /// should reset the sequence to compare a different drive level.
    /// The stored calibration measurement describes the earlier calibration.
    pub fn use_embedding_scale(&mut self, scale: f32) -> TokenResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err("embedding scale must be finite and positive".into());
        }
        self.embedding_scale = scale;
        Ok(())
    }

    /// Estimates the effect of synapse-only changes under equal tokens,
    /// reset state and noise. The budget describes real arithmetic.
    pub fn synapse_perturbation_bounds(
        &self,
        perturbed: &Self,
        slow_scale: f32,
    ) -> TokenResult<nerva::runtime::iterative::stability::WeightPerturbationBounds> {
        let external_bound = self.synapse_comparison_input_limit(perturbed)?;
        Ok(nerva::runtime::iterative::stability::continuous_weight_perturbation(
            &self.execution, &perturbed.execution, external_bound, slow_scale,
        )?)
    }

    /// Builds a weight-error probe that uses subsequent reference activities.
    pub fn synapse_perturbation_probe(
        &self,
        perturbed: &Self,
        slow_scale: f32,
    ) -> TokenResult<nerva::runtime::iterative::stability::WeightPerturbationProbe> {
        let external_bound = self.synapse_comparison_input_limit(perturbed)?;
        Ok(nerva::runtime::iterative::stability::continuous_weight_perturbation_probe(
            &self.execution, &perturbed.execution, external_bound, slow_scale,
        )?)
    }

    /// Builds a coordinate-only probe, including thresholded and budgeted routing.
    pub fn synapse_coordinate_probe(
        &self,
        perturbed: &Self,
        slow_scale: f32,
    ) -> TokenResult<nerva::runtime::iterative::stability::WeightPerturbationProbe> {
        let external_bound = self.synapse_comparison_input_limit(perturbed)?;
        Ok(nerva::runtime::iterative::stability::continuous_coordinate_perturbation_probe(
            &self.execution, &perturbed.execution, external_bound, slow_scale,
        )?)
    }

    fn synapse_comparison_input_limit(&self, perturbed: &Self) -> TokenResult<f32> {
        if self.quantized.is_some() || perturbed.quantized.is_some()
            || self.vocab_size != perturbed.vocab_size
            || self.input_ids != perturbed.input_ids
            || self.embedding != perturbed.embedding
            || self.embedding_scale != perturbed.embedding_scale
            || self.execution.config().halting.mode != HaltingMode::Fixed
            || self.execution.noise_stream_state() != perturbed.execution.noise_stream_state()
        {
            return Err("synapse perturbation requires matching FP32 embeddings, fixed halting and noise streams".into());
        }
        Ok(self.embedding.iter()
            .map(|&entry| (entry * self.embedding_scale).abs())
            .fold(0.0, f32::max))
    }

    /// Divisor between a readout deviation and a feature.
    pub fn readout_scale(&self) -> f32 {
        self.readout_scale
    }

    /// Chooses the readout transform for subsequent inference and training.
    pub fn use_readout_normalization(&mut self, normalization: ReadoutNormalization) -> TokenResult<()> {
        normalization.validate()?;
        self.readout_normalization = normalization;
        Ok(())
    }

    /// Enables trainable diagonal query, key and value projections for attention.
    /// The projections start at identity and use the readout learning rate.
    pub fn enable_trainable_attention_scales(&mut self) -> TokenResult<()> {
        if self.inference {
            return Err("attention training requires a training model".into());
        }
        self.attention_scales.get_or_insert_with(|| {
            crate::attention::AttentionScales::filled(self.config.readout_width, 1.0)
        });
        Ok(())
    }

    /// Enables a trainable score bias indexed by causal distance.
    /// Changing the bin count initializes a new zero-filled table.
    /// Calling again with the same bin count preserves learned values.
    pub fn enable_trainable_attention_relative_bias(&mut self, bins: NonZeroUsize) -> TokenResult<()> {
        if self.inference {
            return Err("attention training requires a training model".into());
        }
        let bins = bins.get();
        if self.attention_relative_bias.len() != bins {
            let mut bias = Vec::new();
            bias.try_reserve_exact(bins)?;
            bias.resize(bins, 0.0);
            self.attention_relative_bias = bias;
        }
        Ok(())
    }

    /// Replaces the trainable relative attention bias with an explicit initial table.
    pub fn initialize_attention_relative_bias(&mut self, values: Vec<f32>) -> TokenResult<()> {
        if self.inference {
            return Err("attention training requires a training model".into());
        }
        if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
            return Err("attention relative bias requires a nonempty finite table".into());
        }
        self.attention_relative_bias = values;
        Ok(())
    }

    /// Returns the score-bias table indexed by causal distance.
    pub fn attention_relative_bias(&self) -> &[f32] {
        &self.attention_relative_bias
    }

    /// Captures the parameters, optimizer state and sampling generator.
    pub fn training_checkpoint(&self) -> TokenResult<TokenTrainingCheckpoint> {
        self.snapshot(true)
    }

    pub(crate) fn snapshot(&self, training: bool) -> TokenResult<TokenTrainingCheckpoint> {
        if training && self.quantized.is_some() {
            return Err("quantized weights belong to an inference export".into());
        }
        let edges = self.execution.edges();
        let parameters =
            ParameterBuffers::from_execution(self.execution.network(), edges, &self.routing)?;
        Ok(TokenTrainingCheckpoint {
            config: self.config.clone(),
            gate_channels: self.execution.channel_overrides().keys().copied().collect(),
            bias_offsets: self.execution.continuous_bias_offsets().clone(),
            memory_offsets: self.execution.continuous_memory_offsets().clone(),
            cell_training: if training { self.cell_training.clone() } else { None },
            slow_retention_groups: self.slow_retention_groups.clone(),
            attention_scales: self.attention_scales.clone(),
            attention_relative_bias: self.attention_relative_bias.clone(),
            halting: (self.execution.config().halting != HaltingConfig::fixed(self.config.steps))
                .then_some(self.execution.config().halting),
            vocab_size: self.vocab_size,
            graph: TrainingCheckpoint::capture(
                if training { self.graph_optimizer.steps() } else { 0 },
                edges,
                &parameters,
                training.then_some(&self.graph_optimizer),
            ),
            topology: self.template.materialize(&self.execution)?,
            input_ids: self.input_ids.clone(),
            readout_ids: self.readout_ids.clone(),
            identity_maxima: self.identity_maxima,
            measurement: self.measurement,
            embedding_scale: self.embedding_scale,
            readout_scale: self.readout_scale,
            readout_normalization: self.readout_normalization,
            weight_budget: self.weight_budget,
            continuous: self.execution.continuous_params(),
            noise_stream: self.execution.noise_stream_state(),
            host_values: self.host_values(),
            host_optimizer: (training && !self.is_direct()).then(|| self.host_optimizer.clone()),
            rng: self.rng.clone(),
            phase: self.phase.clone().filter(|_| training),
            inference: !training || self.inference,
        })
    }

    /// Replaces this model's training state with a compatible checkpoint.
    pub fn restore_training_checkpoint(
        &mut self,
        checkpoint: &TokenTrainingCheckpoint,
    ) -> TokenResult<()> {
        if checkpoint.config != self.config || checkpoint.vocab_size != self.vocab_size {
            return Err("training checkpoint requires the same model configuration and vocabulary size".into());
        }

        let restored = Self::from_checkpoint(checkpoint)?;
        #[cfg(feature = "cuda")]
        let restored = {
            let mut restored = restored;
            if let Some(cuda) = &self.cuda {
                restored.cuda = Some(cuda.clone());
                restored.execution.set_backend(Box::new(cuda.clone()));
            }
            restored
        };
        *self = restored;
        Ok(())
    }

    /// Builds a model directly from a snapshot, preserving saved calibration
    /// and topology. The runtime starts with fresh sequence activity on CPU.
    pub fn from_checkpoint(checkpoint: &TokenTrainingCheckpoint) -> TokenResult<Self> {
        Self::from_snapshot(checkpoint, None)
    }

    pub(crate) fn from_snapshot(
        checkpoint: &TokenTrainingCheckpoint,
        quantized: Option<QuantizedTokenWeights>,
    ) -> TokenResult<Self> {
        Self::restore_snapshot(checkpoint, quantized, false)
    }

    fn restore_snapshot(
        checkpoint: &TokenTrainingCheckpoint,
        quantized: Option<QuantizedTokenWeights>,
        direct: bool,
    ) -> TokenResult<Self> {
        checkpoint.readout_normalization.validate()?;
        let config = &checkpoint.config;
        config.validate()?;
        config.cell.validate()?;
        let topology = &checkpoint.topology;
        topology.validate_indices()?;
        let vocab = checkpoint.vocab_size;
        let embedding_end = if direct { 0 } else { vocab.checked_mul(config.embedding_dim)
            .ok_or("checkpoint embedding dimensions overflow")? };
        let head_len = if direct { 0 } else { vocab.checked_mul(config.readout_width)
            .ok_or("checkpoint readout dimensions overflow")? };
        let head_end = embedding_end.checked_add(head_len).ok_or("checkpoint dimensions overflow")?;
        let host_bias_start = if let Some(weights) = &quantized {
            weights.embedding.validate(vocab, config.embedding_dim)?;
            weights.head.validate(vocab, config.readout_width)?;
            0
        } else {
            head_end
        };
        let bias_end = host_bias_start.checked_add(if direct { 0 } else { vocab })
            .ok_or("checkpoint dimensions overflow")?;
        if direct && (quantized.is_some() || !neural_token::valid_checkpoint(checkpoint)) {
            return Err("invalid direct neural token checkpoint".into());
        }
        if vocab == 0 || bias_end.checked_add(3) != Some(checkpoint.host_values.len())
            || !checkpoint.host_values.iter().all(|value| value.is_finite())
            || checkpoint.input_ids.len() != config.embedding_dim
            || checkpoint.readout_ids.len() != config.readout_width
        {
            return Err("invalid checkpoint host parameter or neuron layout".into());
        }
        validate_indexed_neuron_ports(topology, &checkpoint.input_ids, &checkpoint.readout_ids)?;
        let measurement = checkpoint.measurement;
        if ![
            measurement.drive, measurement.input_deviation, measurement.feature_rms,
            measurement.max_output, measurement.aggregated_edges, checkpoint.weight_budget,
        ].iter().all(|value| value.is_finite() && *value >= 0.0)
            || ![checkpoint.embedding_scale, checkpoint.readout_scale]
                .iter().all(|value| value.is_finite() && *value > 0.0)
        {
            return Err("invalid checkpoint calibration".into());
        }
        if let Some(phase) = &checkpoint.phase {
            phase.scheduler.config().validate()?;
            phase.scheduler.policy().validate()?;
        }
        for neuron in topology.neurons() {
            neuron.params().validate()?;
            if neuron.id() > checkpoint.identity_maxima.0 {
                return Err("checkpoint neuron exceeds the historical identity range".into());
            }
            neuron.position().validate()?;
            let mut record = neuron.clone();
            record.apply_numerical_state(neuron.numerical_state())?;
        }
        if topology.synapses().any(|synapse| synapse.id() > checkpoint.identity_maxima.1) {
            return Err("checkpoint synapse exceeds the historical identity range".into());
        }

        let mut network = topology.clone();
        let edges = EdgeTable::from_network(&network, None, &Default::default())?;
        let weights = checkpoint.graph.values.get(..edges.len()).ok_or("missing checkpoint weights")?;
        if weights.iter().any(|value| !value.is_finite() || *value < 0.0 || *value > config.max_weight) {
            return Err("invalid checkpoint synapse magnitude".into());
        }
        let mut routing = config.routing;
        checkpoint.graph.restore(
            &mut network,
            &edges,
            &mut routing,
            Weight::new(0.0)?,
            Weight::new(config.max_weight)?,
        )?;
        let mut graph_optimizer = optimizer(config.backbone_learning_rate)?;
        checkpoint.graph.restore_optimizer(&mut graph_optimizer)?;
        let runtime = iterative_config(config, routing);
        let mut execution = match checkpoint.continuous {
            Some(params) => IterativeExecution::new_continuous(network, runtime, params)?,
            None => IterativeExecution::new(network, runtime)?,
        };
        if let Some(halting) = checkpoint.halting {
            validate_token_halting(config, checkpoint.continuous, halting)?;
            execution.set_halting(halting)?;
        }
        if !checkpoint.gate_channels.is_empty() {
            set_token_gate_channels(&mut execution, checkpoint.gate_channels.iter().copied())?;
        }
        if !checkpoint.bias_offsets.is_empty() {
            execution.set_continuous_bias_offsets(checkpoint.bias_offsets.clone())?;
        }
        if !checkpoint.memory_offsets.is_empty() {
            execution.set_continuous_memory_offsets(checkpoint.memory_offsets.clone())?;
        }
        slow_retention::install(&mut execution, &checkpoint.slow_retention_groups)?;
        execution.set_noise_stream_state(checkpoint.noise_stream);

        let input_rows = rows_of(execution.neuron_ids(), &checkpoint.input_ids)?;
        let readout_rows = rows_of(execution.neuron_ids(), &checkpoint.readout_ids)?;
        let mut host_optimizer = optimizer(config.head_learning_rate)?;
        if let Some(saved) = &checkpoint.host_optimizer {
            if !saved.moment_synapse_ids().is_empty()
                || (!saved.first_moments().is_empty()
                    && saved.first_moments().len() != checkpoint.host_values.len())
            {
                return Err("invalid checkpoint host optimizer shape".into());
            }
            host_optimizer.restore_state(
                saved.steps(), saved.first_moments().to_vec(), saved.second_moments().to_vec(),
                saved.parameter_updates().to_vec(), Vec::new(),
            )?;
        }

        if let Some(scales) = &checkpoint.attention_scales {
            scales.validate(config.readout_width)?;
        }
        if checkpoint.attention_relative_bias.iter().any(|value| !value.is_finite()) {
            return Err("invalid checkpoint attention relative bias".into());
        }
        Ok(Self {
            config: config.clone(),
            attention_relative_bias: checkpoint.attention_relative_bias.clone(),
            slow_retention_groups: checkpoint.slow_retention_groups.clone(),
            attention_scales: checkpoint.attention_scales.clone(),
            vocab_size: vocab,
            execution,
            #[cfg(feature = "cuda")]
            cuda: None,
            routing,
            input_ids: checkpoint.input_ids.clone(),
            readout_ids: checkpoint.readout_ids.clone(),
            input_rows,
            readout_rows,
            embedding: if quantized.is_some() { Vec::new() } else { checkpoint.host_values[..embedding_end].to_vec() },
            head: if quantized.is_some() { Vec::new() } else { checkpoint.host_values[embedding_end..head_end].to_vec() },
            head_bias: checkpoint.host_values[host_bias_start..bias_end].to_vec(),
            inference: checkpoint.inference || quantized.is_some(),
            quantized,
            embedding_scale: checkpoint.embedding_scale,
            readout_scale: checkpoint.readout_scale,
            readout_normalization: checkpoint.readout_normalization,
            weight_budget: checkpoint.weight_budget,
            measurement,
            template: RebuildTemplate::capture(&checkpoint.topology, direct),
            identity_maxima: checkpoint.identity_maxima,
            graph_optimizer,
            cell_training: checkpoint.cell_training.clone(),
            host_optimizer,
            rng: checkpoint.rng.clone(),
            phase: checkpoint.phase.clone(),
        })
    }

    /// Installs a phase schedule and starts a fresh evidence window.
    pub fn use_phase_scheduler(&mut self, scheduler: PhaseScheduler) {
        self.phase = Some(PhaseProgress { scheduler, updates: 0, pending_changes: 0 });
        self.inference = self.quantized.is_some();
    }

    /// The installed training schedule, including its evaluation counters.
    pub fn phase_scheduler(&self) -> Option<&PhaseScheduler> {
        self.phase.as_ref().map(|progress| &progress.scheduler)
    }

    /// Finishes an evaluation window using a comparable quality measurement
    /// supplied by the caller. Larger values mean better quality.
    pub fn observe_training_quality(
        &mut self,
        quality: f32,
        budgets: PhaseBudgets,
    ) -> TokenResult<Option<Transition>> {
        if self.inference || !quality.is_finite() {
            return Err("training evidence requires a finite score during training".into());
        }
        let progress = self.phase.as_mut().ok_or("training schedule is not installed")?;
        let evidence = PhaseEvidence {
            quality,
            structural_changes: progress.pending_changes,
            neurons: self.execution.network().neuron_count() as u64,
            synapses: self.execution.network().synapse_count() as u64,
            updates: progress.updates,
            neuron_budget: budgets.neurons,
            synapse_budget: budgets.synapses,
            update_budget: budgets.updates,
        };
        let transition = progress.scheduler.evaluate(&evidence);
        progress.pending_changes = 0;
        Ok(transition)
    }

    /// Freezes parameters and topology while forward routing stays active.
    pub fn enter_inference(&mut self) {
        self.inference = true;
    }

    /// Converts the token embedding and linear readout to INT8 for inference.
    /// The graph and recurrent state retain their original numerical precision.
    pub fn quantize_inference(&mut self) -> TokenResult<QuantizationReport> {
        if let Some(report) = self.quantization_report() {
            return Ok(report);
        }
        let embedding = QuantizedRows::new(&self.embedding, self.config.embedding_dim)?;
        let head = QuantizedRows::new(&self.head, self.config.readout_width)?;
        self.quantized = Some(QuantizedTokenWeights { embedding, head });
        self.embedding = Vec::new();
        self.head = Vec::new();
        self.host_optimizer = optimizer(self.config.head_learning_rate)?;
        self.graph_optimizer = optimizer(self.config.backbone_learning_rate)?;
        self.phase = None;
        self.enter_inference();
        Ok(self.quantization_report().expect("weights were quantized"))
    }

    /// Creates an inference copy with synapse magnitudes rounded through INT8.
    /// The graph retains FP32 storage and uses the same CPU/CUDA execution path.
    pub fn inference_with_rounded_synapses(
        &self,
    ) -> TokenResult<(Self, nerva::compute::tensor::quantization::SynapseQuantization)> {
        let mut model = Self::from_snapshot(&self.snapshot(false)?, self.quantized.clone())?;
        let report = nerva::compute::tensor::quantization::round_incoming_synapses_int8(
            model.execution.network_mut(),
        )?;
        model.execution.refresh_edges()?;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            model.cuda = Some(cuda.clone());
            model.execution.set_backend(Box::new(cuda.clone()));
        }
        Ok((model, report))
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn use_quantized_synaptic_magnitudes(
        &mut self,
        weights: &nerva::compute::tensor::quantization::QuantizedSynapses,
    ) -> TokenResult<()> {
        self.execution.use_quantized_synaptic_magnitudes(weights)?;
        Ok(())
    }

    /// Storage cost of the two matrices after INT8 conversion.
    pub fn quantization_report(&self) -> Option<QuantizationReport> {
        self.quantized.as_ref().map(|weights| QuantizationReport {
            fp32_bytes: self.vocab_size * (self.config.embedding_dim + self.config.readout_width)
                * size_of::<f32>(),
            int8_bytes: weights.embedding.value_bytes() + weights.head.value_bytes(),
        })
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn quantized_weights(&self) -> Option<&QuantizedTokenWeights> {
        self.quantized.as_ref()
    }

    /// Current policy if a training schedule or inference mode is active.
    pub fn phase_settings(&self) -> Option<PhaseSettings> {
        if self.inference {
            Some(PhaseSettings::inference())
        } else {
            self.phase_scheduler().map(PhaseScheduler::settings)
        }
    }

    /// Enables trainable bias offsets on the specified continuous neurons.
    /// The shared bias stays fixed while this map contains any entries.
    pub fn use_trainable_bias_offsets(
        &mut self,
        offsets: BTreeMap<NeuronId, f32>,
    ) -> TokenResult<()> {
        self.execution.set_continuous_bias_offsets(offsets)?;
        Ok(())
    }

    /// Enables trainable additive state factors on the specified neurons.
    /// The shared factor stays fixed while this map contains any entries.
    pub fn use_trainable_memory_offsets(
        &mut self,
        offsets: BTreeMap<NeuronId, f32>,
    ) -> TokenResult<()> {
        self.execution.set_continuous_memory_offsets(offsets)?;
        Ok(())
    }

    /// Replaces the set of connections that modulate target gates without
    /// carrying an amplitude. Identifiers must belong to the current graph.
    pub fn use_gate_channels(&mut self, synapses: &[SynapseId]) -> TokenResult<()> {
        set_token_gate_channels(&mut self.execution, synapses.iter().copied())?;
        Ok(())
    }

    /// Selects per-token halting without changing activations or weights.
    /// The policy uses the model's configured maximum step count.
    pub fn use_halting(&mut self, halting: HaltingConfig) -> TokenResult<()> {
        validate_token_halting(&self.config, self.execution.continuous_params(), halting)?;
        self.execution.set_halting(halting)?;
        Ok(())
    }

    /// Selects the continuous backbone and resets its activity.
    ///
    /// The graph, routing, embeddings and readout retain their trained values.
    /// This mode differentiates every internal step of each token. State
    /// crosses token boundaries in the forward pass only.
    pub fn use_continuous_backbone(&mut self, params: ContinuousParams) -> TokenResult<()> {
        let mut execution = IterativeExecution::new_continuous(
            self.execution.network().clone(),
            self.execution.config().clone(),
            params,
        )?;
        copy_execution_overrides(&self.execution, &mut execution)?;
        self.execution = self.attach_backend(execution);
        self.execution.set_noise_stream_state(!self.config.seed);
        Ok(())
    }

    /// Selects and calibrates a Tanh backbone for a desired contraction bound.
    /// Recalibration changes the input and readout scales and starts fresh graph
    /// and host optimizers. Previously trained embeddings and head values persist.
    pub fn calibrate_continuous_backbone(
        &mut self,
        params: ContinuousParams,
        external_amplitude: f32,
        max_gain: f64,
    ) -> TokenResult<StabilityBounds> {
        self.calibrate_weighted_continuous_backbone(params, external_amplitude, max_gain, 1.0)
    }

    /// Calibrates against a weighted state distance. The slow-state distance
    /// is divided by `slow_scale` before taking the maximum with activity.
    pub fn calibrate_weighted_continuous_backbone(
        &mut self,
        params: ContinuousParams,
        external_amplitude: f32,
        max_gain: f64,
        slow_scale: f32,
    ) -> TokenResult<StabilityBounds> {
        self.calibrate_continuous(params, external_amplitude, max_gain, Some(slow_scale))
            .map(|(bounds, _)| bounds)
    }

    /// Calibrates the backbone and returns its bounds and derived slow-state scale.
    pub fn calibrate_continuous_with_auto_scale(
        &mut self,
        params: ContinuousParams,
        external_amplitude: f32,
        max_gain: f64,
    ) -> TokenResult<(StabilityBounds, f32)> {
        self.calibrate_continuous(params, external_amplitude, max_gain, None)
    }

    fn calibrate_continuous(
        &mut self,
        params: ContinuousParams,
        external_amplitude: f32,
        max_gain: f64,
        slow_scale: Option<f32>,
    ) -> TokenResult<(StabilityBounds, f32)> {
        if self.inference || !external_amplitude.is_finite() || external_amplitude <= 0.0 {
            return Err("calibration requires training mode and a finite positive external amplitude".into());
        }
        let calibration = Calibration {
            config: &self.config, template: self.execution.network(), routing: self.routing,
            channels: self.execution.channel_overrides(),
            bias_offsets: self.execution.continuous_bias_offsets(),
            memory_offsets: self.execution.continuous_memory_offsets(),
            slow_retention_offsets: self.execution.continuous_slow_retention_offsets(),
            embedding: &self.embedding, input_ids: &self.input_ids, readout_ids: &self.readout_ids,
        };
        let (mut calibrated, bounds, slow_scale) = calibration.continuous(
            params,
            external_amplitude,
            max_gain,
            slow_scale,
            |execution| self.attach_backend(execution),
        )?;
        let graph_optimizer = optimizer(self.config.backbone_learning_rate)?;
        let host_optimizer = optimizer(self.config.head_learning_rate)?;

        calibrated.execution.set_halting(self.execution.config().halting)?;
        self.template = calibrated.network;
        self.execution = calibrated.execution;
        self.embedding_scale = calibrated.embedding_scale;
        self.readout_scale = calibrated.readout_scale;
        self.weight_budget = calibrated.weight_budget;
        self.measurement = calibrated.measurement;
        self.graph_optimizer = graph_optimizer;
        self.host_optimizer = host_optimizer;
        Ok((bounds, slow_scale))
    }

    /// Returns every neuron to its initial dynamical state.
    ///
    /// Timestamps keep advancing, so a new sequence starts from resting
    /// potentials without the simulation clock running backwards.
    pub fn reset_state(&mut self) -> TokenResult<()> {
        self.execution.reset()?;
        Ok(())
    }

    /// External drive for running the same token on a diagnostic graph lane.
    /// Does not advance the model or the lane.
    pub fn token_drive(&mut self, token: usize) -> TokenResult<Vec<(NeuronId, f32)>> {
        self.sequence_parts().0.token_input(token)
    }

    /// Process one token with a transient edge state. The write takes effect
    /// after scoring and is therefore visible starting with the next token.
    /// The caller can independently close either the read or the write gate.
    pub fn forward_with_synaptic_trace(
        &mut self,
        token: usize,
        retention: f32,
        read: bool,
        write: f32,
    ) -> TokenResult<TokenStep> {
        if self.execution.continuous_params().is_none()
            || !(0.0..=1.0).contains(&retention)
            || !(0.0..=1.0).contains(&write)
            || token >= self.vocab_size
        {
            return Err("invalid synaptic trace token transition".into());
        }
        let activity = |row: &[f32]| row.iter().map(|x| x.clamp(-1.0, 1.0)).collect::<Vec<_>>();
        let previous = activity(self.execution.outputs());
        self.execution.set_synaptic_trace_read(read);
        let result = self.forward(token);
        self.execution.set_synaptic_trace_read(false);
        let result = result?;
        let current = activity(self.execution.outputs());
        self.execution.advance_synaptic_trace(&previous, &current, retention, write)?;
        Ok(result)
    }

    /// Forget the transient edge state while retaining neuron activity.
    pub fn clear_synaptic_trace(&mut self) {
        self.execution.clear_synaptic_trace();
    }

    /// Process one token with read and write decisions inside the runtime.
    /// Retention is a fixed experiment setting for the session.
    pub fn forward_with_intrinsic_trace(
        &mut self,
        token: usize,
        retention: f32,
    ) -> TokenResult<TokenStep> {
        let (model, execution) = self.sequence_parts();
        let external = model.token_input(token)?;
        let report = execution.run_intrinsic_trace(&external, retention)?;
        model.project(execution.outputs(), report.steps, report.spikes)
    }

    /// Set a shared local rule for enabled trace reads in this session.
    /// Each synapse computes its own strength at every internal step.
    /// `None` restores full reads. The stored trace and write rule are unchanged.
    pub fn set_synaptic_read_gate(&mut self, gate: Option<crate::SynapticReadGate>) {
        self.execution.set_synaptic_read_gate(gate);
    }

    /// Configure local transmission dynamics for continuous inference. Set
    /// once per session, as reconfiguration starts fresh transmission states.
    /// The synaptic trace is independent and survives reconfiguration.
    pub fn set_transmission_dynamics(
        &mut self,
        dynamics: Option<crate::TransmissionDynamics>,
    ) -> TokenResult<()> {
        self.execution.set_transmission_dynamics(dynamics)?;
        Ok(())
    }

    /// Process one token with a fitted local synaptic write rule. Pass the
    /// same gate and retention across the sequence. Each edge derives its
    /// write strength from local activity and the previous trace.
    pub fn forward_with_gated_trace(
        &mut self,
        token: usize,
        retention: f32,
        gate: crate::SynapticWriteGate,
    ) -> TokenResult<TokenStep> {
        self.forward_with_gated_trace_observed(token, retention, gate, |_, _, _, _| {})
    }

    /// Reference transition with the same edge diagnostics as the event stream.
    pub fn forward_with_gated_trace_observed(
        &mut self, token: usize, retention: f32, gate: crate::SynapticWriteGate,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> TokenResult<TokenStep> {
        let (model, execution) = self.sequence_parts();
        let external = model.token_input(token)?;
        let report = execution.run_gated_trace_observed(&external, retention, gate, observe)?;
        model.project(execution.outputs(), report.steps, report.spikes)
    }

    /// Processes one token and returns the scores for the next one.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        let (model, execution) = self.sequence_parts();
        let external = model.token_input(token)?;
        let report = execution.run_inference(&external)?;
        model.project(execution.outputs(), report.steps, report.spikes)
    }

    pub(crate) fn advance_readout_features(&mut self, token: usize) -> TokenResult<TokenStep> {
        let (model, execution) = self.sequence_parts();
        let report = execution.run_inference(&model.token_input(token)?)?;
        let raw = model.gather_readout(std::iter::once(execution.outputs()));
        Ok(TokenStep {
            logits: Vec::new(),
            features: model.normalize_readout_rows(&raw)?,
            spikes: report.spikes,
            steps: report.steps,
        })
    }

    /// Runs one reference token and advances the supplied probe's error budget.
    /// The probe must have been built from this model's current parameters.
    pub fn forward_with_synapse_probe(
        &mut self,
        token: usize,
        probe: &nerva::runtime::iterative::stability::WeightPerturbationProbe,
        initial_error: f64,
    ) -> TokenResult<(TokenStep, f64)> {
        self.forward_with_probe(token, probe, Some(initial_error), None)
    }

    /// Advances a scalar diagnostic and per-neuron error radii in one run.
    pub fn forward_with_coordinate_probe(
        &mut self,
        token: usize,
        probe: &nerva::runtime::iterative::stability::WeightPerturbationProbe,
        initial_error: f64,
        coordinates: &mut nerva::runtime::iterative::stability::CoordinatePerturbation,
    ) -> TokenResult<(TokenStep, f64)> {
        self.forward_with_probe(token, probe, Some(initial_error), Some(coordinates))
    }

    /// Advances a coordinate-only probe without assuming a global gain.
    pub fn forward_with_synapse_coordinates(
        &mut self,
        token: usize,
        probe: &nerva::runtime::iterative::stability::WeightPerturbationProbe,
        coordinates: &mut nerva::runtime::iterative::stability::CoordinatePerturbation,
    ) -> TokenResult<TokenStep> {
        self.forward_with_probe(token, probe, None, Some(coordinates))
            .map(|(step, _)| step)
    }

    fn forward_with_probe(
        &mut self,
        token: usize,
        probe: &nerva::runtime::iterative::stability::WeightPerturbationProbe,
        initial_error: Option<f64>,
        coordinates: Option<&mut nerva::runtime::iterative::stability::CoordinatePerturbation>,
    ) -> TokenResult<(TokenStep, f64)> {
        let (model, execution) = self.sequence_parts();
        let initial = execution.outputs().to_vec();
        let report = execution.run(&model.token_input(token)?)?;
        let error = initial_error
            .map_or(Ok(0.0), |error| probe.after_run(error, &initial, &report))?;
        if let Some(coordinates) = coordinates {
            probe.advance_coordinates(coordinates, &initial, &report)?;
        }
        let spikes = report.step_reports.iter().map(|report| report.spikes.len()).sum();
        Ok((model.project(&report.outputs, report.steps, spikes)?, error))
    }

    /// Propagates per-neuron error radii through the calibrated readout centering.
    pub fn centered_readout_error_bounds(
        &self,
        budget: &nerva::runtime::iterative::stability::CoordinatePerturbation,
    ) -> TokenResult<Vec<f64>> {
        self.validate_centered_activity_budget(budget)?;
        let errors: Vec<_> = self.readout_rows.iter().map(|&row| budget.activity()[row]).collect();
        let scale = f64::from(self.readout_scale);
        let width = errors.len() as f64;
        let sum: f64 = errors.iter().sum();
        // One coordinate appears in both the readout and its mean.
        Ok(errors.into_iter().map(|error| {
            (error * (1.0 - 1.0 / width) + (sum - error) / width) / scale
        }).collect())
    }

    /// Bounds each pairwise logit margin directly from the activity radii.
    /// Centering the weight difference preserves the shared mean correction
    /// before the absolute values are taken. Arithmetic is diagnostic f64.
    pub fn centered_activity_margin_winner(
        &self,
        features: &[f32],
        budget: &nerva::runtime::iterative::stability::CoordinatePerturbation,
    ) -> TokenResult<Option<usize>> {
        self.validate_centered_activity_budget(budget)?;
        let (scores, winner) = self.readout_reference_scores(features)?;
        let width = features.len();
        let winner_weights = &self.head[winner * width..(winner + 1) * width];
        for (index, row) in self.head.chunks_exact(width).enumerate() {
            if index == winner {
                continue;
            }
            let differences = || winner_weights.iter().zip(row)
                .map(|(&a, &b)| f64::from(a) - f64::from(b));
            let mean = differences().sum::<f64>() / width as f64;
            let error = differences().zip(&self.readout_rows)
                .map(|(difference, &row)| (difference - mean).abs() * budget.activity()[row])
                .sum::<f64>() / f64::from(self.readout_scale);
            if !error.is_finite() {
                return Err("readout margin diagnostic overflowed".into());
            }
            if scores[winner] - scores[index] <= error {
                return Ok(None);
            }
        }
        Ok(Some(winner))
    }

    fn validate_centered_activity_budget(
        &self,
        budget: &nerva::runtime::iterative::stability::CoordinatePerturbation,
    ) -> TokenResult<()> {
        if self.readout_normalization != ReadoutNormalization::CalibratedCentering
            || budget.activity().len() != self.execution.edges().rows()
        {
            return Err("coordinate budget requires matching rows and calibrated centering".into());
        }
        Ok(())
    }

    /// Projects the final continuous activity after a fixed-point solve for
    /// one token. The report distinguishes reaching the weighted tolerance
    /// from exhausting the configured step limit.
    pub fn forward_to_fixed_point(
        &mut self,
        token: usize,
        tolerance: f64,
        slow_scale: f32,
    ) -> TokenResult<(TokenStep, FixedPointReport)> {
        let (model, execution) = self.sequence_parts();
        let external = model.token_input(token)?;
        let report = run_to_fixed_point(execution, &external, tolerance, slow_scale)?;
        let step = model.project(execution.outputs(), report.steps, 0)?;
        Ok((step, report))
    }

    /// Checks the strict winning-token margin for a fixed FP32 head under
    /// a uniform bound on the real-valued change of each readout coordinate.
    /// The diagnostic uses f64 and does not model floating-point roundoff.
    pub fn readout_margin_winner(
        &self,
        features: &[f32],
        feature_error: f64,
    ) -> TokenResult<Option<usize>> {
        if !feature_error.is_finite() || feature_error < 0.0 {
            return Err("readout margin diagnostic requires a finite nonnegative error".into());
        }
        let (scores, winner) = self.readout_reference_scores(features)?;
        let errors = self.head.chunks_exact(features.len())
            .map(|row| row.iter().map(|&weight| f64::from(weight).abs()).sum::<f64>() * feature_error)
            .collect::<Vec<_>>();
        if errors.iter().any(|error| !error.is_finite()) {
            return Err("readout margin diagnostic overflowed".into());
        }
        Ok(scores.iter().zip(&errors).enumerate().all(|(index, (&score, &error))| {
            index == winner || scores[winner] - score > errors[winner] + error
        }).then_some(winner))
    }

    /// Checks the strict winning-token margin using one bound per coordinate
    /// and the difference between the winner's and competitor's weight rows.
    /// The diagnostic uses f64 and does not model floating-point roundoff.
    pub fn readout_pairwise_margin_winner(
        &self,
        features: &[f32],
        feature_errors: &[f64],
    ) -> TokenResult<Option<usize>> {
        if feature_errors.len() != features.len()
            || feature_errors.iter().any(|error| !error.is_finite() || *error < 0.0)
        {
            return Err("readout margin diagnostic requires one finite nonnegative error per feature".into());
        }
        let (scores, winner) = self.readout_reference_scores(features)?;
        let width = features.len();
        let winner_weights = &self.head[winner * width..(winner + 1) * width];
        for (index, row) in self.head.chunks_exact(width).enumerate() {
            if index == winner {
                continue;
            }
            let error: f64 = winner_weights.iter().zip(row).zip(feature_errors)
                .map(|((&a, &b), &error)| (f64::from(a) - f64::from(b)).abs() * error)
                .sum();
            if !error.is_finite() {
                return Err("readout margin diagnostic overflowed".into());
            }
            if scores[winner] - scores[index] <= error {
                return Ok(None);
            }
        }
        Ok(Some(winner))
    }

    fn readout_reference_scores(&self, features: &[f32]) -> TokenResult<(Vec<f64>, usize)> {
        if self.quantized.is_some() {
            return Err("readout margin diagnostic requires a fixed FP32 head".into());
        }
        let width = self.config.readout_width;
        if features.len() != width || features.iter().any(|value| !value.is_finite()) {
            return Err("readout margin diagnostic requires finite readout features".into());
        }
        let scores: Vec<_> = self.head.chunks_exact(width).zip(&self.head_bias)
            .map(|(row, &bias)| {
                f64::from(bias) + row.iter().zip(features)
                    .map(|(&weight, &feature)| f64::from(weight) * f64::from(feature))
                    .sum::<f64>()
            })
            .collect();
        if scores.iter().any(|score| !score.is_finite()) {
            return Err("readout margin diagnostic overflowed".into());
        }
        let (winner, _) = scores.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .ok_or("readout requires a nonempty vocabulary")?;
        Ok((scores, winner))
    }

    pub(crate) fn project_readout_features(&mut self, features: &[f32]) -> TokenResult<Vec<f32>> {
        let (model, _) = self.sequence_parts();
        model.readout_logits(features)
    }

    fn validate_sequence(&self, tokens: &[usize]) -> TokenResult<()> {
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.vocab_size) {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        Ok(())
    }

    /// Mean next-token loss of a sequence without changing any parameter.
    pub fn evaluate(&mut self, tokens: &[usize]) -> TokenResult<SequenceReport> {
        self.validate_sequence(tokens)?;
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.0,
            spikes: 0,
        };
        self.reset_state()?;
        for window in tokens.windows(2) {
            let step = self.forward(window[0])?;
            report.loss += cross_entropy(&step.logits, window[1]);
            report.tokens += 1;
            report.spikes += step.spikes;
        }
        report.loss /= report.tokens as f32;
        Ok(report)
    }

    /// Evaluates independent continuous sequences in packed backend calls.
    /// Reports stay in submission order. Noise streams are derived from the
    /// model's current stream without advancing its live generation state.
    pub fn evaluate_batch_packed(
        &mut self,
        sequences: &[Vec<usize>],
    ) -> TokenResult<Vec<SequenceReport>> {
        for sequence in sequences {
            self.validate_sequence(sequence)?;
        }
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let mut rng = SplitMix64::new(self.execution.noise_stream_state());
        let seeds = (0..sequences.len()).map(|_| rng.next_u64());
        let (lanes, mut backend) = self.packed_lanes(seeds)?;
        let (model, _) = self.sequence_parts();
        let mut reports = vec![SequenceReport { tokens: 0, loss: 0.0, spikes: 0 }; sequences.len()];
        model.visit_packed_features(sequences, lanes, backend.as_mut(), |index, position, features, spikes| {
            let logits = model.readout_logits(features)?;
            let report = &mut reports[index];
            report.loss += cross_entropy(&logits, sequences[index][position + 1]);
            report.tokens += 1;
            report.spikes += spikes;
            Ok(())
        })?;
        for report in &mut reports {
            report.loss /= report.tokens as f32;
        }
        Ok(reports)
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
        self.train_batch_impl(sequences, None, None, None, Backpropagation::Token, None, None)
    }

    /// Trains a batch, then optionally adds one gradient-selected relay.
    /// The embedding and readout keep their existing neuron identities.
    pub fn train_batch_with_growth(
        &mut self,
        sequences: &[Vec<usize>],
        growth: GradientGrowth,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_structure(sequences, Some(growth), None)
    }

    /// Trains a batch and applies optional growth and pruning in one plan.
    /// Input, readout and newborn path endpoints are protected.
    pub fn train_batch_with_structure(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_impl(sequences, growth, pruning, None, Backpropagation::Token, None, None)
    }

    /// Evaluates independent sequences concurrently and applies one ordered
    /// update. The worker count controls scheduling only. Stochastic sequences
    /// receive independent seeds in submission order.
    pub fn train_batch_parallel(
        &mut self,
        sequences: &[Vec<usize>],
        workers: NonZeroUsize,
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_impl(sequences, growth, pruning, Some(workers), Backpropagation::Token, None, None)
    }

    /// Trains the continuous backbone with BPTT through all token boundaries
    /// within each sequence. This retains a tape for every token until the
    /// sequence's backward pass.
    pub fn train_batch_through_sequence(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_through_sequence_with_structure_plan(sequences, growth, pruning)
            .map(|(report, _)| report)
    }

    /// Return the structural plan applied by the same sequence-BPTT update.
    pub fn train_batch_through_sequence_with_structure_plan(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        if self.execution.continuous_params().is_none() {
            return Err("sequence BPTT requires a continuous backbone".into());
        }
        self.train_batch_profile_impl(
            sequences, growth, pruning, None, Backpropagation::Sequence, None, None, None,
        )
    }

    /// Runs complete sequence BPTT with supervision starting at the same
    /// prediction index in every sequence. Index zero predicts token one.
    /// Earlier transitions are retained so later losses can train them.
    pub fn train_batch_supervised_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("supervised suffix training requires a continuous backbone".into());
        }
        self.train_batch_impl(
            sequences, None, None, None,
            Backpropagation::SupervisedSuffix(first_supervised_prediction), None, None,
        )
    }

    /// Runs sequence BPTT in parallel. On CUDA, the forward transitions of
    /// active sequences share backend batches. Each sequence keeps its own
    /// recurrent gradient and uses its assigned noise stream.
    pub fn train_batch_through_sequence_parallel(
        &mut self,
        sequences: &[Vec<usize>],
        workers: NonZeroUsize,
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("sequence BPTT requires a continuous backbone".into());
        }
        self.train_batch_impl(sequences, growth, pruning, Some(workers), Backpropagation::Sequence, None, None)
    }

    /// Trains with nonoverlapping windows of at most `window` predictions.
    /// Forward activity crosses a window boundary, but gradients stop there.
    /// A worker count enables ordered CPU parallelism or packed CUDA forward
    /// execution, with one independent tape per active sequence.
    pub fn train_batch_truncated(
        &mut self,
        sequences: &[Vec<usize>],
        window: NonZeroUsize,
        workers: Option<NonZeroUsize>,
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("truncated BPTT requires a continuous backbone".into());
        }
        self.train_batch_impl(
            sequences, growth, pruning, workers, Backpropagation::Truncated(window), None, None,
        )
    }

    /// Recomputes one segment at a time during complete sequence BPTT.
    /// Unlike truncation, recurrent gradients flow across segment boundaries.
    /// The original forward pass records only a replay point per segment.
    pub fn train_batch_checkpointed(
        &mut self,
        sequences: &[Vec<usize>],
        segment: NonZeroUsize,
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("checkpointed BPTT requires a continuous backbone".into());
        }
        self.train_batch_impl(
            sequences, growth, pruning, None, Backpropagation::Checkpointed { segment, supervision_start: 0 }, None, None,
        )
    }

    /// Runs the standard checkpointed update and measures its host phases.
    pub fn train_batch_checkpointed_profiled(
        &mut self,
        sequences: &[Vec<usize>],
        segment: NonZeroUsize,
    ) -> TokenResult<(SequenceReport, CheckpointedTrainingProfile)> {
        if self.execution.continuous_params().is_none() {
            return Err("checkpointed BPTT requires a continuous backbone".into());
        }
        let mut profile = CheckpointedTrainingProfile::default();
        let (report, _) = self.train_batch_profile_impl(
            sequences, None, None, None, Backpropagation::Checkpointed { segment, supervision_start: 0 },
            None, None, Some(&mut profile),
        )?;
        Ok((report, profile))
    }

    /// Publishes a sequence-BPTT update only if its final continuous backbone
    /// satisfies the specified weighted contraction bound. The check includes
    /// the new embedding amplitudes, routing, cell parameters and topology.
    /// A rejected batch leaves the original model and its optimizer untouched.
    pub fn train_batch_with_contraction_bound(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        target: f64,
        slow_scale: f32,
    ) -> TokenResult<(SequenceReport, StabilityBounds)> {
        if !(target > 0.0 && target < 1.0) {
            return Err("contraction target must be strictly between zero and one".into());
        }
        let mut candidate = Self::from_checkpoint(&self.training_checkpoint()?)?;
        #[cfg(feature = "cuda")]
        if let Some(backend) = &self.cuda {
            candidate.execution.set_backend(Box::new(backend.clone()));
            candidate.cuda = Some(backend.clone());
        }
        let report = candidate.train_batch_through_sequence(sequences, growth, pruning)?;
        let external_bound = candidate
            .embedding
            .iter()
            .map(|&entry| (entry * candidate.embedding_scale).abs())
            .fold(0.0_f32, f32::max);
        let bounds = continuous_weighted_bounds(&candidate.execution, external_bound, slow_scale)?;
        if bounds.contraction_factor.is_none_or(|factor| factor > target) {
            return Err("candidate batch exceeds the contraction target".into());
        }
        *self = candidate;
        Ok((report, bounds))
    }

    /// Combines sequence BPTT with a local synaptic update on each batch.
    pub fn train_batch_hybrid(
        &mut self,
        sequences: &[Vec<usize>],
        local: LocalOja,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("hybrid training requires a continuous backbone".into());
        }
        self.train_batch_impl(sequences, None, None, None, Backpropagation::Sequence, Some(local), None)
    }

    /// Trains the same bounded causal attention used in inference.
    /// Sequence BPTT propagates Q, K and V derivatives into the backbone
    /// and embedding, and updates any enabled diagonal projections.
    pub fn train_batch_with_attention(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
    ) -> TokenResult<SequenceReport> {
        self.train_attention(sequences, attention, Backpropagation::Sequence, None, None)
    }

    /// Replays backbone segments during attention BPTT. The global
    /// attention tape keeps gradient paths across replay boundaries.
    /// A supervision start of zero trains on every prediction.
    pub fn train_batch_with_attention_checkpointed(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        first_supervised_prediction: usize,
        segment: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_attention(
            sequences,
            attention,
            Backpropagation::Checkpointed { segment, supervision_start: first_supervised_prediction },
            None,
            None,
        )
    }

    fn train_attention(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        backpropagation: Backpropagation,
        bias_learning_rate: Option<f32>,
        workers: Option<NonZeroUsize>,
    ) -> TokenResult<SequenceReport> {
        self.train_attention_selected(
            sequences, AttentionTraining { readout: attention, bias_learning_rate, selection: AttentionSelection::Dense },
            backpropagation, workers,
        )
    }

    /// Train causal Top-k attention on the scored suffix. The discrete
    /// selection is held fixed during backpropagation.
    pub fn train_batch_with_top_k_attention_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        keys: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_attention_selected(
            sequences,
            AttentionTraining {
                readout: attention,
                bias_learning_rate: None,
                selection: AttentionSelection::count(keys, attention.window),
            },
            Backpropagation::SupervisedSuffix(first_supervised_prediction), None,
        )
    }

    /// Trains the mass-budget attention readout on a target suffix.
    /// Each query's selected keys are held fixed in backpropagation.
    pub fn train_batch_with_mass_attention_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        budget: crate::DiscardedMassBudget,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_attention_selected(
            sequences,
            AttentionTraining {
                readout: attention,
                bias_learning_rate: None,
                selection: AttentionSelection::Mass(budget),
            },
            Backpropagation::SupervisedSuffix(first_supervised_prediction),
            None,
        )
    }

    fn train_attention_selected(
        &mut self,
        sequences: &[Vec<usize>],
        training: AttentionTraining,
        backpropagation: Backpropagation,
        workers: Option<NonZeroUsize>,
    ) -> TokenResult<SequenceReport> {
        let AttentionTraining { readout: attention, bias_learning_rate, .. } = training;
        attention.validate(self.config.readout_width)?;
        if self.execution.continuous_params().is_none() {
            return Err("attention training requires a continuous backbone".into());
        }
        if let Some(rate) = bias_learning_rate {
            if !rate.is_finite() || rate < 0.0 {
                return Err("relative bias learning rate must be finite and nonnegative".into());
            }
            if self.attention_relative_bias.is_empty() {
                return Err("a separate bias learning rate requires an enabled relative bias".into());
            }
        }
        let attention = (attention.mix != 0.0 && attention.window.get() > 1)
            .then_some(training);
        self.train_batch_impl(sequences, None, None, workers, backpropagation, None, attention)
    }

    /// Trains the attention readout on a target suffix. Prefix readouts
    /// remain in the causal window and receive key and value gradients.
    pub fn train_batch_with_attention_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_attention(
            sequences, attention, Backpropagation::SupervisedSuffix(first_supervised_prediction), None, None,
        )
    }

    /// Trains the target suffix with a separate SGD rate for the relative bias.
    /// The training phase multiplies this rate in the same way as the readout rate.
    pub fn train_batch_with_attention_on_suffix_and_bias_rate(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        first_supervised_prediction: usize,
        bias_learning_rate: f32,
    ) -> TokenResult<SequenceReport> {
        self.train_attention(
            sequences,
            attention,
            Backpropagation::SupervisedSuffix(first_supervised_prediction),
            Some(bias_learning_rate),
            None,
        )
    }

    /// Trains independent sequences with ordered gradient reduction.
    /// Use a first supervised prediction of zero to train on the whole sequence.
    pub fn train_batch_with_attention_parallel(
        &mut self,
        sequences: &[Vec<usize>],
        attention: crate::AttentionReadout,
        first_supervised_prediction: usize,
        bias_learning_rate: Option<f32>,
        workers: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_attention(
            sequences,
            attention,
            Backpropagation::SupervisedSuffix(first_supervised_prediction),
            bias_learning_rate,
            Some(workers),
        )
    }

    fn train_batch_impl(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        workers: Option<NonZeroUsize>,
        backpropagation: Backpropagation,
        local_rule: Option<LocalOja>,
        attention: Option<AttentionTraining>,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_profile_impl(sequences, growth, pruning, workers, backpropagation, local_rule, attention, None)
            .map(|(report, _)| report)
    }

    fn phase_plasticity(
        &self,
        mut growth: Option<GradientGrowth>,
        mut pruning: Option<GradientPruning>,
        mut local_rule: Option<LocalOja>,
    ) -> (Option<GradientGrowth>, Option<GradientPruning>, Option<LocalOja>) {
        if let Some(settings) = self.phase_settings() {
            match settings.local_plasticity {
                PlasticityLevel::Off => local_rule = None,
                PlasticityLevel::Reduced => {
                    if let Some(local) = &mut local_rule {
                        local.learning_rate *= 0.5;
                    }
                }
                PlasticityLevel::High => {}
            }
            let phase = self.phase_scheduler().map(PhaseScheduler::phase);
            if phase != Some(TrainingPhase::Development)
                || settings.topology != TopologyMode::Mutable
                || settings.neurogenesis == PlasticityLevel::Off
                || settings.synapse_formation == PlasticityLevel::Off
            {
                growth = None;
            }
            if phase == Some(TrainingPhase::FineTuning)
                || settings.topology == TopologyMode::Fixed
                || settings.pruning == PlasticityLevel::Off
            {
                pruning = None;
            } else if let Some(pruning) = &mut pruning
                && (phase == Some(TrainingPhase::Consolidation)
                    || settings.pruning == PlasticityLevel::Reduced)
            {
                pruning.max_removals = pruning.max_removals.div_ceil(2);
            }
        }
        (growth, pruning, local_rule)
    }

    fn train_batch_profile_impl(
        &mut self,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        workers: Option<NonZeroUsize>,
        backpropagation: Backpropagation,
        local_rule: Option<LocalOja>,
        attention: Option<AttentionTraining>,
        mut profile: Option<&mut CheckpointedTrainingProfile>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        let mut phase_start = profile.is_some().then(std::time::Instant::now);
        if self.inference {
            return Err("enter a training phase before training an inference model".into());
        }
        let settings = self.phase_settings();
        let (growth, pruning, local_rule) = self.phase_plasticity(growth, pruning, local_rule);
        if growth.is_some() && self.execution.continuous_params().is_none() {
            return Err("gradient-driven growth requires a continuous backbone".into());
        }
        if growth.is_some_and(|growth| growth.initial_weight.get() > self.config.max_weight) {
            return Err("growth weight exceeds the backbone weight bound".into());
        }
        let factor = settings.map_or(1.0, |settings| settings.learning_rate_factor);
        let train_routing = self.config.train_routing
            && settings.is_none_or(|settings| settings.routing_dynamics == RoutingDynamics::High);
        if ![self.config.backbone_learning_rate, self.config.head_learning_rate]
            .iter().all(|rate| (rate * factor).is_finite())
        {
            return Err("scaled learning rates must be finite".into());
        }
        if sequences.is_empty() {
            return Err("a batch needs at least one sequence".into());
        }
        for sequence in sequences {
            self.validate_sequence(sequence)?;
            if backpropagation.supervision_start() >= sequence.len() - 1 {
                return Err("each sequence must contain a supervised prediction".into());
            }
        }
        let edge_count = self.execution.edges().len();
        let host_count = self.host_parameters();
        let rows = self.execution.edges().rows();
        let mut batch = Batch::new(edge_count, host_count, rows);
        batch.local = local_rule
            .filter(|rule| rule.learning_rate != 0.0)
            .map(|rule| LocalUpdates::new(rule, &self.execution))
            .transpose()?;
        let mut report = SequenceReport { tokens: 0, loss: 0.0, spikes: 0 };
        let mut next_noise_state = None;
        #[cfg(feature = "cuda")]
        let cuda = self.cuda.clone();
        let network = if workers.is_some() && self.execution.continuous_params().is_none() {
            let mut template = self.template.materialize(&self.execution)?;
            for synapse in self.execution.network().synapses() {
                template.synapse_mut(synapse.id())
                    .ok_or("training template lost a synapse")?
                    .set_weight(synapse.weight())?;
            }
            Some(template)
        } else {
            None
        };
        if let (Some(timing), Some(start)) = (profile.as_deref_mut(), phase_start.as_mut()) {
            timing.preparation = start.elapsed();
            *start = std::time::Instant::now();
        }
        let (model, execution) = self.sequence_parts();
        if let Some(workers) = workers {
            let config = execution.config();
            let channels = execution.channel_overrides();
            let continuous = execution.continuous_params();
            let continuous_template = continuous.map(|_| execution.continuous_template()).transpose()?;
            let stochastic = continuous.is_some_and(|params| params.noise.is_some());
            let mut rng = SplitMix64::new(execution.noise_stream_state());
            let jobs: Vec<_> = sequences.iter().map(|sequence| {
                (sequence, if stochastic { rng.next_u64() } else { 0 })
            }).collect();

            let mut combine = |local: Batch, outcome: SequenceReport| -> TokenResult<()> {
                batch.accumulate(&local)?;
                report.loss += outcome.loss;
                report.tokens += outcome.tokens;
                report.spikes += outcome.spikes;
                Ok(())
            };
            #[cfg(feature = "cuda")]
            let packed = continuous_template.as_ref().zip(cuda.as_ref());
            #[cfg(feature = "cuda")]
            let used_packed = if let Some((template, cuda)) = packed {
                let mut backend = cuda.clone();
                for wave in jobs.chunks(workers.get()) {
                    let lanes = wave.iter().map(|(_, seed)| template.spawn(*seed))
                        .collect::<Result<Vec<_>, _>>()?;
                    for (local, outcome) in model.accumulate_packed(lanes, wave, host_count, &mut backend, backpropagation, attention)? {
                        combine(local, outcome)?;
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "cuda"))]
            let used_packed = false;
            if !used_packed {
                for_each_ordered(
                    &jobs,
                    workers,
                    |(sequence, seed)| {
                        let result = (|| -> TokenResult<(Batch, SequenceReport)> {
                            let mut worker = if let Some(template) = &continuous_template {
                                template.spawn(*seed)?
                            } else {
                                let network = network.as_ref().ok_or("missing biological training graph")?;
                                let mut worker = IterativeExecution::new(network.clone(), config.clone())?;
                                if !channels.is_empty() {
                                    worker.set_channels(channels.clone())?;
                                }
                                worker
                            };
                            #[cfg(feature = "cuda")]
                            if let Some(cuda) = &cuda {
                                worker.set_backend(Box::new(cuda.clone()));
                            }
                            let mut local = Batch::new(edge_count, host_count, rows);
                            let mut outcome = SequenceReport { tokens: 0, loss: 0.0, spikes: 0 };
                            if let Some(attention) = attention {
                                model.accumulate_attention(
                                    &mut worker, sequence, &mut local, &mut outcome,
                                    attention, backpropagation.supervision_start(),
                                )?;
                            } else {
                                model.accumulate(&mut worker, sequence, &mut local, &mut outcome, backpropagation)?;
                            }
                            Ok((local, outcome))
                        })();
                        result.map_err(|error| error.to_string())
                    },
                    |result| -> TokenResult<()> {
                        let (local, outcome) = result?;
                        combine(local, outcome)
                    },
                )?;
            }
            if stochastic {
                next_noise_state = Some(rng.next_u64());
            }
        } else {
            #[cfg(feature = "cuda")]
            let mut projection = if let Backpropagation::Checkpointed { segment, .. } = backpropagation
                && attention.is_none()
            {
                let predictions = sequences.iter().map(|sequence| sequence.len() - 1).sum();
                let capacity = segment.min(NonZeroUsize::new(replay_head::MAX_CUDA_ROWS).unwrap());
                // Input gradients are batched within a replay segment. Serial weights still use one slot.
                model.prepare_training_projection(cuda.as_ref(), capacity, NonZeroUsize::MIN, predictions)?
            } else {
                None
            };
            for sequence in sequences {
                if let Backpropagation::Checkpointed { segment, supervision_start } = backpropagation {
                    model.accumulate_checkpointed(
                        execution, sequence, &mut batch, &mut report,
                        segment, supervision_start, attention,
                        #[cfg(feature = "cuda")]
                        projection.as_mut(),
                        profile.as_deref_mut(),
                    )?;
                } else if let Some(attention) = attention {
                    model.accumulate_attention(
                        execution, sequence, &mut batch, &mut report,
                        attention, backpropagation.supervision_start(),
                    )?;
                } else {
                    model.accumulate(execution, sequence, &mut batch, &mut report, backpropagation)?;
                }
            }
            #[cfg(feature = "cuda")]
            if let Some(projection) = projection
                && let Some(weights) = projection.weight_gradients()?
            {
                model.head_weight_gradients(&mut batch).copy_from_slice(&weights);
            }
        }
        if let (Some(timing), Some(start)) = (profile.as_deref_mut(), phase_start.as_mut()) {
            timing.accumulation = start.elapsed();
            *start = std::time::Instant::now();
        }
        report.loss /= report.tokens as f32;
        let plastic = self.prepare_optimizer_batch(&mut batch, report.tokens, train_routing)?;
        let plan = self.structural_plan(&batch.graph, growth, pruning, 0)?;
        let changes = plan.len() as u64;
        let attention_bias_rate = attention
            .and_then(|options| options.bias_learning_rate)
            .unwrap_or(self.config.head_learning_rate) * factor;
        if let (Some(timing), Some(start)) = (profile.as_deref_mut(), phase_start.as_mut()) {
            timing.gradient_preparation = start.elapsed();
            *start = std::time::Instant::now();
        }
        self.apply(&batch, &plan, factor, train_routing, &plastic, attention_bias_rate)?;
        if let Some(state) = next_noise_state {
            self.execution.set_noise_stream_state(state);
        }
        if let Some(progress) = &mut self.phase {
            progress.updates = progress.updates.saturating_add(batch.updates);
            progress.pending_changes = progress.pending_changes.saturating_add(changes);
        }
        if let (Some(timing), Some(start)) = (profile, phase_start) {
            timing.optimizer = start.elapsed();
        }
        Ok((report, plan))
    }

    fn prepare_optimizer_batch(
        &self, batch: &mut Batch, predictions: usize, train_routing: bool,
    ) -> TokenResult<Vec<bool>> {
        let scale = 1.0 / predictions as f32;
        if !train_routing {
            *batch.graph.scalars_mut() = [0.0; 3];
        }
        let edges = self.execution.edges();
        let network = self.execution.network();
        if network.synapse_count() != edges.len() {
            return Err("training edge count differs from the graph".into());
        }
        let mut plastic = Vec::with_capacity(edges.len());
        for (index, synapse) in network.synapses().enumerate() {
            if synapse.id() != edges.synapse_ids()[index] {
                return Err("training edge is missing from the graph".into());
            }
            plastic.push(synapse.is_plastic() && synapse.is_enabled()
                && edges.channels()[index].carries_amplitude());
        }
        for (gradient, &plastic) in batch.graph.edge_weights_mut().iter_mut().zip(&plastic) {
            if !plastic {
                *gradient = 0.0;
            }
        }
        batch.graph.scale(scale);
        batch.graph.clip_global_norm(self.config.gradient_clip);
        batch.host.scale(scale);
        for gradient in &mut batch.attention_relative_bias {
            *gradient *= scale;
        }
        if let Some(gradients) = &mut batch.attention_scales {
            for gradient in gradients.0.iter_mut().flatten() {
                *gradient *= scale;
            }
        }
        batch.memory *= scale;
        batch.bias *= scale;
        batch.noise *= scale;
        for value in batch.gate.iter_mut().chain(&mut batch.slow).chain(&mut batch.bias_rows).chain(&mut batch.memory_rows).chain(&mut batch.slow_retention_rows) {
            *value *= scale;
        }
        Ok(plastic)
    }

    fn apply_fixed_graph_batch(
        &mut self, batch: &Batch, factor: f32, train_routing: bool, plastic: &[bool], head_rate: f32,
    ) -> TokenResult<()> {
        self.apply(batch, &StructuralPlan::default(), factor, train_routing, plastic, head_rate)
    }

    /// Draws the next token from the model's own generator.
    pub fn next_random(&mut self) -> f32 {
        self.rng.next_f32()
    }

    fn sequence_parts(&mut self) -> (SequenceModel<'_>, &mut IterativeExecution) {
        let model = SequenceModel {
            train_routing: self.config.train_routing,
            width: self.config.readout_width,
            embedding_dim: self.config.embedding_dim,
            vocab_size: self.vocab_size,
            input_ids: &self.input_ids,
            input_rows: &self.input_rows,
            readout_rows: &self.readout_rows,
            embedding: &self.embedding,
            head: &self.head,
            head_bias: &self.head_bias,
            quantized: self.quantized.as_ref(),
            embedding_scale: self.embedding_scale,
            readout_scale: self.readout_scale,
            normalization: self.readout_normalization,
            attention_scales: self.attention_scales.as_ref(),
            attention_relative_bias: &self.attention_relative_bias,
            #[cfg(feature = "cuda")]
            cuda: self.cuda.as_ref(),
        };
        (model, &mut self.execution)
    }

    /// Number of host-side parameters: embedding, head and head bias.
    fn host_parameters(&self) -> usize {
        if self.is_direct() {
            return 0;
        }
        self.vocab_size * self.config.embedding_dim
            + self.vocab_size * self.config.readout_width
            + self.vocab_size
    }

    fn structural_plan(
        &self,
        gradients: &Gradients,
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        recorded_steps: u64,
    ) -> TokenResult<StructuralPlan> {
        let mut plan = match growth {
            Some(growth) => growth.plan_after_recording(
                &self.execution,
                gradients,
                self.config.cell,
                self.identity_maxima.0,
                self.identity_maxima.1,
                recorded_steps,
            )?,
            None => StructuralPlan::default(),
        };
        if let Some(pruning) = pruning {
            let protected: Vec<_> = self.input_ids.iter().copied()
                .chain(self.readout_ids.iter().copied())
                .chain(plan.synapses.iter().flat_map(|edge| [edge.pre(), edge.post()]))
                .collect();
            let removals = pruning.plan(&self.execution, gradients, &protected)?;
            plan.removed_neurons = removals.removed_neurons;
            plan.removed_synapses = removals.removed_synapses;
        }
        Ok(plan)
    }

    fn updated_continuous_params(
        &self, params: ContinuousParams, batch: &Batch, backbone_rate: f32,
    ) -> TokenResult<ContinuousParams> {
        if !batch.memory.is_finite() || !batch.bias.is_finite() || !batch.noise.is_finite()
            || !batch.gate.iter().chain(&batch.slow).chain(&batch.bias_rows).chain(&batch.memory_rows).all(|value| value.is_finite())
        {
            return Err("continuous cell gradient must be finite".into());
        }
        let clip = self.config.gradient_clip;
        let previous_slow = params.slow;
        let mut params = if backbone_rate > 0.0 {
            let mut slow_gradient = batch.slow.map(|gradient| gradient.clamp(-clip, clip));
            if !self.slow_retention_groups.is_empty() {
                slow_gradient[0] = 0.0;
            }
            Sgd::new(backbone_rate)?.step_stochastic(
                params,
                if self.execution.continuous_memory_offsets().is_empty() {
                    batch.memory.clamp(-clip, clip)
                } else {
                    0.0
                },
                if self.execution.continuous_bias_offsets().is_empty() {
                    batch.bias.clamp(-clip, clip)
                } else {
                    0.0
                },
                batch.gate.map(|gradient| gradient.clamp(-clip, clip)),
                slow_gradient,
                batch.noise.clamp(-clip, clip),
            )?
        } else {
            params
        };
        // Keep the shared slow path of the direct graph non-expansive in
        // its own previous state, including updates that change topology.
        if self.is_direct() && backbone_rate > 0.0
            && let Some(slow) = &mut params.slow
        {
            slow.retention = slow.retention.clamp(0.0, 1.0);
            if let Some(budget) = batch.slow_drift_limit {
                *slow = previous_slow.and_then(|old| old.limit_drift(*slow, budget))
                    .ok_or("invalid shared slow state or change budget")?;
            }
        }
        Ok(params)
    }

    /// Applies one accumulated update to the graph and to the host parameters.
    fn apply(
        &mut self,
        batch: &Batch,
        plan: &StructuralPlan,
        factor: f32,
        train_routing: bool,
        plastic: &[bool],
        attention_bias_rate: f32,
    ) -> TokenResult<()> {
        let edges = self.execution.edges();
        let mut parameters =
            ParameterBuffers::from_execution(self.execution.network(), edges, &self.routing)?;
        let mut graph_optimizer = self.graph_optimizer.clone();
        let mut routing = self.routing;
        let backbone_rate = self.config.backbone_learning_rate * factor;
        if backbone_rate > 0.0 {
            graph_optimizer.learning_rate = backbone_rate;
            let original_routing = parameters.scalars();
            graph_optimizer.step_masked(&mut parameters, &batch.graph, plastic)?;
            if !train_routing {
                parameters.values_mut()[edges.len()..].copy_from_slice(&original_routing);
            }
            graph_optimizer.learning_rate = self.config.backbone_learning_rate;
        }
        if let Some(local) = &batch.local {
            local.apply(&mut parameters)?;
        }
        if self.is_direct() && plan.is_empty() && !train_routing && backbone_rate > 0.
            && self.slow_retention_groups.is_empty() && self.execution.channel_overrides().is_empty()
        {
            self.commit_direct_batch(batch, &parameters, backbone_rate, plastic)?;
            self.graph_optimizer = graph_optimizer;
            return Ok(());
        }
        let mut network;
        if backbone_rate > 0.0 || batch.local.is_some() {
            network = self.template.materialize(&self.execution)?;
            let lower = Weight::new(self.config.min_weight)?;
            let upper = Weight::new(self.config.max_weight)?;
            parameters.write_back_plastic(&mut network, edges, &mut routing, lower, upper)?;
            clamp_incoming_weights(&mut network, edges, self.weight_budget)?;
            if train_routing {
                let bound = self.config.routing_bound;
                routing.gate_bias = routing.gate_bias.clamp(-bound, bound);
                routing.gate_gain = routing.gate_gain.clamp(-bound, bound);
                routing.adaptive_gain = routing.adaptive_gain.clamp(-bound, bound);
            }
        } else {
            network = self.execution.network().clone();
        }

        let config = IterativeConfig {
            halting: self.execution.config().halting,
            ..iterative_config(&self.config, routing)
        };
        let mut execution = if let Some(params) = self.execution.continuous_params() {
            let params = self.updated_continuous_params(params, batch, backbone_rate)?;
            IterativeExecution::new_continuous(network, config, params)?
        } else {
            IterativeExecution::new(network, config)?
        };

        copy_execution_overrides(&self.execution, &mut execution)?;
        let mut slow_retention_groups = self.slow_retention_groups.clone();
        let mut next_cell_training = None;
        if backbone_rate > 0.0 {
            let clip = self.config.gradient_clip;
            slow_retention::step(
                &mut slow_retention_groups, &mut execution, &batch.slow_retention_rows,
                backbone_rate, clip,
            )?;
            let cells = self.updated_cells(batch, backbone_rate)?;
            if !cells.biases.is_empty() {
                execution.set_continuous_bias_offsets(cells.biases)?;
            }
            if !cells.memories.is_empty() {
                execution.set_continuous_memory_offsets(cells.memories)?;
            }
            next_cell_training = cells.history;
        }
        execution = self.attach_backend(execution);
        execution.set_noise_stream_state(self.execution.noise_stream_state());

        let mut topology = None;
        if !plan.is_empty() {
            plan.apply(&mut execution)?;
            if self.is_direct() && !self.execution.continuous_bias_offsets().is_empty() {
                let mut offsets = execution.continuous_bias_offsets().clone();
                for neuron in &plan.neurons {
                    offsets.insert(neuron.id(), 0.0);
                }
                execution.set_continuous_bias_offsets(offsets)?;
            }
            if self.is_direct() && !self.execution.continuous_memory_offsets().is_empty() {
                let mut offsets = execution.continuous_memory_offsets().clone();
                for neuron in &plan.neurons {
                    offsets.insert(neuron.id(), 0.0);
                }
                execution.set_continuous_memory_offsets(offsets)?;
            }
            let edges = execution.edges().clone();
            clamp_incoming_weights(execution.network_mut(), &edges, self.weight_budget)?;
            execution.refresh_edges()?;
            let parameters = ParameterBuffers::from_execution(
                execution.network(), execution.edges(), &routing,
            )?;
            graph_optimizer.align(&parameters);
            let input_rows = rows_of(execution.neuron_ids(), &self.input_ids)?;
            let readout_rows = rows_of(execution.neuron_ids(), &self.readout_ids)?;
            for group in &mut slow_retention_groups {
                group.neurons.retain(|id| execution.edges().row_of(*id).is_some());
            }
            slow_retention_groups.retain(|group| !group.neurons.is_empty());
            topology = Some((
                RebuildTemplate::capture(execution.network(), self.is_direct()), input_rows, readout_rows,
            ));
        }

        // The framework optimizer also serves the host parameters: they are
        // plain values without graph semantics, so they only need a buffer of
        // the right shape.
        let mut host_optimizer = self.host_optimizer.clone();
        let head_rate = self.config.head_learning_rate * factor;
        let mut attention_scales = self.attention_scales.clone();
        if let (Some(scales), Some(gradients)) = (&mut attention_scales, &batch.attention_scales) {
            let clip = self.config.gradient_clip;
            for (weight, &gradient) in scales.0.iter_mut().flatten().zip(gradients.0.iter().flatten()) {
                if !gradient.is_finite() {
                    return Err("non-finite attention projection gradient".into());
                }
                *weight -= head_rate * gradient.clamp(-clip, clip);
            }
            scales.validate(self.config.readout_width)?;
        }
        let mut attention_relative_bias = self.attention_relative_bias.clone();
        let clip = self.config.gradient_clip;
        for (bias, &gradient) in attention_relative_bias.iter_mut().zip(&batch.attention_relative_bias) {
            if !gradient.is_finite() {
                return Err("non-finite attention relative bias gradient".into());
            }
            *bias -= attention_bias_rate * gradient.clamp(-clip, clip);
            if !bias.is_finite() {
                return Err("non-finite attention relative bias update".into());
            }
        }
        if head_rate > 0.0 && !self.is_direct() {
            let mut host = ParameterBuffers::from_values(self.host_values(), self.host_parameters());
            host_optimizer.learning_rate = head_rate;
            if let Some(frozen) = batch.frozen_table {
                // Zero gradients alone would still apply Adam momentum and decay.
                // Only the opposite table trains. With Both, every entry stays masked.
                let mut mask = vec![frozen == FrozenTable::Input; host.edges()];
                mask[..self.embedding.len()].fill(frozen == FrozenTable::Output);
                host_optimizer.step_masked(&mut host, &batch.host, &mask)?;
            } else {
                host_optimizer.step(&mut host, &batch.host)?;
            }
            host_optimizer.learning_rate = self.config.head_learning_rate;
            self.set_host_values(host.values(), batch.frozen_table);
        }
        self.attention_scales = attention_scales;
        self.attention_relative_bias = attention_relative_bias;
        if backbone_rate > 0.0 {
            self.cell_training = next_cell_training;
        }
        if !plan.is_empty() && let Some(h) = &mut self.cell_training {
            h.retain(&execution);
        }
        self.slow_retention_groups = slow_retention_groups;
        self.execution = execution;
        self.routing = routing;
        self.graph_optimizer = graph_optimizer;
        self.host_optimizer = host_optimizer;
        if let Some((topology, input_rows, readout_rows)) = topology {
            self.template = topology;
            self.input_rows = input_rows;
            self.readout_rows = readout_rows;
            if let Some(neuron) = plan.neurons.last() {
                self.identity_maxima.0 = self.identity_maxima.0.max(neuron.id());
            }
            if let Some(synapse) = plan.synapses.last() {
                self.identity_maxima.1 = self.identity_maxima.1.max(synapse.id());
            }
        }
        Ok(())
    }

    /// Host parameters followed by the three unused routing scalars.
    fn host_values(&self) -> Vec<f32> {
        let mut values =
            Vec::with_capacity(self.embedding.len() + self.head.len() + self.head_bias.len() + 3);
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
    fn set_host_values(&mut self, values: &[f32], frozen: Option<FrozenTable>) {
        let embedding_end = self.vocab_size * self.config.embedding_dim;
        let head_end = embedding_end + self.vocab_size * self.config.readout_width;
        if !matches!(frozen, Some(FrozenTable::Input | FrozenTable::Both)) {
            for (target, source) in self.embedding.iter_mut().zip(&values[..embedding_end]) {
                *target = source.clamp(-self.config.embedding_bound, self.config.embedding_bound);
            }
        }
        self.head.copy_from_slice(&values[embedding_end..head_end]);
        self.head_bias.copy_from_slice(&values[head_end..head_end + self.vocab_size]);
    }
}

/// Immutable host parameters shared by independent sequence executions.
struct SequenceModel<'a> {
    train_routing: bool,
    width: usize,
    embedding_dim: usize,
    vocab_size: usize,
    input_ids: &'a [NeuronId],
    input_rows: &'a [usize],
    readout_rows: &'a [usize],
    embedding: &'a [f32],
    head: &'a [f32],
    head_bias: &'a [f32],
    quantized: Option<&'a QuantizedTokenWeights>,
    embedding_scale: f32,
    readout_scale: f32,
    normalization: ReadoutNormalization,
    attention_scales: Option<&'a crate::attention::AttentionScales>,
    attention_relative_bias: &'a [f32],
    #[cfg(feature = "cuda")]
    cuda: Option<&'a nerva::compute::CudaCompute>,
}

impl SequenceModel<'_> {
    fn is_direct(&self) -> bool {
        self.quantized.is_none() && self.embedding.is_empty()
    }

    /// Feeds one sequence through the model and adds its gradients to `batch`.
    fn accumulate(
        &self,
        execution: &mut IterativeExecution,
        tokens: &[usize],
        batch: &mut Batch,
        report: &mut SequenceReport,
        backpropagation: Backpropagation,
    ) -> TokenResult<()> {
        execution.reset()?;
        let continuous = execution.continuous_params().is_some();
        let kernel = StraightThroughBackward::from_execution(execution);

        let limit = backpropagation.window();
        let supervision_start = backpropagation.supervision_start();
        let rows = execution.edges().rows();
        let mut sequence_tape = Vec::new();
        for (position, window) in tokens.windows(2).enumerate() {
            let (step, tape) = self.run_token(execution, window[0])?;
            if let Some(local) = &mut batch.local {
                local.observe(&tape)?;
            }
            let seed = if position >= supervision_start {
                self.accumulate_prediction(batch, report, &step, window[1], &tape, rows)?
            } else {
                batch.count_unscored(report, step.spikes, tape.len(), rows);
                OutputGradient::new(vec![0.0; rows])
            };

            if let Some(limit) = limit {
                sequence_tape.push((window[0], tape, seed));
                if sequence_tape.len() == limit {
                    self.backward_sequence(&kernel, batch, &mut sequence_tape)?;
                }
            } else {
                let row_seeds = if continuous {
                    let gradients = kernel.backward_continuous(&tape, &seed)?;
                    batch.accumulate_continuous(&gradients)?;
                    gradients.input_seeds
                } else {
                    batch.graph.accumulate(&kernel.backward(&tape, &seed)?)?;
                    kernel.row_seeds(&tape, &seed)?
                };
                self.accumulate_embedding(batch, window[0], &row_seeds);
            }


        }

        if !sequence_tape.is_empty() {
            self.backward_sequence(&kernel, batch, &mut sequence_tape)?;
        }

        Ok(())
    }

    fn accumulate_attention(
        &self,
        execution: &mut IterativeExecution,
        tokens: &[usize],
        batch: &mut Batch,
        report: &mut SequenceReport,
        options: AttentionTraining,
        supervision_start: usize,
    ) -> TokenResult<()> {
        execution.reset()?;
        let kernel = StraightThroughBackward::from_execution(execution);
        let mut recorded = Vec::with_capacity(tokens.len() - 1);
        for &token in &tokens[..tokens.len() - 1] {
            let run = execution.run(&self.token_input(token)?)?;
            let spikes = run.step_reports.iter().map(|report| report.spikes.len()).sum();
            recorded.push((Tape::from_run(run, &[]), spikes));
        }
        self.accumulate_recorded_attention(
            &kernel, tokens, recorded, batch, report, options, supervision_start,
        )
    }

    fn accumulate_recorded_attention(
        &self,
        kernel: &StraightThroughBackward,
        tokens: &[usize],
        recorded: Vec<(Tape, usize)>,
        batch: &mut Batch,
        report: &mut SequenceReport,
        options: AttentionTraining,
        supervision_start: usize,
    ) -> TokenResult<()> {
        let rows = kernel.edges().rows();
        let mut raw = Vec::new();
        let mut stats = Vec::with_capacity(recorded.len());
        for (tape, spikes) in &recorded {
            let outputs = &tape.steps().last().ok_or("missing readout step")?.outputs_after;
            raw.extend(self.readout_rows.iter().map(|&row| outputs[row]));
            stats.push((tape.len(), *spikes));
        }
        let seeds = self.attention_readout_gradients(
            tokens, &raw, &stats, batch, report, rows, options, supervision_start, None,
        )?;
        let mut sequence_tape = Vec::with_capacity(recorded.len());
        for (position, ((tape, _), seed)) in recorded
            .into_iter()
            .zip(seeds.chunks_exact(self.width))
            .enumerate()
        {
            sequence_tape.push((tokens[position], tape, self.output_seed(seed, rows)));
        }
        self.backward_sequence(kernel, batch, &mut sequence_tape)
    }

    fn attention_readout_gradients(
        &self,
        tokens: &[usize],
        raw: &[f32],
        stats: &[(usize, usize)],
        batch: &mut Batch,
        report: &mut SequenceReport,
        rows: usize,
        options: AttentionTraining,
        supervision_start: usize,
        block: Option<NonZeroUsize>,
    ) -> TokenResult<Vec<f32>> {
        let AttentionTraining { readout: options, selection, .. } = options;
        let width = self.width;
        let features = self.normalize_readout_rows(raw)?;
        let [mut queries, mut keys, values] = std::array::from_fn(|channel| {
            crate::attention::project(&features, self.attention_scales, channel)
        });
        let rotary = options.rotary_base.map(|base| Rotary::new(width, base)).transpose()?;
        if let Some(rotary) = &rotary {
            queries = rotary.forward(&queries, 0)?;
            keys = rotary.forward(&keys, 0)?;
        }

        // A parameter-free readout keeps its direct first step. Subsequent
        // queries share one sliding tape and can still see that first key.
        let first = supervision_start.max(usize::from(self.attention_scales.is_none()));
        let mut feature_seeds = vec![0.0; features.len()];
        for (position, &(steps, spikes)) in stats[..first].iter().enumerate() {
            if position < supervision_start {
                batch.count_unscored(report, spikes, steps, rows);
                continue;
            }

            let current = position * width;
            let row = features[current..current + width].to_vec();
            let step = TokenStep {
                logits: self.readout_logits(&row)?,
                features: row,
                spikes,
                steps: steps as u32,
            };
            let seed = self.accumulate_head(batch, report, &step, tokens[position + 1], steps, rows);
            feature_seeds[current..current + width].copy_from_slice(&seed);
        }

        let mut query_seeds = vec![0.0; features.len()];
        let mut key_seeds = vec![0.0; features.len()];
        let mut value_seeds = vec![0.0; features.len()];
        batch.attention_relative_bias.resize(self.attention_relative_bias.len(), 0.0);
        let block = block.map_or(stats.len(), NonZeroUsize::get);
        let residual = 1.0 - options.mix;
        for start in (first..stats.len()).step_by(block) {
            let end = start.saturating_add(block).min(stats.len());
            let oldest = (start + 1).saturating_sub(options.window.get());
            let query_range = start * width..end * width;
            let key_range = oldest * width..end * width;
            let attention = crate::attention::ReadoutAttention::forward(
                &queries[query_range.clone()],
                &keys[key_range.clone()],
                &values[key_range.clone()],
                width,
                (
                    nerva::compute::tensor::attention::AttentionMask::SlidingCausal {
                        query_offset: start - oldest,
                        window: options.window,
                    },
                    self.attention_relative_bias,
                ),
                selection,
                #[cfg(feature = "cuda")]
                self.cuda,
            )?;
            let mut attention_seed = Vec::with_capacity(attention.output().len());
            for (relative, (&(steps, spikes), context)) in stats[start..end].iter()
                .zip(attention.output().chunks_exact(width))
                .enumerate()
            {
                let position = start + relative;
                let current = position * width;
                let row = features[current..current + width].iter().zip(context)
                    .map(|(&feature, &context)| residual * feature + options.mix * context)
                    .collect::<Vec<_>>();
                let step = TokenStep {
                    logits: self.readout_logits(&row)?,
                    features: row,
                    spikes,
                    steps: steps as u32,
                };
                let seed = self.accumulate_head(batch, report, &step, tokens[position + 1], steps, rows);
                for (total, seed) in feature_seeds[current..current + width].iter_mut().zip(seed) {
                    *total = residual * seed;
                    attention_seed.push(options.mix * seed);
                }
            }

            let (gradients, bias) = attention.backward(&attention_seed)?;
            query_seeds[query_range].copy_from_slice(&gradients.query);
            for (total, seed) in key_seeds[key_range.clone()].iter_mut().zip(gradients.key) {
                *total += seed;
            }
            for (total, seed) in value_seeds[key_range].iter_mut().zip(gradients.value) {
                *total += seed;
            }
            for (total, gradient) in batch.attention_relative_bias.iter_mut().zip(bias) {
                *total += gradient;
            }
        }
        if let Some(rotary) = &rotary {
            query_seeds = rotary.backward(&query_seeds, 0)?;
            key_seeds = rotary.backward(&key_seeds, 0)?;
        }
        let mut parameter_seeds = self.attention_scales.map(|_| {
            batch.attention_scales.get_or_insert_with(|| {
                crate::attention::AttentionScales::filled(width, 0.0)
            })
        });
        for (channel, seeds) in [query_seeds, key_seeds, value_seeds].into_iter().enumerate() {
            for (index, seed) in seeds.into_iter().enumerate() {
                let column = index % width;
                if let (Some(scales), Some(gradients)) = (self.attention_scales, &mut parameter_seeds) {
                    gradients.0[channel][column] += seed * features[index];
                    feature_seeds[index] += seed * scales.0[channel][column];
                } else {
                    feature_seeds[index] += seed;
                }
            }
        }

        self.backward_readout_rows(raw, feature_seeds)
    }

    fn accumulate_checkpointed(
        &self,
        execution: &mut IterativeExecution,
        tokens: &[usize],
        batch: &mut Batch,
        report: &mut SequenceReport,
        segment: NonZeroUsize,
        supervision_start: usize,
        attention: Option<AttentionTraining>,
        #[cfg(feature = "cuda")] mut projection: Option<&mut CudaProjection>,
        mut profile: Option<&mut CheckpointedTrainingProfile>,
    ) -> TokenResult<()> {
        let initial_start = profile.is_some().then(std::time::Instant::now);
        execution.reset()?;
        let kernel = StraightThroughBackward::from_execution(execution);
        let rows = kernel.edges().rows();
        let size = segment.get();
        let predictions = tokens.len() - 1;
        let mut points = Vec::new();
        let mut raw = Vec::new();
        let mut stats = Vec::new();
        let cached_targets = if attention.is_none() {
            predictions.saturating_sub(supervision_start)
        } else {
            0
        };
        let mut head_cache = replay_head::HeadDeltas::new(self.width, self.vocab_size, cached_targets);
        #[cfg(feature = "cuda-replay-forward-batches")]
        let mut forward_rows = replay_head::ForwardRows::default();
        for start in (0..predictions).step_by(size) {
            points.push((start, execution.continuous_replay_point()?));
            let end = start.saturating_add(size).min(predictions);
            for index in start..end {
                let external = self.token_input(tokens[index])?;
                let summary = execution.run_inference(&external)?;
                let steps = summary.steps as usize;
                if attention.is_some() {
                    raw.extend(self.readout_rows.iter().map(|&row| execution.outputs()[row]));
                    stats.push((steps, summary.spikes));
                } else if index >= supervision_start {
                    let target = tokens[index + 1];
                    #[cfg(feature = "cuda")]
                    if let Some(projection) = projection.as_deref_mut() {
                        #[cfg(feature = "cuda-replay-forward-batches")]
                        {
                            let raw = self.gather_readout(std::iter::once(execution.outputs()));
                            forward_rows.features.extend(self.normalize_readout_rows(&raw)?);
                            forward_rows.targets.push((target, steps, summary.spikes));
                            if forward_rows.targets.len() == replay_head::MAX_CUDA_ROWS {
                                self.finish_checkpointed_head(
                                    projection, &mut forward_rows, &mut head_cache, batch, report, rows,
                                )?;
                            }
                        }
                        #[cfg(not(feature = "cuda-replay-forward-batches"))]
                        {
                            let step = self.project_readout(
                                execution.outputs(), summary.steps, summary.spikes, Some(projection),
                            )?;
                            let delta = self.accumulate_head_bias_gradient(
                                batch, report, &step.logits, target, (steps, step.spikes), rows,
                            );
                            projection.accumulate_weight_gradients(&step.features, &delta, &[0])?;
                            if head_cache.has_space() {
                                head_cache.push(&step.features, &delta);
                            }
                        }
                        continue;
                    }
                    let step = self.project(execution.outputs(), summary.steps, summary.spikes)?;
                    let delta = self.accumulate_head_gradients(batch, report, &step, target, steps, rows);
                    if head_cache.has_space() {
                        head_cache.push(&step.features, &delta);
                    }
                } else {
                    batch.count_unscored(report, summary.spikes, steps, rows);
                }
            }
            #[cfg(feature = "cuda-replay-forward-batches")]
            if let Some(projection) = projection.as_deref_mut() {
                self.finish_checkpointed_head(
                    projection, &mut forward_rows, &mut head_cache, batch, report, rows,
                )?;
            }
        }
        let final_state = execution.continuous_replay_point()?;
        let attention_seeds = attention.map(|options| {
            self.attention_readout_gradients(
                tokens, &raw, &stats, batch, report, rows, options, supervision_start, Some(segment),
            )
        }).transpose()?;
        if let (Some(timing), Some(start)) = (profile.as_deref_mut(), initial_start) {
            timing.initial_forward += start.elapsed();
        }
        let mut activity = vec![0.0; rows];
        let mut slow = vec![0.0; rows];
        let mut graph = Gradients::zeros(kernel.edges().len());
        let mut tapes = Vec::with_capacity(size.min(predictions));
        #[cfg(feature = "cuda")]
        let mut projection_tapes = Vec::new();
        #[cfg(feature = "cuda")]
        let mut projection_deltas = Vec::new();
        for (start, point) in points.into_iter().rev() {
            let replay_start = profile.is_some().then(std::time::Instant::now);
            execution.restore_continuous_replay_point(&point)?;
            let end = start.saturating_add(size).min(predictions);
            for index in start..end {
                let token = tokens[index];
                let run = execution.run_continuous_for_backward(&self.token_input(token)?)?;
                let (tape, seed) = if let Some(seeds) = &attention_seeds {
                    let features = &seeds[index * self.width..(index + 1) * self.width];
                    (Tape::from_run(run, &[]), self.output_seed(features, rows))
                } else if index < supervision_start {
                    (Tape::from_run(run, &[]), OutputGradient::new(vec![0.0; rows]))
                } else {
                    let raw = self.gather_readout(std::iter::once(run.outputs.as_slice()));
                    let readout = self.normalize_readout_rows(&raw)?;
                    let recomputed;
                    let delta = if let Some(cached) = head_cache.matching_delta(index - supervision_start, &readout) {
                        cached
                    } else {
                        let logits = self.project_logits(
                            &readout,
                            #[cfg(feature = "cuda")]
                            projection.as_deref_mut(),
                        )?;
                        let mut delta = softmax(&logits);
                        delta[tokens[index + 1]] -= 1.0;
                        recomputed = delta;
                        &recomputed
                    };
                    let tape = Tape::from_run(run, &[]);
                    #[cfg(feature = "cuda")]
                    if let Some(projection) = projection.as_deref_mut() {
                        projection_tapes.push((token, tape));
                        projection_deltas.extend_from_slice(delta);
                        if projection_tapes.len() == replay_head::MAX_CUDA_ROWS {
                            self.finish_replay_projection(projection, &mut projection_tapes, &mut projection_deltas, &mut tapes, rows)?;
                        }
                        continue;
                    }
                    let features = self.head_feature_seed(delta);
                    let seed = self.readout_seed(features, &tape, rows)?;
                    (tape, seed)
                };
                tapes.push((token, tape, seed));
            }
            #[cfg(feature = "cuda")]
            if let Some(projection) = projection.as_deref_mut() {
                self.finish_replay_projection(projection, &mut projection_tapes, &mut projection_deltas, &mut tapes, rows)?;
            }
            if let (Some(timing), Some(start)) = (profile.as_deref_mut(), replay_start) {
                timing.replay_forward += start.elapsed();
                let mut edge_field_bytes = 0;
                for (_, tape, _) in &tapes {
                    timing.replay_recorded_steps += tape.steps().len() as u128;
                    for step in tape.steps() {
                        edge_field_bytes +=
                            (step.gates.len() as u128 + step.delivered.len() as u128) * 4;
                    }
                }
                timing.peak_replay_edge_field_bytes =
                    timing.peak_replay_edge_field_bytes.max(edge_field_bytes);
            }
            let backward_start = profile.is_some().then(std::time::Instant::now);
            graph = self.backward_segment(&kernel, batch, &mut tapes, &mut activity, &mut slow, graph)?;
            if let (Some(timing), Some(start)) = (profile.as_deref_mut(), backward_start) {
                timing.replay_backward += start.elapsed();
            }
        }
        execution.restore_continuous_replay_point(&final_state)?;
        Ok(())
    }

    #[cfg(feature = "cuda-replay-forward-batches")]
    fn finish_checkpointed_head(
        &self,
        projection: &mut CudaProjection,
        forward: &mut replay_head::ForwardRows,
        head_cache: &mut replay_head::HeadDeltas,
        batch: &mut Batch,
        report: &mut SequenceReport,
        rows: usize,
    ) -> TokenResult<()> {
        if forward.targets.is_empty() {
            return Ok(());
        }
        let logits = projection.project(&forward.features)?;
        for ((target, steps, spikes), (features, logits)) in forward.targets.drain(..).zip(
            forward.features.chunks_exact(self.width).zip(logits.chunks_exact(self.vocab_size)),
        ) {
            let delta = self.accumulate_head_bias_gradient(
                batch, report, logits, target, (steps, spikes), rows,
            );
            if head_cache.has_space() {
                head_cache.push(features, &delta);
            }
            forward.deltas.extend(delta);
        }
        projection.accumulate_weight_gradients_in_order(&forward.features, &forward.deltas, 0)?;
        forward.features.clear();
        forward.deltas.clear();
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn finish_replay_projection(
        &self,
        projection: &mut CudaProjection,
        pending: &mut Vec<(usize, Tape)>,
        deltas: &mut Vec<f32>,
        tapes: &mut Vec<(usize, Tape, OutputGradient)>,
        rows: usize,
    ) -> TokenResult<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let features = projection.input_gradients(deltas)?;
        for ((token, tape), features) in pending.drain(..).zip(features.chunks_exact(self.width)) {
            let seed = self.readout_seed(features.to_vec(), &tape, rows)?;
            tapes.push((token, tape, seed));
        }
        deltas.clear();
        Ok(())
    }

    fn backward_sequence(
        &self,
        kernel: &StraightThroughBackward,
        batch: &mut Batch,
        sequence_tape: &mut Vec<(usize, Tape, OutputGradient)>,
    ) -> TokenResult<()> {
        let rows = kernel.edges().rows();
        let mut activity = vec![0.0; rows];
        let mut slow = vec![0.0; rows];
        let graph = Gradients::zeros(kernel.edges().len());
        self.backward_segment(kernel, batch, sequence_tape, &mut activity, &mut slow, graph)
            .map(|_| ())
    }

    fn backward_segment(
        &self,
        kernel: &StraightThroughBackward,
        batch: &mut Batch,
        sequence_tape: &mut Vec<(usize, Tape, OutputGradient)>,
        activity: &mut Vec<f32>,
        slow: &mut Vec<f32>,
        mut graph: Gradients,
    ) -> TokenResult<Gradients> {
        for (token, tape, mut local) in sequence_tape.drain(..).rev() {
            for (value, carry) in local.rows.iter_mut().zip(activity.iter()) {
                *value += carry;
            }
            let gradients = kernel.backward_continuous_reusing_graph(
                &tape, &local, slow, graph, self.train_routing,
            )?;
            batch.accumulate_continuous(&gradients)?;
            self.accumulate_embedding(batch, token, &gradients.input_seeds);
            *activity = gradients.initial_seed;
            *slow = gradients.initial_slow_seed;
            graph = gradients.graph;
        }
        Ok(graph)
    }

    fn accumulate_prediction(
        &self, batch: &mut Batch, report: &mut SequenceReport, step: &TokenStep,
        target: usize, tape: &Tape, rows: usize,
    ) -> TokenResult<OutputGradient> {
        let feature_seeds = self.accumulate_head(batch, report, step, target, tape.len(), rows);
        self.readout_seed(feature_seeds, tape, rows)
    }

    fn accumulate_head(
        &self, batch: &mut Batch, report: &mut SequenceReport, step: &TokenStep,
        target: usize, steps: usize, rows: usize,
    ) -> Vec<f32> {
        let delta = self.accumulate_head_gradients(batch, report, step, target, steps, rows);
        self.head_feature_seed(&delta)
    }

    fn accumulate_head_gradients(
        &self, batch: &mut Batch, report: &mut SequenceReport, step: &TokenStep,
        target: usize, steps: usize, rows: usize,
    ) -> Vec<f32> {
        self.accumulate_weighted_head_gradients(batch, report, step, target, (steps, rows), 1.0)
    }

    fn accumulate_weighted_head_gradients(
        &self, batch: &mut Batch, report: &mut SequenceReport, step: &TokenStep,
        target: usize, (steps, rows): (usize, usize), weight: f32,
    ) -> Vec<f32> {
        let delta = self.accumulate_weighted_head_bias_gradient(
            batch, report, &step.logits, target, (steps, step.spikes, rows), weight,
        );
        let weights = self.head_weight_gradients(batch);
        for (gradient_row, derivative) in weights.chunks_exact_mut(self.width).zip(&delta) {
            for (gradient, feature) in gradient_row.iter_mut().zip(&step.features) {
                *gradient += derivative * feature;
            }
        }
        delta
    }

    fn head_weight_gradients<'a>(&self, batch: &'a mut Batch) -> &'a mut [f32] {
        let start = self.vocab_size * self.embedding_dim;
        &mut batch.host.edge_weights_mut()[start..start + self.head.len()]
    }

    #[cfg(feature = "cuda")]
    fn accumulate_head_bias_gradient(
        &self, batch: &mut Batch, report: &mut SequenceReport, logits: &[f32],
        target: usize, (steps, spikes): (usize, usize), rows: usize,
    ) -> Vec<f32> {
        self.accumulate_weighted_head_bias_gradient(
            batch, report, logits, target, (steps, spikes, rows), 1.0,
        )
    }

    fn accumulate_weighted_head_bias_gradient(
        &self, batch: &mut Batch, report: &mut SequenceReport, logits: &[f32],
        target: usize, (steps, spikes, rows): (usize, usize, usize), weight: f32,
    ) -> Vec<f32> {
        let updates = (steps as u64).saturating_mul(rows as u64);
        batch.updates = batch.updates.saturating_add(updates);
        let (mut delta, largest, total) = softmax_exponentials(logits);
        report.loss += weight * ((largest + total.ln()) - logits[target]);
        report.tokens += 1;
        report.spikes += spikes;

        for derivative in &mut delta {
            *derivative /= total;
        }
        delta[target] -= 1.0;

        if self.is_direct() {
            for derivative in &mut delta {
                *derivative *= weight;
            }
            return delta;
        }
        let bias_base = self.vocab_size * self.embedding_dim + self.head.len();
        let bias = &mut batch.host.edge_weights_mut()[bias_base..];
        for (gradient, derivative) in bias.iter_mut().zip(&mut delta) {
            *derivative *= weight;
            *gradient += *derivative;
        }
        delta
    }

    fn head_feature_seed(&self, delta: &[f32]) -> Vec<f32> {
        let mut feature_seeds = vec![0.0_f32; self.width];
        // The output matrix is stored by vocabulary row. Preserve each
        // feature's accumulation order while traversing contiguous weights.
        for (weights, derivative) in self.head.chunks_exact(self.width).zip(delta) {
            for (value, weight) in feature_seeds.iter_mut().zip(weights) {
                *value += weight * derivative;
            }
        }
        feature_seeds
    }

    fn readout_seed(
        &self, feature_seeds: Vec<f32>, tape: &Tape, rows: usize,
    ) -> TokenResult<OutputGradient> {
        let raw = if self.normalization.tensor().is_some() {
            let outputs = &tape.steps().last().ok_or("missing readout step")?.outputs_after;
            self.gather_readout(std::iter::once(outputs.as_slice()))
        } else {
            Vec::new()
        };
        let feature_seeds = self.backward_readout_rows(&raw, feature_seeds)?;
        Ok(self.output_seed(&feature_seeds, rows))
    }

    fn output_seed(&self, feature_seeds: &[f32], rows: usize) -> OutputGradient {
        let mut seed_rows = vec![0.0_f32; rows];
        for (&row, &seed) in self.readout_rows.iter().zip(feature_seeds) {
            seed_rows[row] = seed;
        }
        OutputGradient::new(seed_rows)
    }

    #[cfg(feature = "cuda")]
    fn prepare_training_projection(
        &self, backend: Option<&CudaCompute>, capacity: NonZeroUsize, weight_slots: NonZeroUsize,
        predictions: usize,
    ) -> TokenResult<Option<CudaProjection>> {
        // Include the measured 603 × 4,096 Medium head while keeping
        // small heads and short batches on the host to avoid upload overhead.
        if self.quantized.is_some() || self.head.len() < 2_400_000 || predictions < 128 {
            return Ok(None);
        }
        backend.map(|backend| {
            Ok(backend.prepare_projection_with_weight_slots(
                self.head, self.head_bias, NonZeroUsize::new(self.width).unwrap(), capacity, weight_slots,
            )?)
        }).transpose()
    }

    #[cfg(feature = "cuda")]
    fn accumulate_packed(
        &self,
        mut lanes: Vec<IterativeExecution>,
        jobs: &[(&Vec<usize>, u64)],
        host_count: usize,
        backend: &mut nerva::compute::CudaCompute,
        backpropagation: Backpropagation,
        attention: Option<AttentionTraining>,
    ) -> TokenResult<Vec<(Batch, SequenceReport)>> {
        let kernel = StraightThroughBackward::from_execution(&lanes[0]);
        let rows = kernel.edges().rows();
        let mut results: Vec<_> = jobs.iter().map(|_| (
            Batch::new(kernel.edges().len(), host_count, rows),
            SequenceReport { tokens: 0, loss: 0.0, spikes: 0 },
        )).collect();
        let limit = backpropagation.window();
        let mut tapes = limit.filter(|_| attention.is_none()).map(|window| {
            jobs.iter().map(|(sequence, _)| Vec::with_capacity((sequence.len() - 1).min(window))).collect::<Vec<_>>()
        });
        let mut recorded = attention.map(|_| {
            jobs.iter()
                .map(|(sequence, _)| Vec::with_capacity(sequence.len() - 1))
                .collect::<Vec<_>>()
        });
        let predictions = jobs.iter().map(|(sequence, _)| sequence.len() - 1).sum();
        let mut projection = if attention.is_none() {
            self.prepare_training_projection(Some(backend), NonZeroUsize::new(jobs.len()).unwrap(), NonZeroUsize::new(jobs.len()).unwrap(), predictions)?
        } else {
            None
        };
        let projection_workers = if self.head.len() >= 4_000_000 {
            std::thread::available_parallelism().map_or(1, |count| count.get().min(4))
        } else {
            1
        };
        let mut active: Vec<usize> = (0..jobs.len()).collect();
        let mut position = 0;
        while !active.is_empty() {
            let inputs = active.iter().map(|&index| self.token_input(jobs[index].0[position]))
                .collect::<TokenResult<Vec<_>>>()?;
            let runs = IterativeExecution::run_recorded_batch(&mut lanes, &inputs, backend)?;
            if let Some(recorded) = &mut recorded {
                for (&index, run) in active.iter().zip(runs) {
                    let spikes = run.step_reports.iter().map(|report| report.spikes.len()).sum();
                    recorded[index].push((Tape::from_run(run, &[]), spikes));
                }
            } else {
                let raw = self.gather_readout(runs.iter().map(|run| run.outputs.as_slice()));
                let features = self.normalize_readout_rows(&raw)?;
                let readout_rows: Vec<_> = features.chunks_exact(self.width).collect();
                let logits = if let Some(projection) = &mut projection {
                    projection.project(&features)?.chunks_exact(self.vocab_size)
                        .map(<[_]>::to_vec).collect()
                } else if let [row] = readout_rows.as_slice()
                    && projection_workers > 1
                    && self.quantized.is_none()
                {
                    vec![self.parallel_readout_logits(row, NonZeroUsize::new(projection_workers).unwrap())?]
                } else {
                    let workers = NonZeroUsize::new(active.len().min(projection_workers)).unwrap();
                    let mut logits = Vec::with_capacity(active.len());
                    for_each_ordered(
                        &readout_rows,
                        workers,
                        |row| self.readout_logits(row).map_err(|error| error.to_string()),
                        |result| -> TokenResult<()> {
                            logits.push(result?);
                            Ok(())
                        },
                    )?;
                    logits
                };
                let mut feature_seeds = Vec::with_capacity(features.len());
                let mut logit_seeds = projection.as_ref()
                    .map(|_| Vec::with_capacity(active.len() * self.vocab_size));
                for (((&index, run), features), logits) in active.iter().zip(&runs)
                    .zip(readout_rows).zip(logits)
                {
                    let tokens = jobs[index].0;
                    let step = TokenStep {
                        logits,
                        features: features.to_vec(),
                        steps: run.steps,
                        spikes: 0,
                    };
                    let (batch, report) = &mut results[index];
                    if position < backpropagation.supervision_start() {
                        batch.count_unscored(report, step.spikes, run.step_reports.len(), rows);
                        if let Some(logit_seeds) = &mut logit_seeds {
                            logit_seeds.extend(std::iter::repeat_n(0.0, self.vocab_size));
                        } else {
                            feature_seeds.extend(std::iter::repeat_n(0.0, self.width));
                        }
                    } else if let Some(logit_seeds) = &mut logit_seeds {
                        logit_seeds.extend(self.accumulate_head_bias_gradient(
                            batch, report, &step.logits, tokens[position + 1], (run.step_reports.len(), step.spikes), rows,
                        ));
                    } else {
                        feature_seeds.extend(self.accumulate_head(
                            batch, report, &step, tokens[position + 1], run.step_reports.len(), rows,
                        ));
                    }
                }
                if let (Some(projection), Some(logit_seeds)) = (&mut projection, logit_seeds) {
                    feature_seeds = if position >= backpropagation.supervision_start() {
                        projection.backward(&features, &logit_seeds, &active)?
                    } else {
                        projection.input_gradients(&logit_seeds)?
                    };
                }
                let seeds = self.backward_readout_rows(&raw, feature_seeds)?;
                for ((&index, run), seed) in active.iter().zip(runs).zip(seeds.chunks_exact(self.width)) {
                    let tape = Tape::from_run(run, &[]);
                    let seed = self.output_seed(seed, rows);
                    let token = jobs[index].0[position];
                    if let Some(tapes) = &mut tapes {
                        tapes[index].push((token, tape, seed));
                    } else {
                        let gradients = kernel.backward_continuous(&tape, &seed)?;
                        let (batch, _) = &mut results[index];
                        batch.accumulate_continuous(&gradients)?;
                        self.accumulate_embedding(batch, token, &gradients.input_seeds);
                    }
                }
            }
            position += 1;
            if let (Some(tapes), Some(limit)) = (&mut tapes, limit)
                && position.is_multiple_of(limit)
            {
                self.backward_packed_tapes(&kernel, &mut results, tapes)?;
            }
            for lane in (0..active.len()).rev() {
                let index = active[lane];
                if position + 1 == jobs[index].0.len() {
                    active.swap_remove(lane);
                    lanes.swap_remove(lane);
                }
            }
        }
        if let Some(mut tapes) = tapes {
            self.backward_packed_tapes(&kernel, &mut results, &mut tapes)?;
        }
        if let (Some(attention), Some(recorded)) = (attention, recorded) {
            for (((tokens, _), recorded), (batch, report)) in jobs.iter().zip(recorded).zip(&mut results) {
                self.accumulate_recorded_attention(
                    &kernel, tokens, recorded, batch, report,
                    attention, backpropagation.supervision_start(),
                )?;
            }
        }
        if let Some(projection) = projection
            && let Some(weights) = projection.weight_gradients()?
        {
            for ((batch, _), weights) in results.iter_mut().zip(weights.chunks_exact(self.head.len())) {
                self.head_weight_gradients(batch).copy_from_slice(weights);
            }
        }
        Ok(results)
    }

    #[cfg(feature = "cuda")]
    fn backward_packed_tapes(
        &self,
        kernel: &StraightThroughBackward,
        results: &mut [(Batch, SequenceReport)],
        tapes: &mut [Vec<(usize, Tape, OutputGradient)>],
    ) -> TokenResult<()> {
        // Each lane owns its remaining tape and gradients. Preserve lane
        // order for the caller's deterministic batch reduction.
        let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let worker_count = available.min(4).min(tapes.iter().filter(|tape| !tape.is_empty()).count());
        let backward = |results: &mut [(Batch, SequenceReport)],
                        tapes: &mut [Vec<(usize, Tape, OutputGradient)>]| -> Result<(), String> {
            for ((batch, _), tape) in results.iter_mut().zip(tapes) {
                if !tape.is_empty() {
                    self.backward_sequence(kernel, batch, tape)
                        .map_err(|error| error.to_string())?;
                }
            }
            Ok(())
        };
        if worker_count > 1 {
            let lane_chunk = tapes.len().div_ceil(worker_count);
            std::thread::scope(|scope| -> TokenResult<()> {
                let workers: Vec<_> = results.chunks_mut(lane_chunk)
                    .zip(tapes.chunks_mut(lane_chunk))
                    .map(|(results, tapes)| scope.spawn(move || backward(results, tapes)))
                    .collect();
                for worker in workers {
                    worker.join().map_err(|_| "CUDA backward worker panicked")??;
                }
                Ok(())
            })?;
        } else {
            backward(results, tapes)?;
        }
        Ok(())
    }

    /// Runs the backbone for one token and records the tape of the run.
    fn accumulate_embedding(&self, batch: &mut Batch, token: usize, row_seeds: &[Vec<f32>]) {
        // Each internal step receives the same embedding row.
        let embedding_base = token * self.embedding_dim;
        for step_seed in row_seeds {
            for (index, row) in self.input_rows.iter().enumerate() {
                batch.host.edge_weights_mut()[embedding_base + index] +=
                    step_seed[*row] * self.embedding_scale;
            }
        }
    }

    fn run_token(&self, execution: &mut IterativeExecution, token: usize) -> TokenResult<(TokenStep, Tape)> {
        let external = self.token_input(token)?;
        let initial = if execution.continuous_params().is_none() {
            execution.outputs().to_vec()
        } else {
            Vec::new()
        };
        let report = execution.run(&external)?;
        let spikes = report.step_reports.iter().map(|step| step.spikes.len()).sum();
        let prediction = self.project(&report.outputs, report.steps, spikes)?;
        Ok((prediction, Tape::from_run(report, &initial)))
    }

    fn token_input(&self, token: usize) -> TokenResult<Vec<(NeuronId, f32)>> {
        if token >= self.vocab_size {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        if self.is_direct() {
            return Ok(vec![self.direct_token_drive(token)?]);
        }
        let expanded;
        let row = if let Some(weights) = self.quantized {
            expanded = weights.embedding.expand_row(token)?;
            expanded.as_slice()
        } else {
            &self.embedding[token * self.embedding_dim..(token + 1) * self.embedding_dim]
        };
        Ok(self.input_ids.iter().zip(row)
            .map(|(&id, value)| (id, value * self.embedding_scale))
            .collect())
    }

    fn direct_token_drive(&self, token: usize) -> TokenResult<(NeuronId, f32)> {
        Ok(indexed_neuron_drive(
            self.input_ids,
            token,
            self.embedding_scale,
        )?)
    }

    fn project(&self, outputs: &[f32], steps: u32, spikes: usize) -> TokenResult<TokenStep> {
        self.project_readout(outputs, steps, spikes, #[cfg(feature = "cuda")] None)
    }

    fn project_readout(
        &self,
        outputs: &[f32],
        steps: u32,
        spikes: usize,
        #[cfg(feature = "cuda")] projection: Option<&mut CudaProjection>,
    ) -> TokenResult<TokenStep> {
        let features = self.readout_features(outputs)?;
        let logits = self.project_logits(&features, #[cfg(feature = "cuda")] projection)?;
        Ok(TokenStep { logits, features, spikes, steps })
    }

    fn readout_features(&self, outputs: &[f32]) -> TokenResult<Vec<f32>> {
        if self.is_direct() {
            return Ok(read_neuron_activities(outputs, self.readout_rows)?);
        }
        let raw = self.gather_readout(std::iter::once(outputs));
        self.normalize_readout_rows(&raw)
    }

    fn project_logits(
        &self,
        features: &[f32],
        #[cfg(feature = "cuda")] projection: Option<&mut CudaProjection>,
    ) -> TokenResult<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(projection) = projection {
            return Ok(projection.project(features)?);
        }
        self.readout_logits(features)
    }

    fn gather_readout<'a>(&self, outputs: impl Iterator<Item = &'a [f32]>) -> Vec<f32> {
        outputs.flat_map(|row| self.readout_rows.iter().map(move |&index| row[index])).collect()
    }

    fn normalize_readout_rows(&self, raw: &[f32]) -> TokenResult<Vec<f32>> {
        if self.is_direct() {
            return Ok(raw.to_vec());
        }
        if let Some((normalization, epsilon)) = self.normalization.tensor() {
            return self.normalize_readout(normalization, raw, epsilon, None);
        }
        // Calibrated centering removes the common mode of each row.
        let mut centered = raw.to_vec();
        self.center_readout_rows(&mut centered);
        Ok(centered)
    }

    fn backward_readout_rows(&self, raw: &[f32], mut seeds: Vec<f32>) -> TokenResult<Vec<f32>> {
        if self.is_direct() {
            for seed in &mut seeds {
                *seed /= self.readout_scale;
            }
            return Ok(seeds);
        }
        if let Some((normalization, epsilon)) = self.normalization.tensor() {
            return self.normalize_readout(normalization, raw, epsilon, Some(&seeds));
        }
        self.center_readout_rows(&mut seeds);
        Ok(seeds)
    }

    fn center_readout_rows(&self, values: &mut [f32]) {
        for row in values.chunks_exact_mut(self.width) {
            let mean = row.iter().sum::<f32>() / self.width as f32;
            for value in row {
                *value = (*value - mean) / self.readout_scale;
            }
        }
    }

    fn normalize_readout(
        &self,
        normalization: Normalization,
        raw: &[f32],
        epsilon: f32,
        seed: Option<&[f32]>,
    ) -> TokenResult<Vec<f32>> {
        let scale = vec![1.0; self.width];
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.cuda {
            return Ok(match seed {
                Some(seed) => cuda.normalize_backward(normalization, raw, &scale, None, epsilon, seed)?.input,
                None => cuda.normalize(normalization, raw, &scale, None, epsilon)?,
            });
        }
        Ok(match seed {
            Some(seed) => normalization.backward(raw, &scale, None, epsilon, seed)?.input,
            None => normalization.forward(raw, &scale, None, epsilon)?,
        })
    }

    fn parallel_readout_logits(&self, features: &[f32], workers: NonZeroUsize) -> TokenResult<Vec<f32>> {
        let lanes = self.vocab_size.div_ceil(workers.get());
        let ranges: Vec<_> = (0..self.vocab_size).step_by(lanes)
            .map(|start| start..(start + lanes).min(self.vocab_size))
            .collect();
        let mut logits = Vec::with_capacity(self.vocab_size);
        for_each_ordered(
            &ranges,
            workers,
            |range| self.readout_logits_range(features, range.clone()),
            |values| -> TokenResult<()> {
                logits.extend(values?);
                Ok(())
            },
        )?;
        Ok(logits)
    }

    fn readout_logits_range(&self, features: &[f32], rows: std::ops::Range<usize>)
        -> Result<Vec<f32>, nerva::compute::tensor::quantization::QuantizationError> {
        let mut logits = self.head_bias[rows.clone()].to_vec();
        if let Some(weights) = self.quantized {
            weights.head.add_projection_rows(features, rows, &mut logits)?;
            return Ok(logits);
        }
        let weights = &self.head[rows.start * self.width..rows.end * self.width];
        for (weights, logit) in weights.chunks_exact(self.width).zip(&mut logits) {
            *logit += weights.iter().zip(features)
                .map(|(weight, feature)| weight * feature)
                .sum::<f32>();
        }
        Ok(logits)
    }

    fn readout_logits(&self, features: &[f32]) -> TokenResult<Vec<f32>> {
        if self.is_direct() {
            return Ok(features.iter().map(|value| value / self.readout_scale).collect());
        }
        if self.quantized.is_some_and(|weights| weights.head.value_bytes() >= 4_000_000) {
            let workers = std::thread::available_parallelism()
                .unwrap_or(NonZeroUsize::MIN)
                .min(NonZeroUsize::new(4).unwrap());
            return self.parallel_readout_logits(features, workers);
        }
        Ok(self.readout_logits_range(features, 0..self.vocab_size)?)
    }

}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrozenTable {
    Input,
    Output,
    Both,
}

/// Gradients accumulated over one sequence.
struct Batch {
    graph: Gradients,
    local: Option<LocalUpdates>,
    host: Gradients,
    frozen_table: Option<FrozenTable>,
    attention_scales: Option<crate::attention::AttentionScales>,
    attention_relative_bias: Vec<f32>,
    updates: u64,
    memory: f32,
    memory_rows: Vec<f32>,
    bias: f32,
    bias_rows: Vec<f32>,
    gate: [f32; 3],
    slow: [f32; 3],
    slow_drift_limit: Option<f64>,
    slow_retention_rows: Vec<f32>,
    noise: f32,
}

impl Batch {
    fn count_unscored(&mut self, report: &mut SequenceReport, spikes: usize, steps: usize, rows: usize) {
        self.updates = self.updates.saturating_add((steps as u64).saturating_mul(rows as u64));
        report.spikes += spikes;
    }

    fn accumulate_continuous(&mut self, gradients: &ContinuousBackward) -> TokenResult<()> {
        self.graph.accumulate(&gradients.graph)?;
        self.memory += gradients.memory;
        for (total, &value) in self.memory_rows.iter_mut().zip(&gradients.memory_rows) {
            *total += value;
        }
        self.bias += gradients.bias;
        for (total, &value) in self.bias_rows.iter_mut().zip(&gradients.bias_rows) {
            *total += value;
        }
        self.noise += gradients.noise;
        for (total, value) in self.gate.iter_mut().zip(gradients.gate) {
            *total += value;
        }
        for (total, value) in self.slow.iter_mut().zip(gradients.slow) {
            *total += value;
        }
        if self.slow_retention_rows.is_empty() {
            self.slow_retention_rows.resize(gradients.slow_retention_rows.len(), 0.0);
        }
        for (total, &value) in self.slow_retention_rows.iter_mut().zip(&gradients.slow_retention_rows) {
            *total += value;
        }
        Ok(())
    }


    fn accumulate(&mut self, local: &Self) -> TokenResult<()> {
        self.graph.accumulate(&local.graph)?;
        self.host.accumulate(&local.host)?;
        if let Some(local_scales) = &local.attention_scales {
            let scales = self.attention_scales.get_or_insert_with(|| {
                crate::attention::AttentionScales::filled(local_scales.0[0].len(), 0.0)
            });
            for (total, &gradient) in scales.0.iter_mut().flatten().zip(local_scales.0.iter().flatten()) {
                *total += gradient;
            }
        }
        if !local.attention_relative_bias.is_empty() {
            self.attention_relative_bias.resize(local.attention_relative_bias.len(), 0.0);
            for (total, &gradient) in self.attention_relative_bias.iter_mut().zip(&local.attention_relative_bias) {
                *total += gradient;
            }
        }
        self.updates = self.updates.saturating_add(local.updates);
        self.memory += local.memory;
        for (total, &value) in self.memory_rows.iter_mut().zip(&local.memory_rows) {
            *total += value;
        }
        self.bias += local.bias;
        for (total, &value) in self.bias_rows.iter_mut().zip(&local.bias_rows) {
            *total += value;
        }
        self.noise += local.noise;
        for (total, value) in self.gate.iter_mut().zip(local.gate) {
            *total += value;
        }
        for (total, value) in self.slow.iter_mut().zip(local.slow) {
            *total += value;
        }
        if self.slow_retention_rows.is_empty() {
            self.slow_retention_rows.resize(local.slow_retention_rows.len(), 0.0);
        }
        for (total, &value) in self.slow_retention_rows.iter_mut().zip(&local.slow_retention_rows) {
            *total += value;
        }
        Ok(())
    }


    fn new(edges: usize, host_parameters: usize, rows: usize) -> Self {
        Self {
            graph: Gradients::zeros(edges),
            local: None,
            host: Gradients::zeros(host_parameters),
            frozen_table: None,
            attention_scales: None,
            attention_relative_bias: Vec::new(),
            updates: 0,
            memory: 0.0,
            memory_rows: vec![0.0; rows],
            bias: 0.0,
            bias_rows: vec![0.0; rows],
            gate: [0.0; 3],
            slow: [0.0; 3],
            slow_drift_limit: None,
            slow_retention_rows: Vec::new(),
            noise: 0.0,
        }
    }
}

/// A calibrated backbone: the graph it runs on and what was measured.
struct Calibrated {
    network: RebuildTemplate,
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
    channels: &'a BTreeMap<SynapseId, SignalChannel>,
    bias_offsets: &'a BTreeMap<NeuronId, f32>,
    memory_offsets: &'a BTreeMap<NeuronId, f32>,
    slow_retention_offsets: &'a BTreeMap<NeuronId, f32>,
    routing: RoutingConfig,
    embedding: &'a [f32],
    input_ids: &'a [NeuronId],
    readout_ids: &'a [NeuronId],
}

impl Calibration<'_> {
    fn continuous(
        &self,
        params: ContinuousParams,
        external_amplitude: f32,
        max_gain: f64,
        slow_scale: Option<f32>,
        attach: impl FnOnce(IterativeExecution) -> IterativeExecution,
    ) -> TokenResult<(Calibrated, StabilityBounds, f32)> {
        let (embedding_scale, external_bound) = self.continuous_embedding_scale(external_amplitude)?;
        let config = iterative_config(self.config, self.routing);
        let mut execution = IterativeExecution::new_continuous(
            self.template.clone(), config, params,
        )?;
        if !self.channels.is_empty() {
            execution.set_channels(self.channels.clone())?;
        }
        if !self.bias_offsets.is_empty() {
            execution.set_continuous_bias_offsets(self.bias_offsets.clone())?;
        }
        if !self.memory_offsets.is_empty() {
            execution.set_continuous_memory_offsets(self.memory_offsets.clone())?;
        }
        if !self.slow_retention_offsets.is_empty() {
            execution.set_continuous_slow_retention_offsets(self.slow_retention_offsets.clone())?;
        }
        let (scale, slow_scale) =
            continuous_plastic_weight_scale(&execution, external_bound, max_gain, slow_scale)?;
        if scale < 1.0 {
            let scale = scale * (1.0 - 8.0 * f64::from(f32::EPSILON));
            for id in execution.edges().synapse_ids().to_vec() {
                let synapse = execution.network_mut().synapse_mut(id)
                    .ok_or("calibration edge is missing from the graph")?;
                if synapse.is_enabled() && synapse.is_plastic() && !self.channels.contains_key(&id) {
                    let weight = f64::from(synapse.weight().get()) * scale;
                    synapse.set_weight(Weight::new(weight as f32)?)?;
                }
            }
            execution.refresh_edges()?;
        }
        let bounds = continuous_weighted_bounds(&execution, external_bound, slow_scale)?;
        if bounds.contraction_factor.is_none_or(|factor| factor > max_gain) {
            return Err("rounded weights exceed the requested gain bound".into());
        }
        let calibrated = self.finish_continuous(attach(execution), embedding_scale)?;
        Ok((calibrated, bounds, slow_scale))
    }

    fn continuous_embedding_scale(&self, external_amplitude: f32) -> TokenResult<(f32, f32)> {
        let max_embedding = self.embedding.iter().map(|value| value.abs())
            .fold(self.config.embedding_bound, f32::max);
        let embedding_scale = external_amplitude / max_embedding;
        if !embedding_scale.is_finite() || embedding_scale <= 0.0 {
            return Err("calibration embedding scale is outside the representable range".into());
        }
        let external_bound = (embedding_scale * max_embedding).max(external_amplitude);
        Ok((embedding_scale, external_bound))
    }

    fn finish_continuous(
        &self, mut execution: IterativeExecution, embedding_scale: f32,
    ) -> TokenResult<Calibrated> {
        let noise_stream = !self.config.seed;
        execution.set_noise_stream_state(noise_stream);
        let measurement = measure_backbone(
            self.config, &mut execution, self.embedding, self.input_ids, self.readout_ids,
            embedding_scale,
        )?;
        let readout_scale = if self.config.calibrate_readout {
            if !measurement.feature_rms.is_finite() || measurement.feature_rms <= 0.0 {
                return Err("calibration produced no finite centered readout signal".into());
            }
            measurement.feature_rms
        } else {
            self.config.readout_scale
        };
        execution.reset()?;
        execution.set_noise_stream_state(noise_stream);
        let weight_budget = incoming_weight_sums(execution.network(), execution.edges())?;
        Ok(Calibrated {
            network: RebuildTemplate::Complete(execution.network().clone()), execution, embedding_scale, readout_scale,
            weight_budget, measurement,
        })
    }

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
        measure_backbone(
            self.config, execution, self.embedding, self.input_ids, self.readout_ids, embedding_scale,
        )
    }

    /// Builds and measures one candidate pair of scales.
    fn measure_at(&self, weight_scale: f32, embedding_scale: f32) -> TokenResult<Measurement> {
        let (_, mut execution) = self.build(weight_scale)?;
        self.measure(&mut execution, embedding_scale)
    }
}

fn measure_backbone(
    config: &TokenConfig,
    execution: &mut IterativeExecution,
    embedding: &[f32],
    input_ids: &[NeuronId],
    readout_ids: &[NeuronId],
    embedding_scale: f32,
) -> TokenResult<Measurement> {
    let input_rows = rows_of(execution.neuron_ids(), input_ids)?;
    let readout_rows = rows_of(execution.neuron_ids(), readout_ids)?;
    let inputs = scaling::Inputs {
        embedding,
        embedding_dim: config.embedding_dim,
        input_ids,
        input_rows: &input_rows,
        readout_rows: &readout_rows,
        tokens: config.calibration_tokens,
    };
    scaling::measure(execution, &inputs, embedding_scale)
}

/// Scales weights and embedding until the measured drive and input deviation
/// hit their targets.
///
/// The CPU reference uses a measured log-space search that assumes a locally
/// increasing response. Strong feedback or spiking may violate that assumption.
/// The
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
        channels: &BTreeMap::new(),
        bias_offsets: &BTreeMap::new(),
        memory_offsets: &BTreeMap::new(),
        slow_retention_offsets: &BTreeMap::new(),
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
    let weight_budget = config.stability_factor * incoming_weight_sums(&network, execution.edges())?;

    Ok(Calibrated {
        network: RebuildTemplate::Complete(network),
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
fn incoming_weight_sums(network: &Network, edges: &EdgeTable) -> TokenResult<f32> {
    let mut sums = vec![0.0_f32; edges.rows()];
    for (index, id) in edges.synapse_ids().iter().enumerate() {
        let synapse = network
            .synapse(*id)
            .ok_or("an edge of the table is missing from the graph")?;
        if synapse.is_enabled() && edges.channels()[index].carries_amplitude() {
            sums[edges.targets()[index] as usize] += synapse.weight().get();
        }
    }
    Ok(sums.iter().copied().fold(0.0_f32, f32::max))
}

/// Reserves part of each incoming budget for fixed weights and scales
/// plastic weights to fit the remainder.
fn clamp_incoming_weights(
    network: &mut Network,
    edges: &EdgeTable,
    budget: f32,
) -> TokenResult<()> {
    let mut fixed = vec![0.0_f32; edges.rows()];
    let mut plastic = vec![0.0_f32; edges.rows()];
    for (index, (&id, &target)) in edges.synapse_ids().iter().zip(edges.targets()).enumerate() {
        let synapse = network.synapse(id).ok_or("an edge of the table is missing from the graph")?;
        if !synapse.is_enabled() || !edges.channels()[index].carries_amplitude() {
            continue;
        }
        let sums = if synapse.is_plastic() { &mut plastic } else { &mut fixed };
        sums[target as usize] += synapse.weight().get();
    }
    for (index, (&id, &target)) in edges.synapse_ids().iter().zip(edges.targets()).enumerate() {
        let row = target as usize;
        let available = (budget - fixed[row]).max(0.0);
        if plastic[row] <= available {
            continue;
        }
        let synapse = network.synapse_mut(id).ok_or("an edge of the table is missing from the graph")?;
        if synapse.is_enabled() && synapse.is_plastic() && edges.channels()[index].carries_amplitude() {
            let magnitude = synapse.weight().get() * available / plastic[row];
            synapse.set_weight(Weight::new(magnitude)?)?;
        }
    }
    Ok(())
}

fn set_token_gate_channels(
    execution: &mut IterativeExecution,
    ids: impl Iterator<Item = SynapseId>,
) -> TokenResult<()> {
    let channels: BTreeMap<_, _> = ids.map(|id| (id, SignalChannel::Gate)).collect();
    if channels.keys().any(|&id| execution.network().synapse(id).is_none()) {
        return Err("Token gate channel refers to a missing synapse".into());
    }
    execution.set_channels(channels)?;
    Ok(())
}

fn copy_execution_overrides(from: &IterativeExecution, to: &mut IterativeExecution) -> TokenResult<()> {
    if !from.channel_overrides().is_empty() {
        to.set_channels(from.channel_overrides().clone())?;
    }
    if !from.continuous_bias_offsets().is_empty() {
        to.set_continuous_bias_offsets(from.continuous_bias_offsets().clone())?;
    }
    if !from.continuous_memory_offsets().is_empty() {
        to.set_continuous_memory_offsets(from.continuous_memory_offsets().clone())?;
    }
    if !from.continuous_slow_retention_offsets().is_empty() {
        to.set_continuous_slow_retention_offsets(from.continuous_slow_retention_offsets().clone())?;
    }
    Ok(())
}

fn updated_offsets(
    current: &BTreeMap<NeuronId, f32>,
    neurons: &[NeuronId],
    gradients: &[f32],
    rate: f32,
    clip: f32,
) -> BTreeMap<NeuronId, f32> {
    let mut next = current.clone();
    if next.is_empty() {
        return next;
    }
    // A validated full set has exactly the ascending graph row order.
    if next.len() == neurons.len() {
        for (value, &gradient) in next.values_mut().zip(gradients) {
            *value -= rate * gradient.clamp(-clip, clip);
        }
        return next;
    }
    for (&id, &gradient) in neurons.iter().zip(gradients) {
        if let Some(value) = next.get_mut(&id) {
            *value -= rate * gradient.clamp(-clip, clip);
        }
    }
    next
}

fn validate_token_halting(
    config: &TokenConfig,
    continuous: Option<ContinuousParams>,
    halting: HaltingConfig,
) -> TokenResult<()> {
    halting.validate()?;
    if halting.max_steps != config.steps
        || halting.mode == HaltingMode::Learned
        || (halting.mode != HaltingMode::Fixed && continuous.is_none())
    {
        return Err("Token halting requires the configured step limit and a continuous backbone for convergence or budget modes".into());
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

/// Numerically stable softmax.
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let (mut probabilities, _, total) = softmax_exponentials(logits);
    for value in &mut probabilities {
        *value /= total;
    }
    probabilities
}

fn softmax_exponentials(logits: &[f32]) -> (Vec<f32>, f32, f32) {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<f32> = logits.iter().map(|logit| (logit - largest).exp()).collect();
    let total = exponentials.iter().sum();
    (exponentials, largest, total)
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

#[cfg(all(test, feature = "cuda"))]
mod replay_projection_tests {
    use super::*;

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored"]
    fn replay_cuda_head_preserves_updates_across_sequences() -> TokenResult<()> {
        let vocabulary_size = 25_000;
        let mut host_head = TokenModel::from_size(scaling::ModelSize {
            neurons: 384, layers: 4, degree: 8, steps: 2, context_length: 69, vocabulary_size,
        })?.into_model();
        assert_eq!(host_head.head.len(), 2_400_000);
        let initial = host_head.training_checkpoint()?;
        let mut cuda_head = TokenModel::from_checkpoint(&initial)?;
        host_head.use_cuda(0)?;
        cuda_head.use_cuda(0)?;
        // Both models use CUDA for the replayed cell transitions. Only the
        // reference keeps the original host readout and its gradients.
        host_head.cuda = None;
        let batch = [(0..69).map(|id| 11 * id + 3).collect(),
                     (0..62).map(|id| 7 * id + 4).collect()];
        // More than one CUDA input-gradient group in the largest segment.
        let segment = NonZeroUsize::new(43).unwrap();
        let reference = host_head.train_batch_checkpointed(&batch, segment, None, None)?;
        let actual = cuda_head.train_batch_checkpointed(&batch, segment, None, None)?;
        assert_eq!(reference.tokens, 129);
        assert_eq!(reference, actual);
        let original = TokenModel::from_checkpoint(&initial)?;
        assert_ne!(original.head, host_head.head);
        assert_eq!(host_head.head, cuda_head.head);
        assert_eq!(host_head.head_bias, cuda_head.head_bias);
        assert_eq!(host_head.embedding, cuda_head.embedding);
        assert_eq!(host_head.execution.edges().amplitudes(), cuda_head.execution.edges().amplitudes());
        Ok(())
    }
}

#[cfg(test)]
mod attention_training_tests {
    use super::*;
    use crate::AttentionReadout;

    #[cfg(feature = "cuda")]
    #[test]
    fn parallel_readout_preserves_vocabulary_order_with_uneven_chunks() -> TokenResult<()> {
        let mut token_model = TokenModel::new(7, TokenConfig::default())?;
        let (model, _) = token_model.sequence_parts();
        let features = vec![0.25; model.width];
        let serial = model.readout_logits(&features)?;
        let parallel = model.parallel_readout_logits(&features, NonZeroUsize::new(4).unwrap())?;
        assert_eq!(serial, parallel);
        Ok(())
    }

    #[test]
    fn readout_margin_checks_each_competitors_error_budget() -> TokenResult<()> {
        let config = TokenConfig { readout_width: 2, ..TokenConfig::default() };
        let mut model = TokenModel::new(3, config)?;
        model.head.copy_from_slice(&[1.0, 0.0, 0.0, 2.0, 0.0, -4.0]);
        model.head_bias.copy_from_slice(&[0.0, 0.0, -1.0]);

        assert_eq!(model.readout_margin_winner(&[2.0, 0.0], 0.5)?, Some(0));
        assert_eq!(model.readout_margin_winner(&[2.0, 0.0], 0.625)?, None);
        assert_eq!(model.readout_margin_winner(&[2.0, 1.0], 0.0)?, None);
        assert!(model.readout_margin_winner(&[2.0, 0.0], -1.0).is_err());
        assert!(model.readout_margin_winner(&[2.0, f32::NAN], 0.0).is_err());
        assert_eq!(model.readout_pairwise_margin_winner(&[2.0, 0.0], &[0.625, 0.0])?, Some(0));
        assert_eq!(model.readout_pairwise_margin_winner(&[2.0, 1.0], &[0.0, 0.0])?, None);
        assert!(model.readout_pairwise_margin_winner(&[2.0, 0.0], &[0.5]).is_err());
        model.head.copy_from_slice(&[4.0, 1.0, 4.0, 0.0, 4.0, -1.0]);
        model.head_bias.fill(0.0);
        assert_eq!(model.readout_margin_winner(&[3.0, 2.0], 1.0)?, None);
        assert_eq!(model.readout_pairwise_margin_winner(&[3.0, 2.0], &[1.0, 1.0])?, Some(0));
        Ok(())
    }

    #[test]
    fn causal_attention_embedding_gradient_matches_finite_differences() -> TokenResult<()> {
        check_attention_gradients(false, ReadoutNormalization::default())
    }

    #[test]
    fn causal_attention_projection_gradients_match_finite_differences() -> TokenResult<()> {
        check_attention_gradients(true, ReadoutNormalization::default())
    }

    #[test]
    fn parallel_attention_preserves_order_and_learns_shared_parameters() -> TokenResult<()> {
        let config = TokenConfig { readout_width: 4, ..TokenConfig::default() };
        let mut serial = TokenModel::new(6, config)?;
        serial.use_continuous_backbone(ContinuousParams::default())?;
        serial.enable_trainable_attention_scales()?;
        serial.enable_trainable_attention_relative_bias(NonZeroUsize::new(3).unwrap())?;
        let initial = serial.training_checkpoint()?;
        let mut one = TokenModel::from_checkpoint(&initial)?;
        let mut three = TokenModel::from_checkpoint(&initial)?;
        let options = AttentionReadout {
            window: NonZeroUsize::new(3).unwrap(),
            mix: 0.6,
            rotary_base: Some(10_000.0),
        };
        let sequences = [vec![1, 2, 3, 5], vec![2, 3, 1, 4, 5], vec![5, 2, 3]];
        for _ in 0..2 {
            let reference = serial.train_batch_with_attention_on_suffix_and_bias_rate(
                &sequences, options, 1, 2.0,
            )?;
            let a = one.train_batch_with_attention_parallel(
                &sequences, options, 1, Some(2.0), NonZeroUsize::MIN,
            )?;
            let b = three.train_batch_with_attention_parallel(
                &sequences, options, 1, Some(2.0), NonZeroUsize::new(3).unwrap(),
            )?;
            assert_eq!(a, b);
            assert_eq!(one.host_values(), three.host_values());
            assert_eq!(one.execution.edges().amplitudes(), three.execution.edges().amplitudes());
            assert_eq!(one.attention_scales, three.attention_scales);
            assert_eq!(one.attention_relative_bias(), three.attention_relative_bias());
            assert_eq!(reference.tokens, b.tokens);
            assert!((reference.loss - b.loss).abs() < 1e-5);
            for (&serial, &parallel) in serial.attention_relative_bias().iter().zip(three.attention_relative_bias()) {
                assert!((serial - parallel).abs() < 1e-5);
            }
            for (&serial, &parallel) in serial.attention_scales.as_ref().unwrap().0.iter().flatten()
                .zip(three.attention_scales.as_ref().unwrap().0.iter().flatten())
            {
                assert!((serial - parallel).abs() < 1e-5);
            }
        }
        assert_ne!(three.attention_scales, initial.attention_scales);
        assert_ne!(three.attention_relative_bias, initial.attention_relative_bias);
        Ok(())
    }

    #[test]
    fn causal_attention_layer_norm_embedding_gradient_matches_finite_differences() -> TokenResult<()> {
        check_attention_gradients(false, ReadoutNormalization::LayerNorm { epsilon: 0.001 })
    }

    fn check_attention_gradients(
        trainable: bool,
        normalization: ReadoutNormalization,
    ) -> TokenResult<()> {
        let config = TokenConfig {
            readout_width: 4,
            ..TokenConfig::default()
        };
        let mut token_model = TokenModel::new(6, config)?;
        token_model.use_continuous_backbone(ContinuousParams {
            memory: 0.1,
            ..ContinuousParams::default()
        })?;
        token_model.use_readout_normalization(normalization)?;
        if trainable {
            token_model.enable_trainable_attention_scales()?;
            let initial_bias = vec![0.1, -0.2];
            token_model.initialize_attention_relative_bias(initial_bias.clone())?;
            assert!(token_model.initialize_attention_relative_bias(vec![f32::NAN]).is_err());
            assert_eq!(token_model.attention_relative_bias, initial_bias);
        }
        let initial = token_model.training_checkpoint()?;
        let options = AttentionReadout {
            window: NonZeroUsize::new(2).unwrap(),
            mix: 0.65,
            rotary_base: Some(10_000.0),
        };
        let tokens = [1, 2, 3, 5];
        let mut batch = Batch::new(token_model.execution().edges().len(), token_model.host_parameters(), token_model.execution().edges().rows());
        let mut report = SequenceReport { tokens: 0, loss: 0.0, spikes: 0 };
        let (model, execution) = token_model.sequence_parts();
        model.accumulate_attention(
            execution, &tokens, &mut batch, &mut report,
            AttentionTraining { readout: options, bias_learning_rate: None, selection: AttentionSelection::Dense }, 1,
        )?;

        let loss = |snapshot: &TokenTrainingCheckpoint| -> TokenResult<f32> {
            let mut model = TokenModel::from_checkpoint(snapshot)?;
            let mut session = model.attention_session(options)?;
            let mut total = 0.0;
            for (position, pair) in tokens.windows(2).enumerate() {
                let logits = session.forward(pair[0])?.logits;
                if position > 0 {
                    total += cross_entropy(&logits, pair[1]);
                }
            }
            Ok(total)
        };
        assert_eq!(report.loss, loss(&initial)?);
        let width = token_model.config().embedding_dim;
        let (index, &analytic) = batch.host.edge_weights()[width..2 * width].iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        assert!(analytic.abs() > 1e-4);
        let epsilon = 0.002;
        let finite_difference = |vary: &dyn Fn(&mut TokenTrainingCheckpoint, f32)| -> TokenResult<f32> {
            let mut plus = initial.clone();
            let mut minus = initial.clone();
            vary(&mut plus, epsilon);
            vary(&mut minus, -epsilon);
            Ok((loss(&plus)? - loss(&minus)?) / (2.0 * epsilon))
        };
        let measured = finite_difference(&|snapshot, delta| {
            snapshot.host_values[width + index] += delta;
        })?;
        assert!((analytic - measured).abs() < 3e-4, "{analytic} vs {measured}");

        if let Some(scales) = batch.attention_scales {
            for (channel, seeds) in scales.0.iter().enumerate() {
                let (column, &analytic) = seeds.iter().enumerate()
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
                assert!(analytic.abs() > 1e-4);
                let measured = finite_difference(&|snapshot, delta| {
                    snapshot.attention_scales.as_mut().unwrap().0[channel][column] += delta;
                })?;
                assert!((analytic - measured).abs() < 3e-4, "{channel}: {analytic} vs {measured}");
            }
        }

        for (index, &analytic) in batch.attention_relative_bias.iter().enumerate() {
            assert!(analytic.abs() > 1e-4);
            let measured = finite_difference(&|snapshot, delta| {
                snapshot.attention_relative_bias[index] += delta;
            })?;
            assert!((analytic - measured).abs() < 3e-4, "{index}: {analytic} vs {measured}");
        }

        let mut trained = TokenModel::from_checkpoint(&initial)?;
        let trained_report = trained.train_batch_with_attention_on_suffix(&[tokens.to_vec()], options, 1)?;
        assert_eq!(trained_report.loss, report.loss / 2.0);
        assert_eq!(trained_report.tokens, 2);
        assert_ne!(trained.embedding, token_model.embedding);
        if trainable {
            assert_ne!(trained.attention_scales, initial.attention_scales);
            assert_ne!(trained.attention_relative_bias, initial.attention_relative_bias);
            let mut custom = TokenModel::from_checkpoint(&initial)?;
            let sequences = [tokens.to_vec()];
            let rate = 2.0;
            assert!(custom.train_batch_with_attention_on_suffix_and_bias_rate(
                &sequences, options, 1, f32::INFINITY,
            ).is_err());
            assert_eq!(custom.attention_relative_bias, initial.attention_relative_bias);
            assert_eq!(
                custom.train_batch_with_attention_on_suffix_and_bias_rate(
                    &sequences, options, 1, rate,
                )?,
                trained_report,
            );
            assert_eq!(custom.host_values(), trained.host_values());
            assert_eq!(custom.attention_scales, trained.attention_scales);
            for ((&actual, &before), &gradient) in custom.attention_relative_bias.iter()
                .zip(&initial.attention_relative_bias).zip(&batch.attention_relative_bias)
            {
                let expected = before - rate * gradient / trained_report.tokens as f32;
                assert!((actual - expected).abs() < 1e-6);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod suffix_training_tests {
    use super::*;

    #[test]
    fn supervised_suffix_trains_through_prefix_without_adding_prefix_loss() -> TokenResult<()> {
        let config = TokenConfig { steps: 2, ..TokenConfig::default() };
        let mut token_model = TokenModel::new(6, config)?;
        token_model.use_continuous_backbone(ContinuousParams { memory: 0.5, ..ContinuousParams::default() })?;
        let initial = token_model.training_checkpoint()?;
        let tokens = [1, 2, 3, 4, 5];
        let count = token_model.execution().edges().rows();
        let mut batch = Batch::new(token_model.execution().edges().len(), token_model.host_parameters(), count);
        let mut report = SequenceReport { tokens: 0, loss: 0.0, spikes: 0 };
        let (model, execution) = token_model.sequence_parts();
        model.accumulate(execution, &tokens, &mut batch, &mut report, Backpropagation::SupervisedSuffix(2))?;

        assert_eq!(report.tokens, 2);
        assert_eq!(batch.updates, 8 * count as u64);
        let width = token_model.config().embedding_dim;
        assert!(batch.host.edge_weights()[width..2 * width].iter().any(|gradient| gradient.abs() > 1e-8));
        let mut reference = TokenModel::from_checkpoint(&initial)?;
        let mut loss = 0.0;
        for (i, pair) in tokens.windows(2).enumerate() {
            let prediction = reference.forward(pair[0])?;
            if i >= 2 {
                loss += cross_entropy(&prediction.logits, pair[1]);
            }
        }
        assert_eq!(report.loss, loss);
        let mut resumed = TokenModel::from_checkpoint(&initial)?;
        assert_eq!(
            resumed.train_batch_supervised_suffix(&[tokens.to_vec()], 2)?.loss,
            loss / 2.0,
        );
        assert!(resumed.train_batch_supervised_suffix(&[tokens.to_vec()], tokens.len()-1).is_err());
        Ok(())
    }
}
