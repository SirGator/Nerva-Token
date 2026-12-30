//! NERVA Token — autoregressive generation with fixed input and output ports.
//!
//! [`NeuralTokenModel`] uses the NERVA graph for recurrent activity,
//! short-term synaptic state, structural development and direct output.
//! Each token stimulates one input neuron; one output neuron per token
//! supplies the logits up to a shared positive temperature.
//! [`NeuralTokenInference`] keeps long-term parameters fixed while a
//! [`NeuralTokenSession`] advances the same trajectory on each token.
//!
//! The earlier [`TokenModel`] embedding and readout experiments remain
//! available for controlled comparisons.

#[cfg(feature = "checkpoint")]
mod archive;
mod attention;
mod generation;
mod memory;
mod model;
mod rng;
mod scaling;
mod tokenizer;

#[cfg(feature = "checkpoint")]
pub use archive::{export_declarative_model, export_declarative_model_with_quantized_synapses, load_declarative_model, export_model, export_model_with_quantized_synapses, load_exported_model, load_exported_model_with_expanded_synapses, load_training_file, save_training_file};
#[cfg(feature = "checkpoint")]
pub use archive::{load_declarative_training_file, save_declarative_training_file};
pub use attention::{AttentionReadout, DiscardedMassBudget, TokenAttentionSession};
pub use generation::{
    SamplingOptions, sample_space_boundary, sample_with_options,
    greedy, greedy_with_associative_memory, greedy_with_attention, greedy_with_mass_attention,
    greedy_with_memory, greedy_with_projected_associative_memory, greedy_with_top_k_attention, sample,
};
pub use model::{ActivityTrace, EventPoint, EventStream, EventTrace, ForecastMode, GraphOutput, NeuralBatchConfig, NeuralTokenCheckpoint, NeuralTokenConfig, NeuralTokenInference, NeuralTokenModel, NeuralTokenPoint, NeuralTokenSensitivity, NeuralTokenSession, OutputHomeostasis, RegionalContacts, ResponseContrast, ResponsePairLoss, SharedInput, StimulusTiming};
pub use memory::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection, AssociativeReadout,
    AssociativeTrainingRates, AssociativeWriteGate, AssociativeWriteRule, GatedAssociativeReadout,
    KeyedAssociativeReadout, KeyedRecallAddresses, KeyedRole, MultiScaleReadout,
    OrderedAssociativeReadout, OrderedRecallAddresses, TokenMemorySession,
};
pub use model::{CheckpointedTrainingProfile, DeclarativeReadout, DeclarativeSequenceProfile, GenerationSessionCommand, GreedySessionCommand, PackedGenerationProfile, QuantizationReport, ReadoutNormalization, RmsGateTraining, SequenceReport, SizedTokenModel, SlowRetentionGroup, TokenConfig, TokenModel, TokenStep, TokenTrainingCheckpoint, WindowAttentionSelection};
pub use nerva::runtime::iterative::{
    SynapticReadGate, SynapticWriteGate, TransmissionDynamics, WriteDamping,
};
pub use rng::SplitMix64;
pub use model::{RecallCondition, RecallProbe, RecallScores};
pub use scaling::{BackboneCost, Measurement, ModelSize};
pub use tokenizer::{DialogTokenizer, Tokenizer};

/// Result type of the token model.
pub type TokenResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Routing work observed on one deterministic inference workload.
#[derive(Clone, Copy, Debug)]
pub struct RoutingBudgetReport {
    pub targets: usize,
    pub loss: f64,
    pub elapsed: std::time::Duration,
    pub steps: u64,
    pub aggregated_edges: u64,
}
