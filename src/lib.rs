//! NERVA Token — a small trainable autoregressive language model.
//!
//! The model keeps every language-specific part on this side and reuses the
//! framework for everything neuronal: the graph comes from
//! [`nerva::framework::layered`], the dynamics from
//! [`nerva::runtime::iterative::IterativeExecution`], and the gradients from
//! [`nerva::training::StraightThroughBackward`].
//!
//! One token is processed as follows:
//!
//! 1. The embedding row of the token drives the input layer as external
//!    amplitude for every internal step.
//! 2. The cyclic backbone runs a fixed number of steps and keeps its state, so
//!    the next token starts from the previous token's membrane potentials.
//! 3. The readout neurons' membrane deviation becomes the feature vector of a
//!    linear head that predicts the next token.
//!
//! Documented limits of this first version are listed in `README.md`.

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
pub use model::{ActivityTrace, EventStream, EventTrace, ForecastMode, GraphOutput, NeuralTokenCheckpoint, NeuralTokenConfig, NeuralTokenModel, NeuralTokenSession, OutputHomeostasis, RegionalContacts};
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
pub use tokenizer::Tokenizer;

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
