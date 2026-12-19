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

mod generation;
mod model;
mod rng;
mod scaling;
mod tokenizer;

pub use generation::{greedy, sample};
pub use model::{SequenceReport, TokenConfig, TokenModel, TokenStep};
pub use rng::SplitMix64;
pub use scaling::Measurement;
pub use tokenizer::Tokenizer;

/// Result type of the token model.
pub type TokenResult<T> = Result<T, Box<dyn std::error::Error>>;
