//! Causal, fixed-size context for the Token readout.

mod keyed;
mod ordered;
pub use keyed::{KeyedAssociativeReadout, KeyedRecallAddresses, KeyedRole};
pub use ordered::{OrderedAssociativeReadout, OrderedRecallAddresses};

use crate::{
    SequenceReport, TokenModel, TokenResult, TokenStep, generation::argmax, model::cross_entropy,
};
use nerva::framework::mechanism::{
    AssociativeInput, AssociativeState, BlockAffine, BlockMean, CompressionError,
    GatedAssociativeInput, GatedAssociativeMemory, KeyValueRow, LinearAssociationProjection,
    LinearAssociativeMemory, Mechanism, MemoryState, MultiScaleMemory, OrderedAddressState,
};
use nerva::training::Sgd;

pub use nerva::framework::mechanism::AssociativeWriteRule;
use std::num::NonZeroUsize;

/// Fixed configuration for the diagonal state-space readout.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiScaleReadout {
    /// One retention in [0, 1] per context scale.
    pub retentions: Vec<f32>,
    /// Interpolation weight of the mean of the updated scales.
    pub mix: f32,
}

impl MultiScaleReadout {
    pub(crate) fn build(&self, width: usize) -> TokenResult<MultiScaleMemory> {
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("memory readout mix must be finite and in [0, 1]".into());
        }
        let width =
            NonZeroUsize::new(width).ok_or("memory readout requires a nonzero feature width")?;
        Ok(MultiScaleMemory::new(width, self.retentions.clone())?)
    }
}

/// Configuration for causal associative context over Token readout features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssociativeReadout {
    /// Multiplicative retention of the previous matrix, in [0, 1].
    pub retention: f32,
    /// Interpolation weight of the associative readout, in [0, 1].
    pub mix: f32,
    /// Framework rule that writes the normalized key and original value.
    pub write_rule: AssociativeWriteRule,
}

/// A trainable sigmoid of the current backbone features. Its parameters
/// determine the write strength without storing any session history.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct AssociativeWriteGate {
    pub weights: Vec<f32>,
    pub bias: f32,
}

impl AssociativeWriteGate {
    /// Returns the gate output for a feature row in the same order used by a session.
    pub fn write_strength(&self, features: &[f32]) -> TokenResult<f32> {
        self.validate(features.len())?;
        if features.iter().any(|value| !value.is_finite()) {
            return Err("write gate features must be finite".into());
        }
        Ok(self.strength(features))
    }

    pub(crate) fn validate(&self, width: usize) -> TokenResult<()> {
        if self.weights.len() != width
            || !self.bias.is_finite()
            || self.weights.iter().any(|value| !value.is_finite())
        {
            return Err(
                "write gate requires one finite coefficient per feature and a finite bias".into(),
            );
        }
        Ok(())
    }

    pub(crate) fn strength(&self, features: &[f32]) -> f32 {
        let score = f64::from(self.bias)
            + self
                .weights
                .iter()
                .zip(features)
                .map(|(&weight, &feature)| f64::from(weight) * f64::from(feature))
                .sum::<f64>();
        if score >= 0.0 {
            (1.0 / (1.0 + (-score).exp())) as f32
        } else {
            let exponent = score.exp();
            (exponent / (1.0 + exponent)) as f32
        }
    }
}

/// Causal associative readout with selective writes.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedAssociativeReadout {
    pub options: AssociativeReadout,
    pub key_projection: AssociativeKeyProjection,
    pub gate: AssociativeWriteGate,
}

/// How current backbone features address the same associative matrix for reads and writes.
#[derive(Clone, Debug, PartialEq)]
pub enum AssociativeAddresses {
    Block(AssociativeKeyProjection),
    /// With no query map, the trainable key map is shared by reads and writes.
    Linear {
        key: LinearAssociationProjection,
        query: Option<LinearAssociationProjection>,
    },
}

impl AssociativeAddresses {
    fn key_width(&self, width: NonZeroUsize) -> TokenResult<NonZeroUsize> {
        match self {
            Self::Block(projection) => Ok(NonZeroUsize::new(projection.encoded_width(width.get()))
                .expect("nonzero input width gives at least one key block")),
            Self::Linear { key, query } => {
                let shape = key.shape();
                if shape.input != width
                    || query.as_ref().is_some_and(|query| query.shape() != shape)
                {
                    return Err("associative address maps must share dimensions and match the feature width".into());
                }
                Ok(shape.output)
            }
        }
    }
}

/// A causal readout with optional independent queries and selective writes.
#[derive(Clone, Debug, PartialEq)]
pub struct AddressedAssociativeReadout {
    pub options: AssociativeReadout,
    pub addresses: AssociativeAddresses,
    pub gate: Option<AssociativeWriteGate>,
}

/// Independent learning rates for an addressed associative readout.
/// `None` freezes the corresponding parameters.
#[derive(Clone, Copy, Debug, Default)]
pub struct AssociativeTrainingRates {
    pub retention: Option<Sgd>,
    pub addresses: Option<Sgd>,
    pub gate: Option<Sgd>,
}

/// Projection applied to associative keys and queries before normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssociativeKeyProjection {
    BlockMean(NonZeroUsize),
    BlockAffine(NonZeroUsize),
}

impl From<NonZeroUsize> for AssociativeKeyProjection {
    fn from(block: NonZeroUsize) -> Self {
        Self::BlockMean(block)
    }
}

impl AssociativeKeyProjection {
    pub fn encoded_width(self, width: usize) -> usize {
        match self {
            Self::BlockMean(block) => width.div_ceil(block.get()),
            Self::BlockAffine(block) => BlockAffine(block).encoded_width(width),
        }
    }

    pub(crate) fn is_identity(self) -> bool {
        matches!(self, Self::BlockMean(block) | Self::BlockAffine(block) if block == NonZeroUsize::MIN)
    }

    pub(crate) fn backward(self, width: usize, seed: &[f32]) -> Result<Vec<f32>, CompressionError> {
        match self {
            Self::BlockMean(block) => BlockMean(block).backward(width, seed),
            Self::BlockAffine(block) => BlockAffine(block).backward(width, seed),
        }
    }
}

impl AssociativeReadout {
    pub(crate) fn build_with_addresses(
        self,
        width: usize,
        addresses: &AssociativeAddresses,
    ) -> TokenResult<LinearAssociativeMemory> {
        let width =
            NonZeroUsize::new(width).ok_or("memory readout requires a nonzero feature width")?;
        let key_width = addresses.key_width(width)?;
        self.build_with_key_width(width, key_width)
    }

    pub(crate) fn build_with_key_width(
        self,
        width: NonZeroUsize,
        key_width: NonZeroUsize,
    ) -> TokenResult<LinearAssociativeMemory> {
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("memory readout mix must be finite and in [0, 1]".into());
        }
        Ok(
            LinearAssociativeMemory::new(key_width, width, self.retention)?
                .with_write_rule(self.write_rule),
        )
    }
}

pub(crate) fn mix_features(features: &mut [f32], bank: &MemoryState, mix: f32, scales: usize) {
    let width = features.len();
    let mix = f64::from(mix);
    for (index, feature) in features.iter_mut().enumerate() {
        let context = bank
            .as_ref()
            .chunks_exact(width)
            .map(|row| f64::from(row[index]))
            .sum::<f64>()
            / scales as f64;
        *feature = ((1.0 - mix) * f64::from(*feature) + mix * context) as f32;
    }
}

pub(crate) struct ProjectedAssociation {
    pub(crate) input: GatedAssociativeInput,
    pub(crate) norm: f64,
    pub(crate) query_norm: Option<f64>,
}

impl ProjectedAssociation {
    pub(crate) fn replace_write_key(
        &mut self,
        key: &LinearAssociationProjection,
        source: &[f32],
    ) -> TokenResult<()> {
        if let Some(write) = &mut self.input.association.write {
            let (unit, norm) = unit_address(&key.forward(source)?);
            if self.query_norm.is_none() {
                self.query_norm = Some(self.norm);
            }
            write.key = unit;
            self.norm = norm;
        }
        Ok(())
    }
}

impl std::borrow::Borrow<GatedAssociativeInput> for ProjectedAssociation {
    fn borrow(&self) -> &GatedAssociativeInput {
        &self.input
    }
}

pub(crate) fn associative_input(
    features: &[f32],
    addresses: &AssociativeAddresses,
    write_enabled: bool,
) -> TokenResult<ProjectedAssociation> {
    if !write_enabled
        && let AssociativeAddresses::Linear {
            query: Some(query), ..
        } = addresses
    {
        // A read with its own address map need not compute a write address or value.
        let (query, norm) = unit_address(&query.forward(features)?);
        return Ok(ProjectedAssociation {
            input: GatedAssociativeInput {
                association: AssociativeInput { query, write: None },
                strength: None,
            },
            norm: 0.0,
            query_norm: Some(norm),
        });
    }
    let mean;
    let affine;
    let linear;
    let key_features = match addresses {
        AssociativeAddresses::Block(projection) if projection.is_identity() => features,
        AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(block)) => {
            (mean, ()) = BlockMean(*block).transition(features, &())?;
            mean.means()
        }
        AssociativeAddresses::Block(AssociativeKeyProjection::BlockAffine(block)) => {
            (affine, ()) = BlockAffine(*block).transition(features, &())?;
            affine.coefficients()
        }
        AssociativeAddresses::Linear { key, .. } => {
            linear = key.forward(features)?;
            &linear
        }
    };
    let (key, norm) = unit_address(key_features);
    let (query, query_norm) = match addresses {
        AssociativeAddresses::Linear {
            query: Some(query), ..
        } => {
            let (query, norm) = unit_address(&query.forward(features)?);
            (query, Some(norm))
        }
        _ => (key.clone(), None),
    };
    Ok(ProjectedAssociation {
        input: GatedAssociativeInput {
            association: AssociativeInput {
                query,
                write: write_enabled.then(|| KeyValueRow {
                    key,
                    value: features.to_vec(),
                }),
            },
            strength: None,
        },
        norm,
        query_norm,
    })
}

fn unit_address(features: &[f32]) -> (Vec<f32>, f64) {
    let norm = features
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    // Unit keys bound the overlap. A zero key applies only retention.
    let unit = if norm == 0.0 {
        features.to_vec()
    } else {
        features
            .iter()
            .map(|&x| (f64::from(x) / norm) as f32)
            .collect()
    };
    (unit, norm)
}

pub(crate) fn mix_associative_features(features: &mut [f32], context: &[f32], mix: f32) {
    let mix = f64::from(mix);
    for (feature, &context) in features.iter_mut().zip(context) {
        *feature = ((1.0 - mix) * f64::from(*feature) + mix * f64::from(context)) as f32;
    }
}

fn coordinate_association(
    capacity: NonZeroUsize,
    write: Option<usize>,
    query: Option<usize>,
    features: &[f32],
) -> ProjectedAssociation {
    let basis = |index| {
        let mut row = vec![0.0; capacity.get()];
        if let Some(index) = index {
            row[index] = 1.0;
        }
        row
    };
    ProjectedAssociation {
        input: GatedAssociativeInput {
            association: AssociativeInput {
                query: basis(query),
                write: write.map(|index| KeyValueRow {
                    key: basis(Some(index)),
                    value: features.to_vec(),
                }),
            },
            strength: None,
        },
        norm: 0.0,
        query_norm: None,
    }
}

enum MemoryContext {
    MultiScale(MultiScaleMemory, MemoryState),
    Associative {
        memory: GatedAssociativeMemory,
        state: AssociativeState,
        addressing: SessionAddressing,
    },
}

enum SessionAddressing {
    Projected {
        addresses: AssociativeAddresses,
        gate: Option<AssociativeWriteGate>,
        write_mask: Option<Box<[bool]>>,
    },
    Ordered {
        addresses: OrderedRecallAddresses,
        cursor: OrderedAddressState,
    },
    Keyed(KeyedRecallAddresses),
}

/// A causal Token session with a fixed-size context state. It borrows the
/// model exclusively, so its training configuration cannot change mid-run.
pub struct TokenMemorySession<'a> {
    model: &'a mut TokenModel,
    context: Option<MemoryContext>,
    mix: f32,
}

impl TokenModel {
    /// Resets the backbone and starts a fresh multiscale context.
    pub fn memory_session(
        &mut self,
        options: MultiScaleReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let memory = options.build(self.config().readout_width)?;
        let context = if options.mix == 0.0 {
            None
        } else {
            let state = memory.initial_state()?;
            Some(MemoryContext::MultiScale(memory, state))
        };
        self.reset_state()?;
        Ok(TokenMemorySession {
            model: self,
            context,
            mix: options.mix,
        })
    }

    /// Resets the backbone and starts a fresh associative context. Each
    /// token writes its current feature vector before reading by content.
    pub fn associative_memory_session(
        &mut self,
        options: AssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        self.projected_associative_memory_session(options, NonZeroUsize::MIN)
    }

    /// Starts an associative session using a block projection before key and
    /// query normalization. Value vectors keep their original width.
    pub fn projected_associative_memory_session(
        &mut self,
        options: AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
    ) -> TokenResult<TokenMemorySession<'_>> {
        self.start_associative_memory(
            options,
            AssociativeAddresses::Block(key_projection.into()),
            None,
            None,
        )
    }

    /// Starts a fresh session with fixed write-gate parameters.
    pub fn gated_associative_memory_session(
        &mut self,
        readout: GatedAssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        self.start_associative_memory(
            readout.options,
            AssociativeAddresses::Block(readout.key_projection),
            Some(readout.gate),
            None,
        )
    }

    /// Starts a fresh session with fixed address maps and optional write gate.
    pub fn addressed_associative_memory_session(
        &mut self,
        readout: AddressedAssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        self.start_associative_memory(readout.options, readout.addresses, readout.gate, None)
    }

    /// Starts an addressed session with one write-enable bit per vocabulary token.
    /// Disabled tokens still query the matrix and advance the backbone.
    pub fn masked_associative_memory_session(
        &mut self,
        readout: AddressedAssociativeReadout,
        write_mask: &[bool],
    ) -> TokenResult<TokenMemorySession<'_>> {
        self.validate_associative_write_mask(write_mask)?;
        self.start_associative_memory(
            readout.options,
            readout.addresses,
            readout.gate,
            Some(write_mask.into()),
        )
    }

    /// Begin an isolated association session with finite, ordered write and read addresses.
    pub fn ordered_associative_memory_session(
        &mut self,
        readout: OrderedAssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        readout.addresses.validate(self.vocab_size())?;
        let width = NonZeroUsize::new(self.config().readout_width)
            .ok_or("memory readout requires a nonzero feature width")?;
        let memory = GatedAssociativeMemory(
            readout
                .options
                .build_with_key_width(width, readout.addresses.order.capacity)?,
        );
        self.start_associative_session(
            memory,
            readout.options.mix,
            SessionAddressing::Ordered {
                addresses: readout.addresses,
                cursor: OrderedAddressState::default(),
            },
        )
    }

    /// Begin an isolated session whose vocabulary roles address the context directly.
    pub fn keyed_associative_memory_session(
        &mut self,
        readout: KeyedAssociativeReadout,
    ) -> TokenResult<TokenMemorySession<'_>> {
        readout.addresses.validate(self.vocab_size())?;
        let width = NonZeroUsize::new(self.config().readout_width)
            .ok_or("memory readout requires a nonzero feature width")?;
        let memory = GatedAssociativeMemory(
            readout.options.build_with_key_width(width, readout.addresses.capacity)?,
        );
        self.start_associative_session(memory, readout.options.mix, SessionAddressing::Keyed(readout.addresses))
    }

    pub(crate) fn validate_associative_write_mask(&self, write_mask: &[bool]) -> TokenResult<()> {
        if write_mask.len() != self.vocab_size() {
            return Err("associative write mask requires one flag per vocabulary token".into());
        }
        Ok(())
    }

    fn start_associative_memory(
        &mut self,
        options: AssociativeReadout,
        addresses: AssociativeAddresses,
        gate: Option<AssociativeWriteGate>,
        write_mask: Option<Box<[bool]>>,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let width = self.config().readout_width;
        if let Some(gate) = &gate {
            gate.validate(width)?;
        }
        let memory = GatedAssociativeMemory(options.build_with_addresses(width, &addresses)?);
        self.start_associative_session(
            memory,
            options.mix,
            SessionAddressing::Projected {
                addresses,
                gate,
                write_mask,
            },
        )
    }

    fn start_associative_session(
        &mut self,
        memory: GatedAssociativeMemory,
        mix: f32,
        addressing: SessionAddressing,
    ) -> TokenResult<TokenMemorySession<'_>> {
        let context = if mix == 0.0 {
            None
        } else {
            let state = memory.initial_state()?;
            Some(MemoryContext::Associative {
                memory,
                state,
                addressing,
            })
        };
        self.reset_state()?;
        Ok(TokenMemorySession {
            model: self,
            context,
            mix,
        })
    }

    /// Mean next-token loss using a fresh memory and backbone for this sequence.
    pub fn evaluate_with_memory(
        &mut self,
        tokens: &[usize],
        options: MultiScaleReadout,
    ) -> TokenResult<SequenceReport> {
        Ok(self.evaluate_memory_suffix(tokens, options, 0)?.0)
    }

    /// Score the specified suffix after warming up the backbone and context.
    /// Returns the loss report and the number of correct greedy predictions.
    pub fn evaluate_memory_suffix(
        &mut self,
        tokens: &[usize],
        options: MultiScaleReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.memory_session(options)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    /// Score a target suffix using fresh associative and backbone state.
    pub fn evaluate_associative_memory_suffix(
        &mut self,
        tokens: &[usize],
        options: AssociativeReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.associative_memory_session(options)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    /// Score a target suffix using projected keys and a fresh session.
    pub fn evaluate_projected_associative_memory_suffix(
        &mut self,
        tokens: &[usize],
        options: AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.projected_associative_memory_session(options, key_projection)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    /// Scores a suffix with fresh state and a fixed gated readout.
    pub fn evaluate_gated_associative_memory_suffix(
        &mut self,
        tokens: &[usize],
        readout: GatedAssociativeReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.gated_associative_memory_session(readout)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    /// Scores a suffix with fresh state and frozen address maps.
    pub fn evaluate_addressed_associative_memory_suffix(
        &mut self,
        tokens: &[usize],
        readout: AddressedAssociativeReadout,
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.addressed_associative_memory_session(readout)?
            .score_suffix(tokens, first_supervised_prediction)
    }

    pub(crate) fn validate_prediction_suffix(
        &self,
        tokens: &[usize],
        first_supervised_prediction: usize,
    ) -> TokenResult<()> {
        if tokens.len() < 2 {
            return Err("a sequence needs at least two tokens".into());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.vocab_size()) {
            return Err(format!("token {token} is outside the vocabulary").into());
        }
        if first_supervised_prediction >= tokens.len() - 1 {
            return Err("the sequence must contain a supervised prediction".into());
        }
        Ok(())
    }
}

impl TokenMemorySession<'_> {
    /// Score the final target with the sole written key as the query.
    /// This diagnostic requires a projected session with a vocabulary write mask.
    pub fn score_single_write_with_aligned_query(
        &mut self,
        tokens: &[usize],
    ) -> TokenResult<(SequenceReport, usize)> {
        let history = tokens.len().checked_sub(2).ok_or("aligned query needs a prediction")?;
        self.model.validate_prediction_suffix(tokens, history)?;
        let Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { write_mask: Some(mask), .. }, ..
        }) = &self.context else {
            return Err("aligned query requires a projected associative write mask".into());
        };
        let mut writes = tokens[..history].iter().enumerate().filter(|&(_, &token)| mask[token]);
        let (position, _) = writes.next().ok_or("aligned query needs one prior write")?;
        if writes.next().is_some() || mask[tokens[history]] {
            return Err("aligned query requires exactly one prior write and a read-only query".into());
        }
        let mut features = Vec::new();
        for (index, &token) in tokens[..history].iter().enumerate() {
            self.forward_with_write_features(token, None, (index == position).then_some(&mut features), false)?;
        }
        let Some(MemoryContext::Associative {
            memory, state, addressing: SessionAddressing::Projected { addresses, .. },
        }) = &mut self.context else {
            unreachable!("advancing tokens preserves the session layout");
        };
        let write = associative_input(&features, addresses, true)?
            .input.association.write.ok_or("aligned query could not reconstruct the write key")?;
        let read = GatedAssociativeInput {
            association: AssociativeInput { query: write.key, write: None },
            strength: None,
        };
        score_prediction_suffix(&tokens[history..], 0, |token, _| {
            let mut step = self.model.advance_readout_features(token)?;
            let (context, _) = memory.transition(&read, state)?;
            mix_associative_features(&mut step.features, &context, self.mix);
            Ok((self.model.project_readout_features(&step.features)?, step.spikes))
        })
    }

    /// Advance a gated projected associative session without reading or scoring.
    /// Returns the strength of the write performed at this token.
    pub fn advance_gated_associative_write(&mut self, token: usize) -> TokenResult<f32> {
        Ok(self.probe_gated_associative_write(token, false)?.0)
    }

    /// Advance without reading and return the write strength and projected key.
    /// A masked token returns zero strength and no key.
    pub fn advance_gated_associative_write_with_key(
        &mut self,
        token: usize,
    ) -> TokenResult<(f32, Option<Vec<f32>>)> {
        self.probe_gated_associative_write(token, true)
    }

    fn probe_gated_associative_write(
        &mut self,
        token: usize,
        include_key: bool,
    ) -> TokenResult<(f32, Option<Vec<f32>>)> {
        if !matches!(&self.context, Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { gate: Some(_), .. }, ..
        })) {
            return Err("write-only probing requires a gated associative session".into());
        }
        let step = self.forward_with_write_features(token, None, None, false)?;
        let Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { gate: Some(gate), write_mask, addresses }, ..
        }) = &self.context else {
            unreachable!("advancing a token preserves the session layout");
        };
        if write_mask.as_ref().is_some_and(|mask| !mask[token]) {
            return Ok((0.0, None));
        }

        let key = if include_key {
            associative_input(&step.features, addresses, true)?
                .input.association.write.map(|write| write.key)
        } else {
            None
        };
        Ok((gate.strength(&step.features), key))
    }

    /// Euclidean norm of the current associative matrix, when the session uses one.
    pub fn associative_state_l2_norm(&self) -> Option<f64> {
        let Some(MemoryContext::Associative { state, .. }) = &self.context else {
            return None;
        };
        Some(state.as_ref().iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt())
    }

    /// Score a prediction suffix from this session's current state.
    pub fn score_suffix(
        &mut self,
        tokens: &[usize],
        first_supervised_prediction: usize,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.model
            .validate_prediction_suffix(tokens, first_supervised_prediction)?;
        let skip_prefix_reads = matches!(&self.context, Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { .. }, ..
        }));
        score_prediction_suffix(tokens, first_supervised_prediction, |token, scored| {
            let step = self.forward_with_write_features(token, None, None, scored || !skip_prefix_reads)?;
            Ok((step.logits, step.spikes))
        })
    }

    /// Score a single final target with a position mask for preceding writes.
    /// The final query reads the state before any write at its own position.
    pub fn score_masked_writes_then_read(
        &mut self,
        tokens: &[usize],
        writes: &[bool],
    ) -> TokenResult<(SequenceReport, usize)> {
        let history = tokens.len().checked_sub(2).ok_or("masked recall needs a target")?;
        self.model.validate_prediction_suffix(tokens, history)?;
        if writes.len() != history {
            return Err("write mask must cover the prefix before the final query".into());
        }
        let Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { write_mask: Some(_), .. }, ..
        }) = &self.context else {
            return Err("masked recall requires a vocabulary-masked projected session".into());
        };
        let mut position = 0;
        score_prediction_suffix(tokens, history, |token, scored| {
            let Some(MemoryContext::Associative {
                addressing: SessionAddressing::Projected { write_mask: Some(mask), .. }, ..
            }) = &mut self.context else {
                unreachable!("advancing tokens preserves the session layout");
            };
            let old = mask[token];
            mask[token] = old && !scored && writes[position];
            let result = self.forward_with_write_features(token, None, None, scored);
            let Some(MemoryContext::Associative {
                addressing: SessionAddressing::Projected { write_mask: Some(mask), .. }, ..
            }) = &mut self.context else {
                unreachable!("advancing tokens preserves the session layout");
            };
            mask[token] = old;
            position += 1;
            let step = result?;
            Ok((step.logits, step.spikes))
        })
    }

    /// Score a suffix while selected writes use the preceding token's
    /// unmixed backbone features for the write key. Queries, stored values,
    /// and all other writes keep their ordinary inputs.
    pub fn score_suffix_with_previous_write_features(
        &mut self,
        tokens: &[usize],
        first_supervised_prediction: usize,
        use_previous: &[bool],
    ) -> TokenResult<(SequenceReport, usize)> {
        self.model.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        if use_previous.len() != tokens.len() - 1 || use_previous[0] {
            return Err("select write positions after the first token and before the final target".into());
        }
        let Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { addresses: AssociativeAddresses::Linear { .. }, .. },
            ..
        }) = &self.context else {
            return Err("previous-token write features require a linear associative address map".into());
        };
        let mut previous = Vec::new();
        let mut current = Vec::new();
        let mut positions = use_previous.iter().copied();
        score_prediction_suffix(tokens, first_supervised_prediction, |token, scored| {
            let source = positions.next().expect("one flag per input").then_some(previous.as_slice());
            let step = self.forward_with_write_features(token, source, Some(&mut current), scored)?;
            std::mem::swap(&mut previous, &mut current);
            Ok((step.logits, step.spikes))
        })
    }

    /// Advance the current session over a prompt and generate a bounded continuation.
    pub fn greedy(&mut self, prompt: &[usize], count: usize) -> TokenResult<Vec<usize>> {
        crate::generation::greedy_from_logits(prompt, count, |token| {
            Ok(self.forward(token)?.logits)
        })
    }

    /// Generate at most `count` tokens and stop upon emitting the stop token.
    /// The returned tokens and the session both include that token.
    pub fn greedy_until(
        &mut self,
        prompt: &[usize],
        count: usize,
        stop: usize,
    ) -> TokenResult<Vec<usize>> {
        if stop >= self.model.vocab_size() {
            return Err("stop token must belong to the vocabulary".into());
        }
        crate::generation::greedy_from_logits_until(prompt, count, Some(stop), |token| {
            Ok(self.forward(token)?.logits)
        })
    }

    /// Generate one bounded continuation with a temporary context mixture.
    /// The original mixture is restored even if the request fails.
    pub fn greedy_until_with_context_mix(
        &mut self,
        prompt: &[usize],
        count: usize,
        stop: usize,
        mix: f32,
    ) -> TokenResult<Vec<usize>> {
        if !(0.0..=1.0).contains(&mix) {
            return Err("memory readout mix must be finite and in [0, 1]".into());
        }
        let previous = std::mem::replace(&mut self.mix, mix);
        let result = self.greedy_until(prompt, count, stop);
        self.mix = previous;
        result
    }

    /// Process one token, then interpolate its features with the updated
    /// context and pass them through the existing vocabulary projection.
    pub fn forward(&mut self, token: usize) -> TokenResult<TokenStep> {
        self.forward_with_write_features(token, None, None, true)
    }

    fn forward_with_write_features(
        &mut self,
        token: usize,
        source: Option<&[f32]>,
        saved: Option<&mut Vec<f32>>,
        score: bool,
    ) -> TokenResult<TokenStep> {
        let mut step = if score {
            self.model.forward(token)?
        } else {
            self.model.advance_readout_features(token)?
        };
        if let Some(saved) = saved {
            saved.clone_from(&step.features);
        }
        match &mut self.context {
            None => return Ok(step),
            Some(MemoryContext::MultiScale(memory, state)) => {
                let (output, next) = memory.transition(&step.features, state)?;
                mix_features(
                    &mut step.features,
                    &output,
                    self.mix,
                    memory.retentions().len(),
                );
                step.logits = self.model.project_readout_features(&step.features)?;
                *state = next;
            }
            Some(MemoryContext::Associative {
                memory,
                state,
                addressing,
            }) => {
                let (projection, next_cursor) = match addressing {
                    SessionAddressing::Projected {
                        addresses,
                        gate,
                        write_mask,
                    } => {
                        let write_enabled = write_mask.as_ref().is_none_or(|mask| mask[token]);
                        let mut projection =
                            associative_input(&step.features, addresses, write_enabled)?;
                        if let (Some(source), AssociativeAddresses::Linear { key, .. }) = (source, addresses) {
                            projection.replace_write_key(key, source)?;
                        }
                        if write_enabled {
                            projection.input.strength =
                                gate.as_ref().map(|gate| gate.strength(&step.features));
                        }
                        (projection, None)
                    }
                    SessionAddressing::Ordered { addresses, cursor } => {
                        let (projection, next) = addresses.input(token, &step.features, cursor);
                        (projection, Some(next))
                    }
                    SessionAddressing::Keyed(addresses) => (addresses.input(token, &step.features), None),
                };
                if !score {
                    // Projected sessions have no address cursor. Only the
                    // backbone and write state can affect subsequent tokens.
                    *state = memory.advance_without_read(&projection.input, state)?;
                    return Ok(step);
                }
                let (context, next) = memory.transition(&projection.input, state)?;
                if matches!(addressing, SessionAddressing::Projected { .. })
                    || projection.input.association.query.contains(&1.0)
                {
                    mix_associative_features(&mut step.features, &context, self.mix);
                    step.logits = self.model.project_readout_features(&step.features)?;
                }
                *state = next;
                if let (SessionAddressing::Ordered { cursor, .. }, Some(next)) =
                    (addressing, next_cursor)
                {
                    *cursor = next;
                }
            }
        }
        Ok(step)
    }

    /// Reinitialize the recurrent backbone while preserving the explicit context.
    pub fn reset_backbone(&mut self) -> TokenResult<()> {
        self.model.reset_state()
    }

    /// Return the backbone and context to their initial dynamical values.
    pub fn reset(&mut self) -> TokenResult<()> {
        self.reset_backbone()?;
        match &mut self.context {
            Some(MemoryContext::MultiScale(memory, state)) => *state = memory.initial_state()?,
            Some(MemoryContext::Associative {
                memory,
                state,
                addressing,
            }) => {
                *state = memory.initial_state()?;
                if let SessionAddressing::Ordered { cursor, .. } = addressing {
                    *cursor = OrderedAddressState::default();
                }
            }
            None => {}
        }
        Ok(())
    }

    /// Borrow the value-major keyed association matrix for diagnostics.
    /// Other session types have no keyed matrix.
    pub fn keyed_context_values(&self) -> Option<&[f32]> {
        match &self.context {
            Some(MemoryContext::Associative {
                state,
                addressing: SessionAddressing::Keyed(_),
                ..
            }) => Some(state.as_ref()),
            _ => None,
        }
    }

    /// Scalar values in the session's context, independent of sequence length.
    pub fn stored_values(&self) -> usize {
        match &self.context {
            Some(MemoryContext::MultiScale(_, state)) => state.as_ref().len(),
            Some(MemoryContext::Associative { state, .. }) => state.as_ref().len(),
            None => 0,
        }
    }
}

/// Scores a validated sequence, warming up the prefix with the same forward path.
pub(crate) fn score_prediction_suffix(
    tokens: &[usize],
    first_supervised_prediction: usize,
    mut forward: impl FnMut(usize, bool) -> TokenResult<(Vec<f32>, usize)>,
) -> TokenResult<(SequenceReport, usize)> {
    let mut loss = 0.0;
    let mut spikes = 0;
    let mut correct = 0;
    for (index, pair) in tokens.windows(2).enumerate() {
        let scored = index >= first_supervised_prediction;
        let (logits, step_spikes) = forward(pair[0], scored)?;
        spikes += step_spikes;
        if scored {
            loss += cross_entropy(&logits, pair[1]);
            correct += usize::from(argmax(&logits) == pair[1]);
        }
    }
    let predictions = tokens.len() - 1 - first_supervised_prediction;
    Ok((
        SequenceReport {
            tokens: predictions,
            loss: loss / predictions as f32,
            spikes,
        },
        correct,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::framework::mechanism::AssociationProjectionShape;

    #[test]
    fn aligned_query_requires_one_prior_write() -> TokenResult<()> {
        let mut model = TokenModel::new(5, crate::TokenConfig::default())?;
        let readout = AddressedAssociativeReadout {
            options: AssociativeReadout {
                mix: 0.5,
                retention: 0.995,
                write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            addresses: AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN)),
            gate: None,
        };
        let mut session = model.masked_associative_memory_session(
            readout, &[false, true, false, false, false],
        )?;
        assert!(session.score_single_write_with_aligned_query(&[1, 1, 2, 1]).is_err());
        assert!(session.score_single_write_with_aligned_query(&[2, 1, 1]).is_err());
        assert_eq!(session.associative_state_l2_norm(), Some(0.0));
        let (report, _) = session.score_single_write_with_aligned_query(&[1, 2, 3, 1])?;
        assert_eq!(report.tokens, 1);
        assert!(report.loss.is_finite());
        assert!(session.associative_state_l2_norm().unwrap() > 0.0);
        Ok(())
    }

    #[test]
    fn recall_write_mask_distinguishes_repeated_tokens_by_position() -> TokenResult<()> {
        let mut model = TokenModel::new(5, crate::TokenConfig::default())?;
        let readout = AddressedAssociativeReadout {
            options: AssociativeReadout {
                mix: 0.5,
                retention: 0.995,
                write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            addresses: AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN)),
            gate: None,
        };
        let mut session = model.masked_associative_memory_session(readout, &[true; 5])?;
        let tokens = [1, 1, 1, 2];
        assert!(session.score_masked_writes_then_read(&tokens, &[false]).is_err());
        session.score_masked_writes_then_read(&tokens, &[false, false])?;
        assert_eq!(session.associative_state_l2_norm(), Some(0.0));

        session.reset()?;
        session.score_masked_writes_then_read(&tokens, &[false, true])?;
        assert!(session.associative_state_l2_norm().unwrap() > 0.0);
        let Some(MemoryContext::Associative {
            addressing: SessionAddressing::Projected { write_mask: Some(mask), .. }, ..
        }) = &session.context else {
            panic!("expected the original vocabulary mask");
        };
        assert_eq!(&mask[..], &[true; 5]);
        Ok(())
    }

    #[test]
    fn write_only_probe_preserves_gated_context_and_following_logits() -> TokenResult<()> {
        let mut model = TokenModel::new(5, crate::TokenConfig::default())?;
        let readout = GatedAssociativeReadout {
            options: AssociativeReadout {
                mix: 0.5,
                retention: 0.995,
                write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            key_projection: AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN),
            gate: AssociativeWriteGate {
                weights: vec![0.0; model.config().readout_width],
                bias: 0.0,
            },
        };
        let (expected_norm, expected_logits) = {
            let mut session = model.gated_associative_memory_session(readout.clone())?;
            for token in [1, 2, 3] {
                session.forward(token)?;
            }
            (session.associative_state_l2_norm(), session.forward(4)?.logits)
        };
        let width = model.config().readout_width;
        let mut session = model.gated_associative_memory_session(readout)?;
        for token in [1, 2, 3] {
            let (strength, key) = session.advance_gated_associative_write_with_key(token)?;
            assert_eq!(strength, 0.5);
            let key = key.expect("each token writes a key");
            assert_eq!(key.len(), width);
            assert!(key.iter().all(|value| value.is_finite()));
        }
        assert_eq!(session.associative_state_l2_norm(), expected_norm);
        assert_eq!(session.forward(4)?.logits, expected_logits);
        Ok(())
    }

    #[test]
    fn keyed_context_snapshot_survives_hold_tokens_and_resets() -> TokenResult<()> {
        let size = crate::ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 2,
            context_length: 16,
            vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 7)?.into_model();
        let options = AssociativeReadout {
            mix: 0.75,
            retention: 1.0,
            write_rule: AssociativeWriteRule::Delta,
        };
        let mut session = model.keyed_associative_memory_session(KeyedAssociativeReadout {
            options,
            addresses: KeyedRecallAddresses {
                capacity: NonZeroUsize::MIN,
                roles: vec![KeyedRole::Write(0), KeyedRole::Read(0), KeyedRole::Hold, KeyedRole::Hold],
            },
        })?;
        let initial = session.keyed_context_values().unwrap().to_vec();
        session.forward(0)?;
        let written = session.keyed_context_values().unwrap().to_vec();
        assert_ne!(written, initial);
        for token in [2, 3, 2, 1] {
            session.forward(token)?;
            assert_eq!(session.keyed_context_values(), Some(written.as_slice()));
        }
        let original_mix = session.mix;
        session.greedy_until_with_context_mix(&[1], 0, 3, 1.0)?;
        assert_eq!(session.mix, original_mix);
        assert!(session.greedy_until_with_context_mix(&[1], 0, 4, 1.0).is_err());
        assert_eq!(session.mix, original_mix);
        assert!(session.greedy_until_with_context_mix(&[1], 0, 3, f32::NAN).is_err());
        session.reset_backbone()?;
        assert_eq!(session.keyed_context_values(), Some(written.as_slice()));
        session.reset()?;
        assert_eq!(session.keyed_context_values(), Some(initial.as_slice()));
        drop(session);
        assert!(model.associative_memory_session(options)?.keyed_context_values().is_none());
        Ok(())
    }

    #[test]
    fn previous_write_feature_probe_preserves_unselected_predictions() -> TokenResult<()> {
        let mut model = TokenModel::new(5, crate::TokenConfig::default())?;
        let width = NonZeroUsize::new(model.config().readout_width).unwrap();
        let shape = AssociationProjectionShape { input: width, output: width };
        let key = LinearAssociationProjection::new(shape, (0..shape.coefficient_count()?)
            .map(|index| f32::from(index / width == index % width)).collect())?;
        let readout = AddressedAssociativeReadout {
            options: AssociativeReadout {
                retention: 0.995, mix: 0.5, write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            addresses: AssociativeAddresses::Linear { key, query: None },
            gate: None,
        };
        let tokens = [0, 1, 3, 4, 2];
        let normal = model.addressed_associative_memory_session(readout.clone())?
            .score_suffix(&tokens, 1)?;
        let mut probe = model.addressed_associative_memory_session(readout)?;
        let unchanged = probe.score_suffix_with_previous_write_features(&tokens, 1, &[false; 4])?;
        assert_eq!(normal, unchanged);
        assert!(probe.score_suffix_with_previous_write_features(&tokens, 1, &[true; 4]).is_err());
        let select = [false, true, false, false];
        probe.reset()?;
        let optimized = probe.score_suffix_with_previous_write_features(&tokens, 3, &select)?;
        let continuation = probe.forward(3)?;
        probe.reset()?;
        let mut previous = Vec::new();
        let mut current = Vec::new();
        let mut positions = select.into_iter();
        let reference = score_prediction_suffix(&tokens, 3, |token, _| {
            let source = positions.next().unwrap().then_some(previous.as_slice());
            let step = probe.forward_with_write_features(token, source, Some(&mut current), true)?;
            std::mem::swap(&mut previous, &mut current);
            Ok((step.logits, step.spikes))
        })?;
        assert_eq!(optimized, reference);
        assert_eq!(probe.forward(3)?, continuation);
        Ok(())
    }

    #[test]
    fn read_only_token_uses_no_write_projection_and_retains_the_same_matrix() -> TokenResult<()> {
        let width = NonZeroUsize::MIN;
        let shape = AssociationProjectionShape {
            input: width,
            output: width,
        };
        let addresses = AssociativeAddresses::Linear {
            key: LinearAssociationProjection::new(shape, vec![f32::MAX])?,
            query: Some(LinearAssociationProjection::new(shape, vec![0.5])?),
        };
        // A permitted write would overflow its key projection. The read-only path projects only the query.
        assert!(associative_input(&[2.0], &addresses, true).is_err());
        let read = associative_input(&[2.0], &addresses, false)?;
        assert!(read.input.association.write.is_none());
        assert_eq!(read.input.association.query, [1.0]);

        let memory = GatedAssociativeMemory(LinearAssociativeMemory::new(width, width, 0.5)?);
        let write = GatedAssociativeInput {
            association: AssociativeInput {
                query: vec![1.0],
                write: Some(KeyValueRow {
                    key: vec![1.0],
                    value: vec![3.0],
                }),
            },
            strength: None,
        };
        let (_, before) = memory.transition(&write, &memory.initial_state()?)?;
        let (output, after) = memory.transition(&read.input, &before)?;
        assert_eq!(output, [3.0]);
        assert!(std::ptr::eq(
            before.as_ref().as_ptr(),
            after.as_ref().as_ptr()
        ));
        Ok(())
    }
}
