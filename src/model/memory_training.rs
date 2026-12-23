use super::*;
use crate::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection,
    AssociativeReadout, AssociativeTrainingRates, AssociativeWriteGate, GatedAssociativeReadout,
    KeyedAssociativeReadout, KeyedRecallAddresses, MultiScaleReadout, OrderedAssociativeReadout,
    OrderedRecallAddresses,
    memory::{ProjectedAssociation, associative_input, mix_associative_features, mix_features},
};
use nerva::framework::mechanism::{
    AssociativeGradients, AssociativeReadOrder, CompressionError, ExecutionMode, GatedAssociativeMemory,
    LinearAssociationProjection, Mechanism, MultiScaleGradients, MultiScaleMemory,
    OrderedAddressState, RecurrentTape,
};
use std::borrow::Cow;

enum AddressTraining<'a> {
    Block(AssociativeKeyProjection, AssociativeReadOrder),
    Addressed(&'a mut AssociativeAddresses, Option<Sgd>, AssociativeReadOrder),
    Ordered(&'a OrderedRecallAddresses),
    Keyed(&'a KeyedRecallAddresses),
}

enum TrainingAddresses<'a> {
    Projected(Cow<'a, AssociativeAddresses>),
    Ordered(&'a OrderedRecallAddresses),
    Keyed(&'a KeyedRecallAddresses),
}

impl TrainingAddresses<'_> {
    fn projected(&self) -> Option<&AssociativeAddresses> {
        match self {
            Self::Projected(addresses) => Some(addresses.as_ref()),
            Self::Ordered(_) | Self::Keyed(_) => None,
        }
    }
}

impl AddressTraining<'_> {
    fn addresses(&self) -> (TrainingAddresses<'_>, Option<Sgd>) {
        match self {
            Self::Block(projection, _) => (
                TrainingAddresses::Projected(Cow::Owned(AssociativeAddresses::Block(*projection))),
                None,
            ),
            Self::Addressed(addresses, rate, _) => (
                TrainingAddresses::Projected(Cow::Borrowed(addresses)),
                *rate,
            ),
            Self::Ordered(addresses) => (TrainingAddresses::Ordered(addresses), None),
            Self::Keyed(addresses) => (TrainingAddresses::Keyed(addresses), None),
        }
    }
}

enum MemoryReadout<'a> {
    MultiScale(&'a mut MultiScaleReadout),
    Associative(
        &'a mut AssociativeReadout,
        AddressTraining<'a>,
        Option<(&'a mut AssociativeWriteGate, Option<Sgd>)>,
    ),
}

enum TrainingMemory {
    MultiScale(MultiScaleMemory),
    Associative(GatedAssociativeMemory),
}

enum TrainingTape<'a> {
    MultiScale(RecurrentTape<'a, MultiScaleMemory, &'a [f32]>),
    Associative(
        &'a [ProjectedAssociation],
        RecurrentTape<'a, GatedAssociativeMemory, ProjectedAssociation>,
    ),
    AssociativeForward(&'a [ProjectedAssociation], Vec<Vec<f32>>),
}

struct AddressGradients {
    key: Vec<f64>,
    query: Option<Vec<f64>>,
}

impl AddressGradients {
    fn new(key: &LinearAssociationProjection, query: Option<&LinearAssociationProjection>) -> Self {
        Self {
            key: vec![0.0; key.coefficients().len()],
            query: query.map(|query| vec![0.0; query.coefficients().len()]),
        }
    }
}

fn address_seed(unit: &[f32], norm: f64, mut seed: Vec<f64>) -> Vec<f64> {
    if norm == 0.0 {
        // The zero direction has no derivative. Hold the selected zero branch fixed.
        seed.fill(0.0);
    } else {
        let dot = unit
            .iter()
            .zip(&seed)
            .map(|(&unit, &seed)| f64::from(unit) * seed)
            .sum::<f64>();
        for (seed, &unit) in seed.iter_mut().zip(unit) {
            *seed = (*seed - f64::from(unit) * dot) / norm;
        }
    }
    seed
}

fn add_address_seed(
    direct: &mut [f32],
    input_features: &[f32],
    projection: &ProjectedAssociation,
    gradient: &AssociativeGradients,
    key: &LinearAssociationProjection,
    query: Option<&LinearAssociationProjection>,
    previous: Option<(&mut [f32], &[f32])>,
    mut parameters: Option<&mut AddressGradients>,
) -> TokenResult<()> {
    let association = &projection.input.association;
    let write = gradient.write.as_ref();
    let mut features = vec![0.0; direct.len()];
    if query.is_some() || previous.is_some() {
        let query_projection = query.unwrap_or(key);
        let seed = address_seed(
            &association.query,
            projection.query_norm.expect("recorded query norm"),
            gradient.query.iter().copied().map(f64::from).collect(),
        );
        query_projection.accumulate_pullback(
            input_features,
            &seed,
            &mut features,
            parameters
                .as_mut()
                .and_then(|gradient| {
                    if query.is_some() { gradient.query.as_deref_mut() }
                    else { Some(gradient.key.as_mut_slice()) }
                }),
        )?;
        if let Some((entry, write)) = association.write.as_ref().zip(write) {
            let seed = address_seed(
                &entry.key,
                projection.norm,
                write.key.iter().copied().map(f64::from).collect(),
            );
            let parameter_seed = parameters.map(|gradient| gradient.key.as_mut_slice());
            if let Some((direct, source)) = previous {
                let mut upstream = vec![0.0; direct.len()];
                key.accumulate_pullback(source, &seed, &mut upstream, parameter_seed)?;
                for (destination, seed) in direct.iter_mut().zip(upstream) {
                    *destination += seed as f32;
                }
            } else {
                key.accumulate_pullback(input_features, &seed, &mut features, parameter_seed)?;
            }
        }
    } else {
        let combined = gradient
            .query
            .iter()
            .enumerate()
            .map(|(i, &seed)| f64::from(seed) + write.map_or(0.0, |write| f64::from(write.key[i])))
            .collect();
        let seed = address_seed(&association.query, projection.norm, combined);
        key.accumulate_pullback(
            input_features,
            &seed,
            &mut features,
            parameters.map(|gradient| gradient.key.as_mut_slice()),
        )?;
    }
    for (i, (direct, feature_seed)) in direct.iter_mut().zip(features).enumerate() {
        *direct += (feature_seed + write.map_or(0.0, |write| f64::from(write.value[i]))) as f32;
    }
    Ok(())
}

fn memory_parameter_update(
    value: f32,
    gradient: f64,
    optimizer: Sgd,
    inverse_tokens: f32,
    clip: f64,
) -> f32 {
    let gradient = (gradient * f64::from(inverse_tokens)).clamp(-clip, clip);
    value - optimizer.learning_rate * gradient as f32
}

fn add_associative_seed(
    direct: &mut [f32],
    projection: &ProjectedAssociation,
    gradient: &AssociativeGradients,
    key_projection: AssociativeKeyProjection,
) -> Result<(), CompressionError> {
    let write = gradient.write.as_ref();
    let unit_key = &projection.input.association.query;
    let seeds = gradient
        .query
        .iter()
        .enumerate()
        .map(|(i, &seed)| f64::from(seed) + write.map_or(0.0, |write| f64::from(write.key[i])));
    let dot: f64 = unit_key
        .iter()
        .zip(seeds.clone())
        .map(|(&unit, seed)| f64::from(unit) * seed)
        .sum();
    let normalized = unit_key.iter().zip(seeds).map(|(&unit, seed)| {
        // The normalization path is held fixed at a zero projection.
        if projection.norm == 0.0 {
            0.0
        } else {
            (seed - f64::from(unit) * dot) / projection.norm
        }
    });
    if key_projection.is_identity() {
        for (i, (direct, key_seed)) in direct.iter_mut().zip(normalized).enumerate() {
            let value = write.map_or(0.0, |write| write.value[i]);
            *direct += (key_seed + f64::from(value)) as f32;
        }
    } else {
        let compact: Vec<_> = normalized.map(|seed| seed as f32).collect();
        let expanded = key_projection.backward(direct.len(), &compact)?;
        for (i, (direct, key_seed)) in direct.iter_mut().zip(expanded).enumerate() {
            let value = write.map_or(0.0, |write| write.value[i]);
            *direct += key_seed + value;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum WriteSelection<'a> {
    All,
    Vocabulary(&'a [bool]),
    Position(&'a [bool]),
}

impl WriteSelection<'_> {
    fn allows(self, token: usize, position: usize) -> bool {
        match self {
            Self::All => true,
            Self::Vocabulary(mask) => mask[token],
            Self::Position(mask) => mask[position],
        }
    }
}

#[derive(Clone, Copy)]
struct MemoryTraining<'a> {
    step_limit: NonZeroUsize,
    supervision_start: usize,
    joint: bool,
    writes: WriteSelection<'a>,
    previous_write: Option<&'a [bool]>,
}

impl TokenModel {
    /// Enables the existing continuous backbone's slow state without
    /// rebuilding the graph or resetting the optimizer.
    pub fn use_backbone_slow_state(
        &mut self,
        slow: nerva::core::continuous::SlowState,
    ) -> TokenResult<()> {
        let mut params = self
            .execution
            .continuous_params()
            .ok_or("slow state requires a continuous backbone")?;
        params.slow = Some(slow);
        self.execution.set_continuous_params(params)?;
        Ok(())
    }

    /// Train the vocabulary projection and the shared memory retentions on
    /// next-token loss. The embedding, backbone and topology are frozen.
    /// Each sequence starts from zero memory and must fit the tape budget.
    pub fn train_readout_with_memory(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_readout_with_memory_on_suffix(
            sequences,
            options,
            retention_optimizer,
            step_limit,
            0,
        )
    }

    /// Train the vocabulary projection and retentions on a prediction suffix
    /// while leaving the embedding, backbone and topology frozen.
    pub fn train_readout_with_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_memory_batch(
            sequences,
            MemoryReadout::MultiScale(options),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: false,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train the continuous backbone, embeddings, vocabulary projection and
    /// retentions together. Topology stays fixed and both recurrent tapes
    /// are bounded by the supplied number of predictions per sequence.
    pub fn train_batch_with_memory(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_memory_on_suffix(
            sequences,
            options,
            retention_optimizer,
            step_limit,
            0,
        )
    }

    /// Score only a suffix, while retaining the prefix for forward state
    /// and backward credit assignment through both recurrent systems.
    pub fn train_batch_with_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut MultiScaleReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::MultiScale(options),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train the vocabulary projection and associative retention on a
    /// suffix while freezing the backbone, embeddings and topology.
    pub fn train_readout_with_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_readout_with_projected_associative_memory_on_suffix(
            sequences,
            options,
            NonZeroUsize::MIN,
            retention_optimizer,
            step_limit,
            first_supervised_prediction,
        )
    }

    /// Train the vocabulary projection and retention using projected keys.
    pub fn train_readout_with_projected_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_readout_with_projected_associative_memory_with_order_on_suffix(
            sequences, options, (key_projection.into(), AssociativeReadOrder::AfterWrite),
            retention_optimizer, step_limit, first_supervised_prediction,
        )
    }

    /// Set which matrix the current query reads while fitting associative memory.
    /// An absent optimizer keeps retention fixed and skips memory gradients.
    pub fn train_readout_with_projected_associative_memory_with_order_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        projection: (AssociativeKeyProjection, AssociativeReadOrder),
        retention_optimizer: impl Into<Option<Sgd>>,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                options,
                AddressTraining::Block(projection.0, projection.1),
                None,
            ),
            retention_optimizer.into(),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: false,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train the continuous backbone and associative memory retention
    /// through both recurrent states, with fixed topology.
    pub fn train_batch_with_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_projected_associative_memory_on_suffix(
            sequences,
            options,
            NonZeroUsize::MIN,
            retention_optimizer,
            step_limit,
            first_supervised_prediction,
        )
    }

    /// Train the continuous backbone through key and query
    /// projections and the recurrent associative state.
    pub fn train_batch_with_projected_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        key_projection: impl Into<AssociativeKeyProjection>,
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_projected_associative_memory_with_order_on_suffix(
            sequences, options, (key_projection.into(), AssociativeReadOrder::AfterWrite),
            retention_optimizer, step_limit, first_supervised_prediction,
        )
    }

    /// Set which matrix the current query reads while fitting associative memory.
    pub fn train_batch_with_projected_associative_memory_with_order_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        options: &mut AssociativeReadout,
        projection: (AssociativeKeyProjection, AssociativeReadOrder),
        retention_optimizer: Sgd,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                options,
                AddressTraining::Block(projection.0, projection.1),
                None,
            ),
            Some(retention_optimizer),
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train a causal write gate from next-token loss through both the
    /// associative memory and the continuous backbone. Use `None` to freeze
    /// the corresponding retention or gate parameters.
    pub fn train_batch_with_gated_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut GatedAssociativeReadout,
        retention_optimizer: Option<Sgd>,
        gate_optimizer: Option<Sgd>,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                &mut readout.options,
                AddressTraining::Block(readout.key_projection, AssociativeReadOrder::AfterWrite),
                Some((&mut readout.gate, gate_optimizer)),
            ),
            retention_optimizer,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train associative addresses from suffix loss through memory and the continuous backbone.
    /// The prefix conditions the state and receives gradients through both recurrent systems.
    pub fn train_batch_with_addressed_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        rates: AssociativeTrainingRates,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        self.train_batch_with_addressed_associative_memory_with_order_on_suffix(
            sequences, readout, (rates, AssociativeReadOrder::AfterWrite),
            step_limit, first_supervised_prediction,
        )
    }

    /// Train independent address maps using the selected matrix read order.
    pub fn train_batch_with_addressed_associative_memory_with_order_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        settings: (AssociativeTrainingRates, AssociativeReadOrder),
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        let (rates, read_order) = settings;
        self.train_addressed_memory(
            sequences,
            readout,
            rates,
            read_order,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Train a linear addressed readout with selected write keys routed
    /// through the preceding token's backbone features.
    pub fn train_batch_with_previous_associative_write_features(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        rates: AssociativeTrainingRates,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
        previous_write: &[bool],
    ) -> TokenResult<SequenceReport> {
        if !matches!(readout.addresses, AssociativeAddresses::Linear { .. }) {
            return Err("previous-token write features require a linear associative address map".into());
        }
        self.train_addressed_memory(
            sequences, readout, rates, AssociativeReadOrder::AfterWrite,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: Some(previous_write),
            },
        )
    }

    /// Train an addressed readout with one write-enable bit per vocabulary token.
    /// Masked positions can still receive gradients via their queries and backbone state.
    pub fn train_batch_with_masked_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        rates: AssociativeTrainingRates,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
        write_mask: &[bool],
    ) -> TokenResult<SequenceReport> {
        self.validate_associative_write_mask(write_mask)?;
        self.train_addressed_memory(
            sequences,
            readout,
            rates,
            AssociativeReadOrder::AfterWrite,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::Vocabulary(write_mask),
                previous_write: None,
            },
        )
    }

    /// Train with the same write-enable positions in every sequence of a batch.
    /// An excluded position still advances the backbone and computes its query.
    pub fn train_batch_with_position_masked_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        settings: (AssociativeTrainingRates, AssociativeReadOrder),
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
        write_positions: &[bool],
    ) -> TokenResult<SequenceReport> {
        let (rates, read_order) = settings;
        self.train_addressed_memory(
            sequences, readout, rates, read_order,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::Position(write_positions),
                previous_write: None,
            },
        )
    }

    /// Train token features and the backbone through a bounded ordered memory.
    /// The discrete address choices are fixed. Value gradients propagate back to stored tokens.
    pub fn train_batch_with_ordered_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut OrderedAssociativeReadout,
        retention_optimizer: Option<Sgd>,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        readout.addresses.validate(self.vocab_size())?;
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                &mut readout.options,
                AddressTraining::Ordered(&readout.addresses),
                None,
            ),
            retention_optimizer,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    /// Fit a Token readout while keeping its explicit address roles fixed.
    pub fn train_batch_with_keyed_associative_memory_on_suffix(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut KeyedAssociativeReadout,
        retention_optimizer: Option<Sgd>,
        step_limit: NonZeroUsize,
        first_supervised_prediction: usize,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        readout.addresses.validate(self.vocab_size())?;
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                &mut readout.options,
                AddressTraining::Keyed(&readout.addresses),
                None,
            ),
            retention_optimizer,
            MemoryTraining {
                step_limit,
                supervision_start: first_supervised_prediction,
                joint: true,
                writes: WriteSelection::All,
                previous_write: None,
            },
        )
    }

    fn train_addressed_memory(
        &mut self,
        sequences: &[Vec<usize>],
        readout: &mut AddressedAssociativeReadout,
        rates: AssociativeTrainingRates,
        read_order: AssociativeReadOrder,
        training: MemoryTraining<'_>,
    ) -> TokenResult<SequenceReport> {
        if self.execution.continuous_params().is_none() {
            return Err("joint memory training requires a continuous backbone".into());
        }
        if rates.addresses.is_some() && matches!(readout.addresses, AssociativeAddresses::Block(_))
        {
            return Err("address training requires linear maps".into());
        }
        if rates.gate.is_some() && readout.gate.is_none() {
            return Err("write gate training requires a write gate".into());
        }
        self.train_memory_batch(
            sequences,
            MemoryReadout::Associative(
                &mut readout.options,
                AddressTraining::Addressed(&mut readout.addresses, rates.addresses, read_order),
                readout.gate.as_mut().map(|gate| (gate, rates.gate)),
            ),
            rates.retention,
            training,
        )
    }

    fn train_memory_batch(
        &mut self,
        sequences: &[Vec<usize>],
        options: MemoryReadout<'_>,
        retention_optimizer: Option<Sgd>,
        training: MemoryTraining<'_>,
    ) -> TokenResult<SequenceReport> {
        let MemoryTraining {
            step_limit,
            supervision_start,
            joint,
            writes,
            previous_write,
        } = training;
        if self.inference || self.quantized.is_some() {
            return Err("memory readout training requires a trainable unquantized model".into());
        }
        if sequences.is_empty() {
            return Err("a batch needs at least one sequence".into());
        }
        for sequence in sequences {
            self.validate_sequence(sequence)?;
            if let WriteSelection::Position(mask) = writes
                && mask.len() != sequence.len() - 1
            {
                return Err("positional write mask requires one flag per input token".into());
            }
            if previous_write.is_some_and(|mask| mask.len() != sequence.len() - 1 || mask[0]) {
                return Err("select write positions after the first token and before the final target".into());
            }
            if supervision_start >= sequence.len() - 1 {
                return Err("each sequence must contain a supervised prediction".into());
            }
            if sequence.len() - 1 > step_limit.get() {
                return Err("memory training sequence exceeds the tape budget".into());
            }
        }

        let width = self.config.readout_width;
        let (memory, mix, addressing) = match &options {
            MemoryReadout::MultiScale(options) => (
                TrainingMemory::MultiScale(options.build(width)?),
                options.mix,
                None,
            ),
            MemoryReadout::Associative(options, address, _) => {
                let (addresses, rate) = address.addresses();
                let read_order = match address {
                    AddressTraining::Block(_, read_order) | AddressTraining::Addressed(_, _, read_order) => *read_order,
                    _ => AssociativeReadOrder::AfterWrite,
                };
                let memory = GatedAssociativeMemory((match &addresses {
                    TrainingAddresses::Projected(projection) => {
                        options.build_with_addresses(width, projection)?
                    }
                    TrainingAddresses::Ordered(config) => options.build_with_key_width(
                        NonZeroUsize::new(width)
                            .ok_or("memory readout requires a nonzero feature width")?,
                        config.order.capacity,
                    )?,
                    TrainingAddresses::Keyed(config) => options.build_with_key_width(
                        NonZeroUsize::new(width)
                            .ok_or("memory readout requires a nonzero feature width")?,
                        config.capacity,
                    )?,
                }).with_read_order(read_order));
                (
                    TrainingMemory::Associative(memory),
                    options.mix,
                    Some((addresses, rate)),
                )
            }
        };
        let settings = self.phase_settings();
        let factor = settings.map_or(1.0, |settings| settings.learning_rate_factor);
        let train_routing = self.config.train_routing
            && settings.is_none_or(|settings| settings.routing_dynamics == RoutingDynamics::High);
        let head_rate = self.config.head_learning_rate * factor;
        if !head_rate.is_finite()
            || (joint && !(self.config.backbone_learning_rate * factor).is_finite())
        {
            return Err("scaled learning rates must be finite".into());
        }
        let scale_rate = |rate: Option<Sgd>| {
            rate.filter(|_| mix != 0.0 && factor > 0.0)
                .map(|rate| Sgd::new(rate.learning_rate * factor))
                .transpose()
        };
        let retention_optimizer = scale_rate(retention_optimizer)?;
        let address_optimizer = scale_rate(addressing.as_ref().and_then(|(_, rate)| *rate))?;
        let addresses = addressing.as_ref().map(|(addresses, _)| addresses);
        let projections = addresses.and_then(TrainingAddresses::projected);
        let mut address_gradients = match (projections, address_optimizer) {
            (Some(AssociativeAddresses::Linear { key, query }), Some(_)) => {
                Some(AddressGradients::new(key, query.as_ref()))
            }
            _ => None,
        };
        let write_gate = match &options {
            MemoryReadout::Associative(_, _, Some((gate, rate))) => {
                gate.validate(width)?;
                Some((&**gate, scale_rate(*rate)?))
            }
            _ => None,
        };
        let mut gate_gradients = vec![0.0_f64; if write_gate.is_some() { width + 1 } else { 0 }];
        let scales = match &memory {
            TrainingMemory::MultiScale(memory) => memory.retentions().len(),
            TrainingMemory::Associative(_) => 1,
        };
        let (edges, rows) = if joint {
            (self.execution.edges().len(), self.execution.edges().rows())
        } else {
            (0, 0)
        };
        let mut batch = Batch::new(edges, self.host_parameters(), rows);
        let mut report = SequenceReport {
            tokens: 0,
            loss: 0.0,
            spikes: 0,
        };
        let mut retention_gradients = Vec::new();
        let mut associative_gradients = Vec::new();

        for sequence in sequences {
            self.reset_state()?;
            let mut steps = Vec::with_capacity(sequence.len() - 1);
            let mut backbone_tape = Vec::new();
            for &token in &sequence[..sequence.len() - 1] {
                if joint {
                    let (model, execution) = self.sequence_parts();
                    let (step, tape) = model.run_token(execution, token)?;
                    steps.push(step);
                    backbone_tape.push(tape);
                } else {
                    let (model, execution) = self.sequence_parts();
                    let report = execution.run_inference(&model.token_input(token)?)?;
                    let raw = model.gather_readout(std::iter::once(execution.outputs()));
                    steps.push(TokenStep {
                        features: model.normalize_readout_rows(&raw)?,
                        logits: Vec::new(),
                        spikes: report.spikes,
                        steps: report.steps,
                    });
                }
            }
            let features = steps
                .iter()
                .map(|step| step.features.as_slice())
                .collect::<Vec<_>>();
            let associative_inputs;
            let tape = if mix == 0.0 {
                None
            } else {
                Some(match &memory {
                    TrainingMemory::MultiScale(memory) => {
                        TrainingTape::MultiScale(RecurrentTape::record(
                            memory,
                            &features,
                            memory.initial_state()?,
                            ExecutionMode::Research,
                            step_limit.get(),
                        )?)
                    }
                    TrainingMemory::Associative(memory) => {
                        let addresses =
                            addresses.expect("associative memory has an address projection");
                        let mut cursor = OrderedAddressState::default();
                        associative_inputs = features
                            .iter()
                            .zip(sequence)
                            .enumerate()
                            .map(|(index, (current, &token))| {
                                let projection = match addresses {
                                    TrainingAddresses::Projected(addresses) => {
                                        let write_enabled = writes.allows(token, index);
                                        let mut projection =
                                            associative_input(current, addresses, write_enabled)?;
                                        if previous_write.is_some_and(|mask| mask[index]) {
                                            let AssociativeAddresses::Linear { key, .. } = addresses.as_ref() else {
                                                unreachable!("previous-token sources require linear addresses");
                                            };
                                            projection.replace_write_key(key, features[index - 1])?;
                                        }
                                        if write_enabled {
                                            projection.input.strength =
                                                write_gate.map(|(gate, _)| gate.strength(current));
                                        }
                                        projection
                                    }
                                    TrainingAddresses::Ordered(addresses) => {
                                        let (projection, next) =
                                            addresses.input(token, current, &cursor);
                                        cursor = next;
                                        projection
                                    }
                                    TrainingAddresses::Keyed(addresses) => addresses.input(token, current),
                                };
                                Ok::<_, Box<dyn std::error::Error>>(projection)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        if joint || retention_optimizer.is_some() {
                            TrainingTape::Associative(
                                &associative_inputs,
                                RecurrentTape::record(
                                    memory,
                                    &associative_inputs,
                                    memory.initial_state()?,
                                    ExecutionMode::Research,
                                    step_limit.get(),
                                )?,
                            )
                        } else {
                            let mut state = memory.initial_state()?;
                            for input in &associative_inputs[..supervision_start] {
                                state = memory.advance_without_read(&input.input, &state)?;
                            }
                            let mut outputs = Vec::with_capacity(associative_inputs.len() - supervision_start);
                            for input in &associative_inputs[supervision_start..] {
                                let (output, next) = memory.transition(&input.input, &state)?;
                                outputs.push(output);
                                state = next;
                            }
                            TrainingTape::AssociativeForward(&associative_inputs, outputs)
                        }
                    }
                })
            };
            let mut cotangents = Vec::new();
            let mut direct_seeds = Vec::new();
            for (index, (step, &target)) in steps.iter().zip(&sequence[1..]).enumerate() {
                let (model, execution) = self.sequence_parts();
                if index < supervision_start {
                    batch.count_unscored(
                        &mut report,
                        step.spikes,
                        step.steps as usize,
                        execution.edges().rows(),
                    );
                    if joint {
                        direct_seeds.push(vec![0.0; model.width]);
                    }
                    if tape.is_some() && (joint || retention_optimizer.is_some()) {
                        cotangents.push(vec![0.0; model.width * scales]);
                    }
                    continue;
                }
                let mut readout = step.clone();
                let mut position_mix = mix;
                if let Some(tape) = &tape {
                    match tape {
                        TrainingTape::MultiScale(tape) => {
                            mix_features(&mut readout.features, &tape.outputs()[index], mix, scales)
                        }
                        associative => {
                            let (inputs, output) = match associative {
                                TrainingTape::Associative(inputs, tape) => (*inputs, &tape.outputs()[index]),
                                TrainingTape::AssociativeForward(inputs, outputs) => {
                                    (*inputs, &outputs[index - supervision_start])
                                }
                                TrainingTape::MultiScale(_) => unreachable!("multiscale handled above"),
                            };
                            if projections.is_none()
                                && !inputs[index].input.association.query.contains(&1.0)
                            {
                                position_mix = 0.0;
                            }
                            if position_mix != 0.0 {
                                mix_associative_features(&mut readout.features, output, position_mix);
                            }
                        }
                    }
                }
                if !joint || position_mix != 0.0 {
                    readout.logits = model.readout_logits(&readout.features)?;
                }
                let delta = model.accumulate_head_gradients(
                    &mut batch,
                    &mut report,
                    &readout,
                    target,
                    step.steps as usize,
                    execution.edges().rows(),
                );
                if joint || retention_optimizer.is_some() {
                    let seed = model.head_feature_seed(&delta);
                    if tape.is_some() {
                        let from_memory = seed
                            .iter()
                            .map(|&value| value * (position_mix / scales as f32))
                            .collect::<Vec<_>>();
                        cotangents.push(from_memory.repeat(scales));
                    }
                    if joint {
                        direct_seeds.push(
                            seed.into_iter()
                                .map(|seed| (1.0 - position_mix) * seed)
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }

            if let Some(tape) = tape.filter(|_| joint || retention_optimizer.is_some()) {
                match tape {
                    TrainingTape::AssociativeForward(..) => unreachable!("fixed memory has no backward pass"),
                    TrainingTape::MultiScale(tape) => {
                        let terminal = vec![0.0; tape.final_state().as_ref().len()];
                        let gradients = tape.backward(&cotangents, &terminal)?;
                        for (direct, memory) in direct_seeds.iter_mut().zip(&gradients) {
                            for (seed, &addition) in direct.iter_mut().zip(&memory.input) {
                                *seed += addition;
                            }
                        }
                        retention_gradients.extend(gradients.into_iter().map(|gradient| {
                            MultiScaleGradients {
                                retentions: gradient.retentions,
                                input: Vec::new(),
                                previous_state: Vec::new(),
                            }
                        }));
                    }
                    TrainingTape::Associative(inputs, tape) => {
                        let terminal = vec![0.0; tape.final_state().as_ref().len()];
                        let gradients = tape.backward(&cotangents, &terminal)?;
                        // Inputs and gradients share the forward step order.
                        for (index, (input, gradient)) in inputs.iter().zip(&gradients).enumerate()
                        {
                            if index < direct_seeds.len() {
                                let (earlier, current_and_later) = direct_seeds.split_at_mut(index);
                                let direct = &mut current_and_later[0];
                                match projections {
                                    Some(AssociativeAddresses::Block(projection)) => {
                                        add_associative_seed(
                                            direct,
                                            input,
                                            &gradient.association,
                                            *projection,
                                        )?
                                    }
                                    Some(AssociativeAddresses::Linear { key, query }) => {
                                        add_address_seed(
                                            direct,
                                            features[index],
                                            input,
                                            &gradient.association,
                                            key,
                                            query.as_ref(),
                                            previous_write.filter(|mask| mask[index]).map(|_| {
                                                (earlier[index - 1].as_mut_slice(), features[index - 1])
                                            }),
                                            address_gradients.as_mut(),
                                        )?
                                    }
                                    None => {
                                        // Discrete addresses are constants. Only the stored value is a feature row.
                                        if let Some(write) = &gradient.association.write {
                                            for (seed, &value) in
                                                direct.iter_mut().zip(&write.value)
                                            {
                                                *seed += value;
                                            }
                                        }
                                    }
                                }
                                if let (Some((gate, _)), Some(strength)) =
                                    (write_gate, input.input.strength)
                                {
                                    let score_seed =
                                        gradient.strength * strength * (1.0 - strength);
                                    gate_gradients[width] += f64::from(score_seed);
                                    for ((seed, total), (&weight, &feature)) in direct
                                        .iter_mut()
                                        .zip(&mut gate_gradients[..width])
                                        .zip(gate.weights.iter().zip(features[index]))
                                    {
                                        *seed += score_seed * weight;
                                        *total += f64::from(score_seed) * f64::from(feature);
                                    }
                                }
                            }
                        }
                        if retention_optimizer.is_some() {
                            associative_gradients.extend(gradients.into_iter().map(|gradient| {
                                AssociativeGradients {
                                    query: Vec::new(),
                                    previous_state: Vec::new(),
                                    write: gradient.association.write.map(|write| {
                                        nerva::framework::mechanism::AssociationWriteGradients {
                                            key: Vec::new(),
                                            value: Vec::new(),
                                            retention: write.retention,
                                        }
                                    }),
                                }
                            }));
                        }
                    }
                }
            }
            if joint {
                let (model, execution) = self.sequence_parts();
                let kernel = StraightThroughBackward::from_execution(execution);
                let mut sequence_tape = Vec::with_capacity(backbone_tape.len());
                for ((&token, tape), seed) in sequence.iter().zip(backbone_tape).zip(direct_seeds) {
                    let output = model.readout_seed(seed, &tape, rows)?;
                    sequence_tape.push((token, tape, output));
                }
                model.backward_sequence(&kernel, &mut batch, &mut sequence_tape)?;
            }
        }

        let inverse_tokens = 1.0 / report.tokens as f32;
        report.loss *= inverse_tokens;

        let next_memory = retention_optimizer
            .map(|optimizer| -> TokenResult<TrainingMemory> {
                Ok(match &memory {
                    TrainingMemory::MultiScale(memory) => {
                        for step in &mut retention_gradients {
                            for value in &mut step.retentions {
                                *value *= inverse_tokens;
                            }
                        }
                        TrainingMemory::MultiScale(
                            optimizer.update_multi_scale_memory(memory, &retention_gradients)?,
                        )
                    }
                    TrainingMemory::Associative(memory) => {
                        for step in &mut associative_gradients {
                            if let Some(write) = &mut step.write {
                                write.retention *= inverse_tokens;
                            }
                        }
                        TrainingMemory::Associative(GatedAssociativeMemory(
                            optimizer
                                .update_associative_memory(&memory.0, &associative_gradients)?,
                        ))
                    }
                })
            })
            .transpose()?;

        let clip = f64::from(self.config.gradient_clip);
        let update = |value, gradient, optimizer| {
            memory_parameter_update(value, gradient, optimizer, inverse_tokens, clip)
        };
        let next_addresses = match (projections, address_gradients, address_optimizer) {
            (
                Some(AssociativeAddresses::Linear { key, query }),
                Some(gradients),
                Some(optimizer),
            ) => {
                let update_map = |map: &LinearAssociationProjection, gradient: Vec<f64>| {
                    LinearAssociationProjection::new(
                        map.shape(),
                        map.coefficients()
                            .iter()
                            .zip(gradient)
                            .map(|(&value, gradient)| update(value, gradient, optimizer))
                            .collect(),
                    )
                };
                Some(AssociativeAddresses::Linear {
                    key: update_map(key, gradients.key)?,
                    query: query
                        .as_ref()
                        .zip(gradients.query)
                        .map(|(map, gradient)| update_map(map, gradient))
                        .transpose()?,
                })
            }
            _ => None,
        };
        let next_gate = if let Some((gate, Some(optimizer))) = write_gate {
            let result = AssociativeWriteGate {
                weights: gate
                    .weights
                    .iter()
                    .zip(&gate_gradients)
                    .map(|(&value, &gradient)| update(value, gradient, optimizer))
                    .collect(),
                bias: update(gate.bias, gate_gradients[width], optimizer),
            };
            result.validate(width)?;
            Some(result)
        } else {
            None
        };

        if joint {
            let plastic = self.prepare_optimizer_batch(&mut batch, report.tokens, train_routing)?;
            self.apply_fixed_graph_batch(&batch, factor, train_routing, &plastic, head_rate)?;
        } else if head_rate > 0.0 {
            batch.host.scale(inverse_tokens);
            batch.host.clip_global_norm(self.config.gradient_clip);
            let count = self.host_parameters();
            let mut parameters = ParameterBuffers::from_values(self.host_values(), count);
            let mut optimizer = self.host_optimizer.clone();
            optimizer.learning_rate = head_rate;
            let mut plastic = vec![true; count];
            plastic[..self.embedding.len()].fill(false);
            optimizer.step_masked(&mut parameters, &batch.host, &plastic)?;
            if !parameters.values().iter().all(|value| value.is_finite()) {
                return Err("memory readout parameter update is nonfinite".into());
            }
            optimizer.learning_rate = self.config.head_learning_rate;
            let head_start = self.embedding.len();
            let bias_start = head_start + self.head.len();
            self.head
                .copy_from_slice(&parameters.values()[head_start..bias_start]);
            self.head_bias
                .copy_from_slice(&parameters.values()[bias_start..count]);
            self.host_optimizer = optimizer;
        }
        match (options, next_memory) {
            (MemoryReadout::MultiScale(options), Some(TrainingMemory::MultiScale(next))) => {
                options.retentions = next.retentions().to_vec();
            }
            (MemoryReadout::Associative(options, address, gate), next) => {
                if let Some(TrainingMemory::Associative(next)) = next {
                    options.retention = next.0.retention();
                }
                if let (AddressTraining::Addressed(address, _, _), Some(next)) =
                    (address, next_addresses)
                {
                    *address = next;
                }
                if let (Some((gate, _)), Some(next)) = (gate, next_gate) {
                    *gate = next;
                }
            }
            (_, None) => {}
            _ => unreachable!("retention update preserves the memory family"),
        }
        if let Some(progress) = &mut self.phase {
            progress.updates = progress.updates.saturating_add(batch.updates);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_associative_forward_matches_taped_readout_training() -> TokenResult<()> {
        let size = crate::ModelSize {
            neurons: 16,
            layers: 2,
            degree: 4,
            steps: 2,
            context_length: 16,
            vocabulary_size: 5,
        };
        let mut taped = TokenModel::from_size_with_seed(size, 29)?.into_model();
        let mut forward = TokenModel::from_size_with_seed(size, 29)?.into_model();
        let mut taped_readout = AssociativeReadout {
            retention: 0.95,
            mix: 0.15,
            write_rule: crate::AssociativeWriteRule::NormalizedDelta,
        };
        let mut forward_readout = taped_readout;
        let batch = [vec![0, 1, 3, 4, 0, 1, 2], vec![1, 4, 2, 0, 3, 1, 4]];
        let budget = NonZeroUsize::new(6).unwrap();
        let projection = AssociativeKeyProjection::BlockMean(NonZeroUsize::new(2).unwrap());
        for order in [AssociativeReadOrder::BeforeWrite, AssociativeReadOrder::AfterWrite] {
            let expected = taped.train_readout_with_projected_associative_memory_with_order_on_suffix(
                &batch, &mut taped_readout, (projection, order), Sgd::new(0.01)?, budget, 2,
            )?;
            let actual = forward.train_readout_with_projected_associative_memory_with_order_on_suffix(
                &batch, &mut forward_readout, (projection, order), None, budget, 2,
            )?;
            taped_readout.retention = 0.95;
            assert_eq!(actual, expected);
            assert_eq!(forward_readout, taped_readout);
            assert_eq!(forward.head, taped.head);
            assert_eq!(forward.head_bias, taped.head_bias);
        }
        Ok(())
    }

    #[test]
    fn ordered_association_trains_from_the_same_causal_session_and_resets() -> TokenResult<()> {
        use nerva::framework::mechanism::{OrderedAddresses, OrderedReadOrder};
        let mut model = TokenModel::new(5, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams {
            memory: 0.2,
            ..ContinuousParams::default()
        })?;
        let mut readout = OrderedAssociativeReadout {
            options: AssociativeReadout {
                retention: 1.0,
                mix: 0.8,
                write_rule: crate::AssociativeWriteRule::Delta,
            },
            addresses: OrderedRecallAddresses {
                order: OrderedAddresses {
                    capacity: NonZeroUsize::new(2).unwrap(),
                    read_order: OrderedReadOrder::InOrder,
                },
                marker: 4,
                write_mask: vec![true, true, true, false, false],
            },
        };
        let sequence = vec![0, 1, 3, 4, 0, 1, 2];
        let expected = model
            .ordered_associative_memory_session(readout.clone())?
            .score_suffix(&sequence, 3)?
            .0;
        let original_embedding = model.embedding.clone();
        let report = model.train_batch_with_ordered_associative_memory_on_suffix(
            std::slice::from_ref(&sequence),
            &mut readout,
            None,
            NonZeroUsize::new(6).unwrap(),
            3,
        )?;
        assert_eq!(report.tokens, 3);
        assert!((report.loss - expected.loss).abs() < 0.000002);
        assert_ne!(model.embedding, original_embedding);

        let mut backbone = Vec::new();
        model.reset_state()?;
        for &token in &sequence {
            backbone.push(model.forward(token)?);
        }
        let mut session = model.ordered_associative_memory_session(readout)?;
        let observed = sequence
            .iter()
            .map(|&token| session.forward(token))
            .collect::<TokenResult<Vec<_>>>()?;
        assert_eq!(&observed[..3], &backbone[..3]);
        assert_eq!(&observed[5..], &backbone[5..]);
        assert_ne!(observed[3].features, backbone[3].features);
        session.reset()?;
        let repeated = sequence
            .iter()
            .map(|&token| session.forward(token))
            .collect::<TokenResult<Vec<_>>>()?;
        assert_eq!(observed, repeated);
        Ok(())
    }

    #[test]
    fn keyed_associative_suffix_uses_the_same_session_and_training_path() -> TokenResult<()> {
        use crate::{KeyedRole::*, ModelSize};
        let size = ModelSize {
            neurons: 16,
            layers: 2,
            degree: 4,
            steps: 2,
            context_length: 16,
            vocabulary_size: 5,
        };
        let mut model = TokenModel::from_size_with_seed(size, 29)?.into_model();
        let mut readout = KeyedAssociativeReadout {
            options: AssociativeReadout {
                retention: 1.0, mix: 0.75, write_rule: crate::AssociativeWriteRule::Delta,
            },
            addresses: KeyedRecallAddresses {
                capacity: NonZeroUsize::MIN,
                roles: vec![Write(0), Write(0), Hold, Read(0), Hold],
            },
        };
        let sequence = vec![0, 2, 1, 2, 3, 1, 4];
        let expected = model.keyed_associative_memory_session(readout.clone())?
            .score_suffix(&sequence, 4)?.0;
        let original_embedding = model.embedding.clone();
        let report = model.train_batch_with_keyed_associative_memory_on_suffix(
            std::slice::from_ref(&sequence), &mut readout, None, NonZeroUsize::new(6).unwrap(), 4,
        )?;
        assert_eq!(report.tokens, 2);
        assert!((report.loss - expected.loss).abs() < 0.000002);
        assert_ne!(model.embedding, original_embedding);
        let mut session = model.keyed_associative_memory_session(readout)?;
        let first = session.score_suffix(&sequence, 4)?.0.loss;
        session.reset()?;
        assert_eq!(session.score_suffix(&sequence, 4)?.0.loss, first);
        Ok(())
    }

    #[test]
    fn learned_associative_addresses_match_suffix_loss_derivatives() -> TokenResult<()> {
        use nerva::framework::mechanism::AssociationProjectionShape;
        let sequence = vec![0, 1, 2, 0, 1];
        let masked = [true, false, false, true, true, true];
        let shifted = [false, true, false, true];
        let positions = [true, false, false, true];
        for (separate, mask, previous, position_mask, before_write) in [
            (false, None, None, None, false),
            (true, None, None, None, false),
            (false, Some(&masked[..]), None, None, false),
            (true, Some(&masked[..]), None, None, false),
            (false, None, Some(&shifted[..]), None, false),
            (true, None, Some(&shifted[..]), None, false),
            (true, Some(&masked[..]), None, Some(&positions[..]), false),
            (false, None, None, None, true),
            (true, None, None, None, true),
        ] {
            let mut model = TokenModel::new(6, TokenConfig::default())?;
            model.use_continuous_backbone(ContinuousParams {
                memory: 0.2,
                ..ContinuousParams::default()
            })?;
            let shape = AssociationProjectionShape {
                input: NonZeroUsize::new(model.config().readout_width).unwrap(),
                output: NonZeroUsize::new(3).unwrap(),
            };
            let make_map = |offset| -> TokenResult<_> {
                let weights = (0..shape.coefficient_count()?)
                    .map(|i| (((i * 3 + offset) % 11) as f32 - 5.0) / 7.0)
                    .collect();
                Ok(LinearAssociationProjection::new(shape, weights)?)
            };
            let key = make_map(1usize)?;
            let query = separate.then(|| make_map(4)).transpose()?;
            let mut readout = AddressedAssociativeReadout {
                options: AssociativeReadout {
                    retention: 0.92,
                    mix: 0.65,
                    write_rule: if before_write {
                        crate::AssociativeWriteRule::NormalizedDelta
                    } else {
                        crate::AssociativeWriteRule::Delta
                    },
                },
                addresses: AssociativeAddresses::Linear {
                    key: key.clone(),
                    query: query.clone(),
                },
                gate: Some(AssociativeWriteGate {
                    weights: vec![0.0; shape.input.get()],
                    bias: 0.4,
                }),
            };
            let mut expected = Vec::new();
            let evaluate = |model: &mut TokenModel, candidate| {
                if before_write {
                    model.evaluate_declarative_suffix(
                        &sequence, 2, DeclarativeReadout::AddressedAssociativeReadBeforeWrite(candidate),
                    )
                } else if let Some(previous) = previous {
                    model.addressed_associative_memory_session(candidate)?
                        .score_suffix_with_previous_write_features(&sequence, 2, previous)
                } else if let Some(mask) = mask {
                    model
                        .masked_associative_memory_session(candidate, mask)?
                        .score_suffix(&sequence, 2)
                } else {
                    model.evaluate_addressed_associative_memory_suffix(&sequence, candidate, 2)
                }
            };
            let delta = 0.01;
            for (reading, map) in
                std::iter::once((false, &key)).chain(query.iter().map(|q| (true, q)))
            {
                for (index, &previous) in map.coefficients().iter().enumerate() {
                    let mut loss = |change| -> TokenResult<f32> {
                        let mut changed = map.coefficients().to_vec();
                        changed[index] += change;
                        let changed = LinearAssociationProjection::new(shape, changed)?;
                        let mut candidate = readout.clone();
                        if let AssociativeAddresses::Linear { key, query } =
                            &mut candidate.addresses
                        {
                            if reading {
                                *query = Some(changed);
                            } else {
                                *key = changed;
                            }
                        }
                        Ok(evaluate(&mut model, candidate)?.0.loss)
                    };
                    let numeric = (loss(delta)? - loss(-delta)?) / (2.0 * delta);
                    expected.push((reading, index, previous, numeric));
                }
            }
            let optimizer = Sgd::new(0.1)?;
            let initial_gate = readout.gate.clone();
            let expected_loss = evaluate(&mut model, readout.clone())?.0.loss;
            let rates = AssociativeTrainingRates {
                addresses: Some(optimizer),
                ..AssociativeTrainingRates::default()
            };
            let batch = std::slice::from_ref(&sequence);
            let limit = NonZeroUsize::new(4).unwrap();
            let report = if before_write {
                model.train_batch_with_addressed_associative_memory_with_order_on_suffix(
                    batch, &mut readout, (rates, AssociativeReadOrder::BeforeWrite), limit, 2,
                )?
            } else if let Some(previous) = previous {
                model.train_batch_with_previous_associative_write_features(
                    batch, &mut readout, rates, limit, 2, previous,
                )?
            } else if let Some(positions) = position_mask {
                model.train_batch_with_position_masked_associative_memory_on_suffix(
                    batch, &mut readout, (rates, AssociativeReadOrder::AfterWrite), limit, 2, positions,
                )?
            } else if let Some(mask) = mask {
                model.train_batch_with_masked_associative_memory_on_suffix(
                    batch,
                    &mut readout,
                    rates,
                    limit,
                    2,
                    mask,
                )?
            } else {
                model.train_batch_with_addressed_associative_memory_on_suffix(
                    batch,
                    &mut readout,
                    rates,
                    limit,
                    2,
                )?
            };
            assert_eq!(report.tokens, 2);
            assert!((report.loss - expected_loss).abs() < 0.000002);
            assert_eq!(readout.options.retention, 0.92);
            assert_eq!(readout.gate, initial_gate);
            let AssociativeAddresses::Linear {
                key: updated_key,
                query: updated_query,
            } = &readout.addresses
            else {
                unreachable!();
            };
            assert_ne!(updated_key, &key);
            if separate {
                assert_ne!(updated_query, &query);
            }
            for (reading, index, previous, numeric) in expected {
                let updated = if reading {
                    updated_query.as_ref().unwrap()
                } else {
                    updated_key
                };
                let analytic = (previous - updated.coefficients()[index]) / optimizer.learning_rate;
                assert!(
                    (analytic - numeric).abs() < 0.0004,
                    "masked={}, reading={reading}, index={index}: {analytic} vs {numeric}",
                    mask.is_some()
                );
            }
            if mask.is_some() || previous.is_some() {
                continue;
            }
            let expected = model.evaluate_addressed_associative_memory_suffix(
                &sequence,
                readout.clone(),
                2,
            )?;
            let context = DeclarativeReadout::AddressedAssociative(readout);
            assert_eq!(
                expected,
                model.evaluate_declarative_suffix(&sequence, 2, context.clone())?
            );
            assert_eq!(
                vec![expected],
                model.evaluate_declarative_batch_packed(
                    std::slice::from_ref(&sequence),
                    2,
                    context.clone()
                )?
            );

            #[cfg(feature = "checkpoint")]
            {
                let tokenizer = crate::Tokenizer::from_text("abcdef");
                let path = std::env::temp_dir().join(format!(
                    "nerva-addressed-association-{}-{separate}.nt",
                    std::process::id()
                ));
                crate::export_declarative_model(&mut model, &tokenizer, &context, &path)?;
                let restored = crate::load_declarative_model(&path);
                std::fs::remove_file(path)?;
                let (mut inference, _, archived) = restored?;
                assert_eq!(archived, context);
                assert_eq!(
                    inference.evaluate_declarative_suffix(&sequence, 2, archived)?,
                    expected
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn addressed_associative_training_archive_replays_next_update() -> TokenResult<()> {
        use nerva::framework::mechanism::AssociationProjectionShape;
        let tokenizer = crate::Tokenizer::from_text("abcdef");
        let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams {
            memory: 0.3,
            ..ContinuousParams::default()
        })?;
        let width = NonZeroUsize::new(model.config().readout_width).unwrap();
        let shape = AssociationProjectionShape {
            input: width,
            output: NonZeroUsize::new(2).unwrap(),
        };
        let coefficients = shape.coefficient_count()?;
        let key = LinearAssociationProjection::new(
            shape,
            (0..coefficients)
                .map(|i| (i % 5) as f32 * 0.2 - 0.3)
                .collect(),
        )?;
        let query = LinearAssociationProjection::new(
            shape,
            (0..coefficients)
                .map(|i| (i % 7) as f32 * 0.1 - 0.2)
                .collect(),
        )?;
        let mut readout = AddressedAssociativeReadout {
            options: AssociativeReadout {
                retention: 0.9,
                mix: 0.5,
                write_rule: crate::AssociativeWriteRule::Delta,
            },
            addresses: AssociativeAddresses::Linear {
                key,
                query: Some(query),
            },
            gate: Some(AssociativeWriteGate {
                weights: vec![0.1; width.get()],
                bias: 0.0,
            }),
        };
        let rates = AssociativeTrainingRates {
            retention: Some(Sgd::new(0.1)?),
            addresses: Some(Sgd::new(0.2)?),
            gate: Some(Sgd::new(0.3)?),
        };
        let first = [vec![0, 5, 1, 4, 2]];
        let second = [vec![5, 0, 4, 1, 3]];
        let limit = NonZeroUsize::new(4).unwrap();
        model.train_batch_with_addressed_associative_memory_on_suffix(
            &first,
            &mut readout,
            rates,
            limit,
            2,
        )?;
        let path = std::env::temp_dir().join(format!(
            "nerva-addressed-training-{}.nt",
            std::process::id()
        ));
        let context = DeclarativeReadout::AddressedAssociative(readout.clone());
        crate::save_declarative_training_file(&mut model, &tokenizer, &context, &path)?;
        let restored = crate::load_declarative_training_file(&path);
        std::fs::remove_file(path)?;
        let (mut resumed, _, context) = restored?;
        let DeclarativeReadout::AddressedAssociative(mut resumed_readout) = context else {
            unreachable!();
        };
        assert_eq!(resumed_readout, readout);
        let expected = model.train_batch_with_addressed_associative_memory_on_suffix(
            &second,
            &mut readout,
            rates,
            limit,
            2,
        )?;
        assert_eq!(
            resumed.train_batch_with_addressed_associative_memory_on_suffix(
                &second,
                &mut resumed_readout,
                rates,
                limit,
                2
            )?,
            expected
        );
        assert_eq!(resumed_readout, readout);
        assert_eq!(model.host_values(), resumed.host_values());
        assert_eq!(
            model.evaluate_addressed_associative_memory_suffix(&second[0], readout, 2)?,
            resumed.evaluate_addressed_associative_memory_suffix(&second[0], resumed_readout, 2)?
        );
        Ok(())
    }

    #[test]
    fn learned_associative_gate_matches_native_and_declarative_sessions() -> TokenResult<()> {
        let mut model = TokenModel::new(6, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams {
            memory: 0.2,
            ..ContinuousParams::default()
        })?;
        let mut readout = GatedAssociativeReadout {
            options: AssociativeReadout {
                retention: 0.9,
                mix: 0.5,
                write_rule: crate::AssociativeWriteRule::Delta,
            },
            key_projection: NonZeroUsize::MIN.into(),
            gate: AssociativeWriteGate {
                weights: vec![0.0; model.config().readout_width],
                bias: 0.0,
            },
        };
        let initial_gate = readout.gate.clone();
        let sequences = [vec![0, 1, 2, 0, 1], vec![3, 5, 2, 3, 5]];
        let delta = 0.01;
        let mut bias_gradient = 0.0;
        let mut weight_gradient = 0.0;
        for sequence in &sequences {
            for (coefficient, gradient) in [(0, &mut weight_gradient), (1, &mut bias_gradient)] {
                let mut plus = readout.clone();
                let mut minus = readout.clone();
                if coefficient == 0 {
                    plus.gate.weights[0] += delta;
                    minus.gate.weights[0] -= delta;
                } else {
                    plus.gate.bias += delta;
                    minus.gate.bias -= delta;
                }
                let plus = model
                    .evaluate_gated_associative_memory_suffix(sequence, plus, 2)?
                    .0
                    .loss;
                let minus = model
                    .evaluate_gated_associative_memory_suffix(sequence, minus, 2)?
                    .0
                    .loss;
                *gradient += (plus - minus) / (4.0 * delta);
            }
        }
        let gate_optimizer = Sgd::new(0.2)?;
        let report = model.train_batch_with_gated_associative_memory_on_suffix(
            &sequences,
            &mut readout,
            None,
            Some(gate_optimizer),
            NonZeroUsize::new(4).unwrap(),
            2,
        )?;
        assert_eq!(report.tokens, 4);
        assert_eq!(readout.options.retention, 0.9);
        assert_ne!(readout.gate, initial_gate);
        for (updated, expected) in [
            (readout.gate.bias, bias_gradient),
            (readout.gate.weights[0], weight_gradient),
        ] {
            let actual = -updated / gate_optimizer.learning_rate;
            assert!((actual - expected).abs() < 0.0002, "{actual} vs {expected}");
        }
        let expected =
            model.evaluate_gated_associative_memory_suffix(&sequences[0], readout.clone(), 2)?;
        let context = DeclarativeReadout::GatedAssociative(readout);
        assert_eq!(
            model.evaluate_declarative_suffix(&sequences[0], 2, context.clone())?,
            expected
        );
        {
            let DeclarativeReadout::GatedAssociative(options) = context.clone() else {
                unreachable!()
            };
            let mut session = model.gated_associative_memory_session(options)?;
            let first = session.forward(0)?;
            session.forward(1)?;
            session.reset()?;
            assert_eq!(session.forward(0)?, first);
        }

        #[cfg(feature = "checkpoint")]
        {
            let tokenizer = crate::Tokenizer::from_text("abcdef");
            let path = std::env::temp_dir()
                .join(format!("nerva-gated-association-{}.nt", std::process::id()));
            crate::export_declarative_model(&mut model, &tokenizer, &context, &path)?;
            let restored = crate::load_declarative_model(&path);
            std::fs::remove_file(path)?;
            let (mut inference, _, archived) = restored?;
            assert_eq!(archived, context);
            assert_eq!(
                inference.evaluate_declarative_suffix(&sequences[0], 2, archived)?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn shifted_write_key_routes_feature_gradients_to_the_previous_token() -> TokenResult<()> {
        use nerva::framework::mechanism::{AssociationProjectionShape, AssociationWriteGradients};

        let width = NonZeroUsize::new(2).unwrap();
        let shape = AssociationProjectionShape { input: width, output: width };
        let key = LinearAssociationProjection::new(shape, vec![0.4, -0.3, 0.8, 0.2])?;
        let separate_query = LinearAssociationProjection::new(shape, vec![0.6, 0.4, -0.2, 0.7])?;
        let features = [[0.35, -0.6], [0.2, 0.9]];
        let gradient = AssociativeGradients {
            query: vec![0.4, -0.1],
            previous_state: vec![],
            write: Some(AssociationWriteGradients {
                key: vec![-0.2, 0.3], value: vec![0.5, -0.6], retention: 0.0,
            }),
        };
        let dot = |left: &[f32], right: &[f32]| {
            left.iter().zip(right).map(|(&l, &r)| f64::from(l) * f64::from(r)).sum::<f64>()
        };
        for query in [None, Some(separate_query.clone())] {
            let addresses = AssociativeAddresses::Linear { key: key.clone(), query: query.clone() };
            let project = |input: &[[f32; 2]; 2]| -> TokenResult<ProjectedAssociation> {
                let mut projected = associative_input(&input[1], &addresses, true)?;
                projected.replace_write_key(&key, &input[0])?;
                Ok(projected)
            };
            let objective = |input: &[[f32; 2]; 2]| -> TokenResult<f64> {
                let association = project(input)?.input.association;
                let entry = association.write.unwrap();
                let write = gradient.write.as_ref().unwrap();
                Ok(dot(&association.query, &gradient.query)
                    + dot(&entry.key, &write.key) + dot(&entry.value, &write.value))
            };
            let mut previous_seed = [0.0; 2];
            let mut current_seed = [0.0; 2];
            add_address_seed(
                &mut current_seed, &features[1], &project(&features)?, &gradient, &key,
                query.as_ref(), Some((&mut previous_seed, &features[0])), None,
            )?;
            for (position, seeds) in [previous_seed, current_seed].into_iter().enumerate() {
                for (coordinate, analytic) in seeds.into_iter().enumerate() {
                    let (mut plus, mut minus) = (features, features);
                    plus[position][coordinate] += 0.001;
                    minus[position][coordinate] -= 0.001;
                    let numeric = (objective(&plus)? - objective(&minus)?)
                        / f64::from(plus[position][coordinate] - minus[position][coordinate]);
                    assert!((numeric - f64::from(analytic)).abs() < 0.0001,
                            "position {position}, coordinate {coordinate}: {numeric} vs {analytic}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn associative_projection_pullback_matches_centered_differences() {
        use nerva::framework::mechanism::AssociationWriteGradients;

        let features = [0.5, -0.3, 0.8];
        let dot = |x: &[f32], y: &[f32]| {
            assert_eq!(x.len(), y.len());
            x.iter()
                .zip(y)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        for projection in [
            AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN),
            AssociativeKeyProjection::BlockMean(NonZeroUsize::new(2).unwrap()),
            AssociativeKeyProjection::BlockMean(NonZeroUsize::new(4).unwrap()),
            AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(2).unwrap()),
            AssociativeKeyProjection::BlockAffine(NonZeroUsize::new(4).unwrap()),
        ] {
            let key_width = projection.encoded_width(features.len());
            let gradient = AssociativeGradients {
                query: [0.4, -0.1, 0.8][..key_width].to_vec(),
                previous_state: vec![],
                write: Some(AssociationWriteGradients {
                    key: [-0.2, 0.3, 0.5][..key_width].to_vec(),
                    value: vec![0.5, -0.6, 0.2],
                    retention: 0.0,
                }),
            };
            let mut analytic = [0.0; 3];
            add_associative_seed(
                &mut analytic,
                &associative_input(&features, &AssociativeAddresses::Block(projection), true)
                    .unwrap(),
                &gradient,
                projection,
            )
            .unwrap();
            let objective = |features: &[f32]| {
                let input =
                    associative_input(features, &AssociativeAddresses::Block(projection), true)
                        .unwrap()
                        .input;
                let association = input.association.write.unwrap();
                let write = gradient.write.as_ref().unwrap();
                dot(&input.association.query, &gradient.query)
                    + dot(&association.key, &write.key)
                    + dot(&association.value, &write.value)
            };
            for (index, analytic) in analytic.into_iter().enumerate() {
                let (mut plus, mut minus) = (features, features);
                plus[index] += 0.001;
                minus[index] -= 0.001;
                let numeric =
                    (objective(&plus) - objective(&minus)) / f64::from(plus[index] - minus[index]);
                assert!((numeric - f64::from(analytic)).abs() < 0.0001);
            }
        }
    }

    #[test]
    fn memory_training_updates_readout_and_retention_but_keeps_backbone_frozen() -> TokenResult<()>
    {
        let config = TokenConfig {
            seed: 7,
            ..TokenConfig::default()
        };
        let mut model = TokenModel::new(8, config)?;
        let sequences = [vec![1, 2, 1, 2, 1]];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let original_retention = options.retentions.clone();
        let original_head = model.head.clone();
        let original_embedding = model.embedding.clone();
        let optimizer = || {
            ParameterBuffers::from_execution(
                model.execution.network(),
                model.execution.edges(),
                &model.routing,
            )
        };
        let original_graph = optimizer()?;
        let initial_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        let rate = Sgd::new(0.1)?;
        assert!(
            model
                .train_readout_with_memory(&sequences, &mut options, rate, NonZeroUsize::MIN)
                .is_err()
        );
        assert_eq!(model.head, original_head);
        assert_eq!(options.retentions, original_retention);

        let limit = NonZeroUsize::new(4).unwrap();
        for _ in 0..8 {
            model.train_readout_with_memory(&sequences, &mut options, rate, limit)?;
        }
        let final_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        assert!(final_loss < initial_loss);
        assert_ne!(model.head, original_head);
        assert_ne!(options.retentions, original_retention);
        assert!(
            options
                .retentions
                .iter()
                .all(|value| (0.0..=1.0).contains(value))
        );
        assert_eq!(model.embedding, original_embedding);
        assert_eq!(
            original_graph,
            ParameterBuffers::from_execution(
                model.execution.network(),
                model.execution.edges(),
                &model.routing
            )?
        );
        assert!(
            model.host_optimizer.parameter_updates()[..model.embedding.len()]
                .iter()
                .all(|count| *count == 0)
        );
        Ok(())
    }

    #[test]
    fn token_loss_retention_gradient_matches_centered_differences() -> TokenResult<()> {
        let mut model = TokenModel::new(8, TokenConfig::default())?;
        let sequence = vec![1, 2, 1, 2, 1];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let mut expected = Vec::new();
        let delta = 0.002;
        for index in 0..options.retentions.len() {
            let mut plus = options.clone();
            let mut minus = options.clone();
            plus.retentions[index] += delta;
            minus.retentions[index] -= delta;
            let plus = model.evaluate_with_memory(&sequence, plus)?.loss;
            let minus = model.evaluate_with_memory(&sequence, minus)?.loss;
            expected.push((plus - minus) / (2.0 * delta));
        }
        let previous = options.retentions.clone();
        let rate = Sgd::new(0.1)?;
        model.train_readout_with_memory(
            &[sequence],
            &mut options,
            rate,
            NonZeroUsize::new(4).unwrap(),
        )?;
        for ((old, &new), numeric) in previous.into_iter().zip(&options.retentions).zip(expected) {
            let analytic = (old - new) / rate.learning_rate;
            assert!(
                (analytic - numeric).abs() < 0.0002,
                "{analytic} != {numeric}"
            );
        }
        Ok(())
    }

    #[test]
    fn zero_mix_joint_training_matches_existing_sequence_bptt() -> TokenResult<()> {
        let mut baseline = TokenModel::new(8, TokenConfig::default())?;
        baseline.use_continuous_backbone(ContinuousParams::default())?;
        let mut contextual = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
        let sequences = [vec![1, 2, 1, 3, 5]];
        let mut options = MultiScaleReadout {
            mix: 0.0,
            retentions: vec![0.25, 0.75],
        };
        let report = baseline.train_batch_through_sequence(&sequences, None, None)?;
        let observed = contextual.train_batch_with_memory(
            &sequences,
            &mut options,
            Sgd::new(0.1)?,
            NonZeroUsize::new(4).unwrap(),
        )?;
        assert_eq!(report, observed);
        assert_eq!(contextual.host_values(), baseline.host_values());
        assert_eq!(contextual.execution.network(), baseline.execution.network());
        assert_eq!(
            contextual.execution.continuous_params(),
            baseline.execution.continuous_params()
        );
        assert_eq!(options.retentions, [0.25, 0.75]);
        Ok(())
    }

    #[test]
    fn joint_training_updates_graph_and_memory_without_editing_topology() -> TokenResult<()> {
        let mut model = TokenModel::new(8, TokenConfig::default())?;
        model.use_continuous_backbone(ContinuousParams::default())?;
        let sequences = [vec![1, 2, 3, 1, 2]];
        let mut options = MultiScaleReadout {
            mix: 0.6,
            retentions: vec![0.25, 0.75],
        };
        let head = model.head.clone();
        let embeddings = model.embedding.clone();
        let ids = model.execution.edges().synapse_ids().to_vec();
        let before = ParameterBuffers::from_execution(
            model.execution.network(),
            model.execution.edges(),
            &model.routing,
        )?;
        let limit = NonZeroUsize::new(4).unwrap();
        let rate = Sgd::new(0.1)?;
        let initial_loss = model
            .evaluate_with_memory(&sequences[0], options.clone())?
            .loss;
        for _ in 0..6 {
            model.train_batch_with_memory(&sequences, &mut options, rate, limit)?;
        }
        let after = ParameterBuffers::from_execution(
            model.execution.network(),
            model.execution.edges(),
            &model.routing,
        )?;
        assert_ne!(before, after);
        assert_ne!(head, model.head);
        assert_ne!(embeddings, model.embedding);
        assert_ne!(options.retentions, [0.25, 0.75]);
        assert_eq!(model.execution.edges().synapse_ids(), ids);
        let final_loss = model.evaluate_with_memory(&sequences[0], options)?.loss;
        assert!(final_loss < initial_loss);
        Ok(())
    }

    #[test]
    fn disabled_memory_suffix_matches_the_existing_suffix_trainer() -> TokenResult<()> {
        let mut baseline = TokenModel::new(8, TokenConfig::default())?;
        baseline.use_continuous_backbone(ContinuousParams::default())?;
        let mut contextual = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
        let sequences = [vec![1, 2, 1, 3, 5]];
        let mut options = MultiScaleReadout {
            mix: 0.0,
            retentions: vec![0.25],
        };
        let report = baseline.train_batch_supervised_suffix(&sequences, 2)?;
        let observed = contextual.train_batch_with_memory_on_suffix(
            &sequences,
            &mut options,
            Sgd::new(0.1)?,
            NonZeroUsize::new(4).unwrap(),
            2,
        )?;
        assert_eq!(report.tokens, 2);
        assert_eq!(report, observed);
        assert_eq!(contextual.host_values(), baseline.host_values());
        assert_eq!(contextual.execution.network(), baseline.execution.network());
        assert_eq!(
            contextual.execution.continuous_params(),
            baseline.execution.continuous_params()
        );
        let (evaluation, correct) = contextual.evaluate_memory_suffix(&sequences[0], options, 2)?;
        assert_eq!(evaluation.tokens, 2);
        assert!(correct <= evaluation.tokens);
        Ok(())
    }
}
