//! Direct ports over the same continuous graph, Fast tape and phase scheduler.
use super::*;
use nerva::core::Neuron;
use nerva::development::ActivityFormation;
use nerva::math::Position3D;

mod inference;
pub use inference::{FrozenGroup, NeuralTokenInference};
#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod period_tests;
mod regions;
#[cfg(test)]
mod sensitivity_tests;
mod session;
mod size;
pub use regions::RegionalContacts;
pub use session::{NeuralTokenPoint, NeuralTokenSession};
pub use size::NeuralTokenSize;

const TICKS: usize = 4;
const INHIBITORY_PERIOD: usize = 5;

/// Shared physical and learning parameters. None of these values depends on
/// the token identity. The decoder applies softmax to activity / temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeuralTokenConfig {
    pub input_amplitude: f32,
    pub temperature: f32,
    pub learning_rate: f32,
    pub seed: u64,
}

impl Default for NeuralTokenConfig {
    fn default() -> Self {
        Self {
            input_amplitude: 0.9,
            temperature: 0.125,
            learning_rate: 0.001,
            seed: 13501,
        }
    }
}

/// Sensitivities of a single final next-token loss on a direct graph.
/// Entries refer to one event occurrence, including repeated uses of a port.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NeuralTokenSensitivity {
    /// L2 norm at the event's final activity, including same-tick local writes.
    pub activity: f64,
    /// L2 norm at the post-write edge traces on that tick.
    pub trace: f64,
    /// L2 norm at the slow state carried to later ticks, holding the current
    /// activity fixed. Zero when no slow state exists or no later ticks remain.
    pub carried_slow: f64,
    /// Signed derivative per unit of drive on the active input, summed
    /// across all ticks for this occurrence.
    pub amplitude: f64,
    /// Derivative at zero when interpolating this event's drive toward the
    /// corresponding contrast token. Includes the native input amplitude.
    pub toward_contrast: f64,
}

/// Optional supervision and phase-controlled plasticity for a direct batch.
/// The default runs the ordinary CPU next-token objective.
#[derive(Default)]
pub struct NeuralBatchConfig<'a> {
    /// Record trajectories and derivatives on this GPU. Consecutive
    /// sequences of the same length share a recording. A contrastive
    /// pair or square must fit inside one such recording.
    #[cfg(feature = "cuda")]
    pub device: Option<&'a CudaCompute>,
    /// One weight per prediction. Their sum normalizes the language loss.
    /// The local rule and formation observer still see every transition.
    pub weights: Option<&'a [Vec<u32>]>,
    pub growth: Option<GradientGrowth>,
    pub pruning: Option<GradientPruning>,
    pub local: Option<LocalOja>,
    /// Collect evidence without automatically installing new connections.
    pub formation: Option<&'a mut ActivityFormation>,
}

/// Training-only objective for coherent direct outputs from rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputHomeostasis {
    /// Multiplier of half the mean squared centered resting logit. A zero
    /// multiplier still executes the same silent Fast trajectory.
    pub strength: f32,
    /// Number of consecutive Fast ticks without external drive from reset.
    pub ticks: usize,
}

/// Graph weights, phase progress and optimizer, with the original port order.
/// Restoring a training checkpoint starts at a fresh sequence boundary.
#[derive(Clone, Debug)]
pub struct NeuralTokenCheckpoint(TokenTrainingCheckpoint);

/// Token input and output are graph ports. The public training surface only
/// exposes the native Fast objectives on this architecture.
pub struct NeuralTokenModel {
    pub(super) inner: TokenModel,
}

fn inhibitory(i: usize, ports: usize) -> bool {
    i >= ports && (i - ports) % INHIBITORY_PERIOD == INHIBITORY_PERIOD - 1
}

fn seed_cells(neurons: usize, ports: usize) -> TokenResult<Network> {
    let cell = nerva::config::NeuronConfig::default();
    let mut network = Network::new();
    for i in 0..neurons {
        network.add_neuron(Neuron::new(
            NeuronId(i as u64),
            Position3D::new((i % 1024) as f32, (i / 1024) as f32, 0.0),
            if inhibitory(i, ports) {
                Polarity::Inhibitory
            } else {
                Polarity::Excitatory
            },
            None,
            cell,
            SimTime::ZERO,
        )?)?;
    }
    Ok(network)
}

impl NeuralTokenModel {
    /// Build a deterministic sparse seed graph with graph feedback from every
    /// output. Groups identify ports; the token and output assignments never
    /// specify a path from any particular input token to any particular output.
    pub fn from_size(
        neurons: usize,
        vocab: usize,
        degree: usize,
        options: NeuralTokenConfig,
    ) -> TokenResult<Self> {
        let (network, inputs, outputs) = Self::seed_graph(neurons, vocab, degree, options.seed)?;
        Self::from_network(network, inputs, outputs, options)
    }

    /// Import any compatible graph. The two ordered port lists must be
    /// disjoint and contain one live neuron per token. No topology is imposed.
    pub fn from_network(
        network: Network,
        input_ids: Vec<NeuronId>,
        output_ids: Vec<NeuronId>,
        options: NeuralTokenConfig,
    ) -> TokenResult<Self> {
        Self::from_network_with_period(network, input_ids, output_ids, options, TICKS as u32)
    }

    /// Keep a fixed input neuron active for `ticks_per_token` physical steps.
    /// The output observes the final step. Recurrent state, traces and local
    /// release history continue across observations. The period is stored in
    /// the graph's ordinary execution configuration and in its checkpoints.
    pub fn from_network_with_period(
        network: Network,
        input_ids: Vec<NeuronId>,
        output_ids: Vec<NeuronId>,
        options: NeuralTokenConfig,
        ticks_per_token: u32,
    ) -> TokenResult<Self> {
        Self::from_network_with_routing(
            network,
            input_ids,
            output_ids,
            options,
            ticks_per_token,
            TokenConfig::default().routing,
        )
    }

    /// Use a fixed presynaptic transfer x · sigmoid(bias + gain · x).
    /// Sparse routing suppresses transmission below a fixed sigmoid threshold.
    /// The graph checkpoint holds these shared constants. No additional
    /// trainable per-token parameters are allocated.
    pub fn from_network_with_routing(
        network: Network,
        input_ids: Vec<NeuronId>,
        output_ids: Vec<NeuronId>,
        options: NeuralTokenConfig,
        ticks_per_token: u32,
        routing: RoutingConfig,
    ) -> TokenResult<Self> {
        if routing.fixed_source_gate().is_none() {
            return Err("direct training requires fixed source routing".into());
        }
        let vocab = input_ids.len();
        if !options.input_amplitude.is_finite()
            || options.input_amplitude <= 0.0
            || !valid_temperature(options.temperature)
        {
            return Err("invalid direct ports, temperature or input amplitude".into());
        }
        let ports = nerva::ports::TokenPorts::new(&network, input_ids, output_ids)?;
        let (input_ids, output_ids) = ports.into_lists();
        network.validate_indices()?;
        let config = TokenConfig {
            embedding_dim: vocab,
            readout_width: vocab,
            hidden_width: network.neuron_count().saturating_sub(2 * vocab).max(1),
            steps: ticks_per_token,
            routing,
            backbone_learning_rate: options.learning_rate,
            calibrate_readout: false,
            readout_scale: options.temperature,
            calibration_tokens: 2,
            seed: options.seed,
            ..TokenConfig::default()
        };
        config.validate()?;
        if network
            .synapses()
            .any(|edge| edge.weight().get() > config.max_weight)
        {
            return Err("a direct graph weight exceeds the supported magnitude".into());
        }
        let params = ContinuousParams {
            memory: 0.3,
            ..ContinuousParams::default()
        };
        let inner = TokenModel::initialize(
            vocab,
            config,
            network,
            input_ids,
            output_ids,
            Some(ContinuousStart::Direct {
                params,
                external_amplitude: options.input_amplitude,
            }),
        )?;
        Ok(Self { inner })
    }

    /// The common seed graph is also available for controlled matrix baselines.
    /// Inputs and outputs connect to the interior; outputs receive at least
    /// one excitatory predecessor. Remaining targets are sampled without a
    /// ring or locality assumption. Every cell starts with exactly `degree`
    /// outgoing edges.
    pub fn seed_graph(
        neurons: usize,
        vocab: usize,
        degree: usize,
        seed: u64,
    ) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
        NeuralTokenSize {
            neurons,
            vocabulary_size: vocab,
            degree,
            cell_biases: false,
        }
        .validate()?;
        let ports = 2 * vocab;
        let core = neurons - ports;
        let excitatory = core - core / INHIBITORY_PERIOD;
        let mut network = seed_cells(neurons, ports)?;
        let mut rng = SplitMix64::new(seed);
        let mut order: Vec<_> = (ports..neurons)
            .filter(|&i| !inhibitory(i, ports))
            .collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let mut rank = vec![excitatory; core];
        for (r, i) in order.into_iter().enumerate() {
            rank[i - ports] = r;
        }
        let mut targets = Vec::with_capacity(degree);
        let span = 0.9 / degree as f32;
        for source in 0..neurons {
            targets.clear();
            if source >= ports {
                let r = rank[source - ports];
                if r < excitatory {
                    targets.extend((r..vocab).step_by(excitatory).map(|id| vocab + id));
                }
            }
            let first = if source < ports { ports } else { vocab };
            while targets.len() < degree {
                let target = first + (rng.next_u64() % (neurons - first) as u64) as usize;
                if target != source && !targets.contains(&target) {
                    targets.push(target);
                }
            }
            for (offset, &target) in targets.iter().enumerate() {
                network.add_synapse(Synapse::new(
                    SynapseId((source * degree + offset + 1) as u64),
                    NeuronId(source as u64),
                    NeuronId(target as u64),
                    Weight::new(rng.range(0.35 * span, span))?,
                    1,
                    true,
                )?)?;
            }
        }
        Ok((
            network,
            (0..vocab).map(|i| NeuronId(i as u64)).collect(),
            (vocab..ports).map(|i| NeuronId(i as u64)).collect(),
        ))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    pub fn ticks_per_token(&self) -> u32 {
        self.inner.config.steps
    }

    pub fn input_ids(&self) -> &[NeuronId] {
        self.inner.input_ids()
    }
    pub fn output_ids(&self) -> &[NeuronId] {
        &self.inner.readout_ids
    }
    pub fn execution(&self) -> &IterativeExecution {
        self.inner.execution()
    }
    pub fn temperature(&self) -> f32 {
        self.inner.readout_scale
    }
    /// Maximum sum of incoming synaptic magnitudes at a cell, including
    /// any adjustment of the initial bound after structural changes.
    pub fn weight_budget(&self) -> f32 {
        self.inner.weight_budget()
    }

    pub fn input_amplitude(&self) -> f32 {
        self.inner.embedding_scale
    }

    /// Use the framework's shared state- and input-dependent update at
    /// every cell, including the ports. Its three coefficients learn at
    /// the graph rate, independently of local synaptic trace writes.
    pub fn initialize_update_gate(
        &mut self,
        gate: nerva::core::gated::UpdateGate,
    ) -> TokenResult<()> {
        if self.inner.graph_optimizer.steps() != 0 {
            return Err("cannot replace cell gate with active optimizer history".into());
        }
        let mut params = self.execution().continuous_params().unwrap();
        params.gate = Some(gate);
        self.inner.execution.set_continuous_params(params)?;
        Ok(())
    }

    /// Enable the framework's second state before fitting this direct graph.
    /// The shared retention, input gain and coupling learn from the same
    /// trajectory as the fast state. The optimizer projects retention onto
    /// [0,1] and never couples it to the input gain.
    pub fn initialize_slow_state(
        &mut self,
        slow: nerva::core::continuous::SlowState,
    ) -> TokenResult<()> {
        if self.inner.graph_optimizer.steps() != 0
            || !(0.0..=1.0).contains(&slow.retention)
            || !slow.input_gain.is_finite()
            || !slow.coupling.is_finite()
        {
            return Err("expected finite initial slow coefficients and retention in [0,1]".into());
        }
        let mut params = self.execution().continuous_params().unwrap();
        params.slow = Some(slow);
        self.inner.execution.set_continuous_params(params)?;
        Ok(())
    }

    /// Optimize an intrinsic current offset on each cell with the graph
    /// learning rate. Offsets act before the activation and affect recurrent
    /// transmission, including on output cells. Existing offsets are kept.
    pub fn enable_trainable_cell_biases(&mut self) -> TokenResult<()> {
        let mut offsets = self.execution().continuous_bias_offsets().clone();
        for &id in self.execution().neuron_ids() {
            offsets.entry(id).or_insert(0.0);
        }
        self.inner.use_trainable_bias_offsets(offsets)
    }

    /// Initialize intrinsic currents by stable neuron identity before
    /// optimization. Each offset acts at every tick before activation,
    /// including on feedback paths. Unlisted cells retain the shared bias.
    /// This replaces any previous offsets and allocates no output matrix.
    pub fn initialize_cell_biases(&mut self, offsets: BTreeMap<NeuronId, f32>) -> TokenResult<()> {
        if self.inner.graph_optimizer.steps() != 0 {
            return Err("cannot replace cell biases with active optimizer history".into());
        }
        self.inner.use_trainable_bias_offsets(offsets)
    }

    /// Set each cell's own coefficient on its previous activity, before tanh.
    /// The common coefficient is then frozen. The offsets train with the
    /// graph learning rate and newborn cells start at the common coefficient.
    /// These are recurrent connections, not slow-state decay probabilities.
    pub fn set_trainable_cell_memory(
        &mut self,
        mut factor: impl FnMut(NeuronId) -> f32,
    ) -> TokenResult<()> {
        if self.inner.cell_training.is_some() && self.inner.graph_optimizer.steps() != 0 {
            return Err("cannot replace cell memory with active optimizer history".into());
        }
        let base = self.execution().continuous_params().unwrap().memory;
        let offsets = self
            .execution()
            .neuron_ids()
            .iter()
            .map(|&id| (id, factor(id) - base))
            .collect();
        self.inner.use_trainable_memory_offsets(offsets)
    }

    pub fn trainable_cell_biases(&self) -> usize {
        self.execution().continuous_bias_offsets().len()
    }

    /// Stored port identities and their resolved graph rows, excluding the
    /// graph and its runtime. There are no input or output weight matrices.
    pub fn port_bytes(&self) -> usize {
        (self.inner.input_ids.len() + self.inner.readout_ids.len())
            * std::mem::size_of::<NeuronId>()
            + (self.inner.input_rows.len() + self.inner.readout_rows.len())
                * std::mem::size_of::<usize>()
    }

    pub fn reset_state(&mut self) -> TokenResult<()> {
        self.inner.reset_state()
    }
    pub fn clear_synaptic_trace(&mut self) {
        self.inner.clear_synaptic_trace()
    }

    pub fn activity_stream(
        &mut self,
        pulse: &[f32],
        rule: ActivityTrace,
    ) -> TokenResult<EventStream<'_>> {
        self.inner.activity_stream(pulse, rule)
    }

    pub fn evaluate_activity_language(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.inner.evaluate_activity_language(rule, sequences)
    }

    pub fn evaluate_activity_language_observed(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        observe: impl FnMut(usize, usize, &TokenStep),
    ) -> TokenResult<SequenceReport> {
        self.inner
            .evaluate_activity_language_observed(rule, sequences, observe)
    }

    pub fn train_activity_language(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.inner.train_activity_language(rule, sequences)
    }

    /// Train normal next-token prediction and penalize resting output
    /// differences in an independent silent trajectory once per update.
    /// The report measures only the mean next-token loss in nats. Generation
    /// uses the ordinary output activities.
    pub fn train_activity_language_homeostatic(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        homeostasis: OutputHomeostasis,
    ) -> TokenResult<SequenceReport> {
        self.inner
            .train_activity_language_homeostatic(rule, sequences, None, homeostasis)
    }

    /// Combine weighted next-token supervision with the silent objective.
    /// Each sequence has one weight per next-token target. Their sum
    /// normalizes the language loss. The silent coefficient stays fixed.
    pub fn train_activity_language_homeostatic_weighted(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: &[Vec<u32>],
        homeostasis: OutputHomeostasis,
    ) -> TokenResult<SequenceReport> {
        self.inner
            .train_activity_language_homeostatic(rule, sequences, Some(weights), homeostasis)
    }

    pub fn train_activity_language_weighted(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: &[Vec<u32>],
    ) -> TokenResult<SequenceReport> {
        self.inner
            .train_activity_language_weighted(rule, sequences, weights)
    }

    pub fn train_activity_language_paired(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        target_position: usize,
        weight: u32,
        temperature: f32,
    ) -> TokenResult<SequenceReport> {
        self.inner.train_activity_language_paired(
            rule,
            sequences,
            target_position,
            weight,
            temperature,
        )
    }

    /// Route structure and plasticity through the existing NERVA phase policy.
    /// A scheduler is required when the caller proposes structural changes.
    pub fn train_activity_language_with_structure(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        growth: Option<GradientGrowth>,
        pruning: Option<GradientPruning>,
        local: Option<LocalOja>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_activity_language_batch(
            rule,
            sequences,
            NeuralBatchConfig {
                growth,
                pruning,
                local,
                ..Default::default()
            },
        )
    }

    pub fn use_phase_scheduler(&mut self, scheduler: PhaseScheduler) {
        self.inner.use_phase_scheduler(scheduler);
    }

    /// Install new, locally selected contacts between sessions. A successful
    /// install consumes the observation window. Fixed topology and inference
    /// reject formation. Weight budget grows only as needed for the new inputs.
    pub fn form_activity_synapses(
        &mut self,
        formation: &mut ActivityFormation,
    ) -> TokenResult<usize> {
        let inner = &mut self.inner;
        if inner.inference {
            return Err("synapse formation requires development or consolidation".into());
        }
        #[cfg(feature = "cuda")]
        if inner.cuda.is_some() {
            return Err("synapse formation currently requires the CPU Fast backend".into());
        }

        let mut limit = formation.contact_budget();
        if let Some(settings) = inner.phase_settings() {
            if settings.synapse_formation == PlasticityLevel::Off
                || settings.topology == TopologyMode::Fixed
                || inner.phase_scheduler().map(PhaseScheduler::phase)
                    == Some(TrainingPhase::FineTuning)
            {
                return Err("the training phase disallows synapse formation".into());
            }
            if settings.synapse_formation == PlasticityLevel::Reduced
                || settings.topology == TopologyMode::Consolidating
            {
                limit = limit.div_ceil(2);
            }
        }
        let plan = formation.plan(&inner.execution, inner.identity_maxima.1, limit)?;
        let Some(last) = plan.synapses.last() else {
            return Ok(0);
        };
        if plan
            .synapses
            .iter()
            .any(|edge| edge.weight().get() > inner.config.max_weight)
        {
            return Err("formed weight exceeds the backbone weight bound".into());
        }

        let network = plan.network_after(inner.execution.network())?;
        let edges = EdgeTable::from_network(
            &network,
            inner.execution.config().decay_length,
            inner.execution.channel_overrides(),
        )?;
        let required = incoming_weight_sums(&network, &edges)?;
        if !required.is_finite() {
            return Err("formed contacts would exceed the finite incoming weight budget".into());
        }
        let mut optimizer = inner.graph_optimizer.clone();
        optimizer.align(&ParameterBuffers::from_execution(
            &network,
            &edges,
            &inner.routing,
        )?);

        let template = RebuildTemplate::capture(&network, true);
        inner.execution.replace_network(network)?;
        inner.template = template;
        inner.graph_optimizer = optimizer;
        inner.weight_budget = inner.weight_budget.max(required);
        inner.identity_maxima.1 = last.id();
        if let Some(progress) = &mut inner.phase {
            progress.pending_changes = progress.pending_changes.saturating_add(plan.len() as u64);
        }
        formation.clear_window();
        Ok(plan.synapses.len())
    }
    pub fn phase_scheduler(&self) -> Option<&PhaseScheduler> {
        self.inner.phase_scheduler()
    }
    pub fn observe_training_quality(
        &mut self,
        quality: f32,
        budgets: PhaseBudgets,
    ) -> TokenResult<Option<Transition>> {
        self.inner.observe_training_quality(quality, budgets)
    }

    #[cfg(feature = "cuda")]
    pub fn use_cuda(&mut self, ordinal: usize) -> TokenResult<()> {
        self.inner.use_cuda(ordinal)
    }

    #[cfg(feature = "cuda")]
    pub fn use_cuda_with_compact_synapse_aggregation(&mut self, ordinal: usize) -> TokenResult<()> {
        self.inner
            .use_cuda_with_compact_synapse_aggregation(ordinal)
    }

    #[cfg(feature = "cuda")]
    pub fn use_cpu(&mut self) {
        self.inner.use_cpu();
    }

    pub fn training_checkpoint(&self) -> TokenResult<NeuralTokenCheckpoint> {
        Ok(NeuralTokenCheckpoint(self.inner.training_checkpoint()?))
    }

    pub fn from_checkpoint(checkpoint: &NeuralTokenCheckpoint) -> TokenResult<Self> {
        if checkpoint.0.inference {
            return Err("load the frozen graph through NeuralTokenInference".into());
        }
        Ok(Self {
            inner: TokenModel::restore_snapshot(&checkpoint.0, None, true)?,
        })
    }
}

fn valid_temperature(temperature: f32) -> bool {
    temperature.is_finite() && temperature > 0.0 && (2.0_f32 / temperature).is_finite()
}

pub(super) fn valid_checkpoint(c: &TokenTrainingCheckpoint) -> bool {
    c.config.embedding_dim == c.vocab_size
        && c.config.readout_width == c.vocab_size
        && c.config.steps > 0
        && !c.config.calibrate_readout
        && c.continuous.is_some()
        && c.host_optimizer.is_none()
        && c.cell_training.as_ref().is_none_or(|h| h.compatible(c))
        && c.attention_scales.is_none()
        && c.attention_relative_bias.is_empty()
        && valid_temperature(c.readout_scale)
}

#[cfg(feature = "checkpoint")]
impl NeuralTokenCheckpoint {
    const MAGIC: [u8; 8] = *b"NVTNEUR1";
    const TOKENIZED_MAGIC: [u8; 8] = *b"NVTPORT1";

    /// Write a versioned direct-model checkpoint. The ordered tokenizer
    /// vocabulary belongs to the caller, alongside this graph checkpoint.
    pub fn write(&self, mut writer: impl std::io::Write) -> TokenResult<()> {
        self.write_payload(&mut writer, Self::MAGIC, (&self.0, &self.0.bias_offsets))
    }

    pub fn read(reader: impl std::io::Read) -> TokenResult<Self> {
        let ((checkpoint, biases), memory, cells) = Self::read_payload(reader, Self::MAGIC)?;
        Self::with_offsets(checkpoint, biases, memory, cells)
    }

    /// Store the exact lexical token order along with the port identities.
    pub fn write_with_tokenizer(
        &self,
        tokenizer: &crate::Tokenizer,
        mut writer: impl std::io::Write,
    ) -> TokenResult<()> {
        if tokenizer.vocab_size() != self.0.vocab_size {
            return Err("tokenizer vocabulary size differs from the direct ports".into());
        }
        self.write_payload(
            &mut writer,
            Self::TOKENIZED_MAGIC,
            (
                &self.0,
                &self.0.bias_offsets,
                tokenizer.symbols(),
                tokenizer.merges(),
            ),
        )
    }

    pub fn read_with_tokenizer(
        reader: impl std::io::Read,
    ) -> TokenResult<(Self, crate::Tokenizer)> {
        let ((checkpoint, biases, symbols, merges), memory, cells) =
            Self::read_payload(reader, Self::TOKENIZED_MAGIC)?;
        let checkpoint = Self::with_offsets(checkpoint, biases, memory, cells)?;
        let tokenizer = crate::Tokenizer::from_symbols(symbols, merges)?;
        if tokenizer.vocab_size() != checkpoint.0.vocab_size {
            return Err("checkpoint tokenizer and port counts differ".into());
        }
        Ok((checkpoint, tokenizer))
    }

    // Keep the byte-identical v1 payload for shared-memory models. Version 2
    // appends the local recurrent coefficients, keyed by stable neuron id.
    // Version 3 is only needed for training with adaptive cell updates.
    fn write_payload(
        &self,
        mut writer: impl std::io::Write,
        mut magic: [u8; 8],
        payload: impl serde::Serialize,
    ) -> TokenResult<()> {
        if let Some(history) = &self.0.cell_training {
            magic[7] = b'3';
            writer.write_all(&magic)?;
            postcard::to_io(&(payload, &self.0.memory_offsets, history), &mut writer)?;
        } else if self.0.memory_offsets.is_empty() {
            writer.write_all(&magic)?;
            postcard::to_io(&payload, &mut writer)?;
        } else {
            magic[7] = b'2';
            writer.write_all(&magic)?;
            postcard::to_io(&(payload, &self.0.memory_offsets), &mut writer)?;
        }
        writer.flush()?;
        Ok(())
    }

    fn read_payload<T: serde::de::DeserializeOwned>(
        mut reader: impl std::io::Read,
        expected: [u8; 8],
    ) -> TokenResult<(T, BTreeMap<NeuronId, f32>, Option<Box<CellTraining>>)> {
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        if magic[..7] != expected[..7] || !matches!(magic[7], b'1' | b'2' | b'3') {
            return Err("expected a direct neural token checkpoint".into());
        }
        let mut scratch = [0; 64];
        let buffer = (reader, &mut scratch[..]);
        let (payload, (mut reader, _)) = match magic[7] {
            b'1' => {
                let (legacy, rest) = postcard::from_io(buffer)?;
                ((legacy, BTreeMap::new(), None), rest)
            }
            b'2' => {
                let ((payload, memory), rest) = postcard::from_io(buffer)?;
                ((payload, memory, None), rest)
            }
            _ => {
                let ((payload, memory, history), rest) = postcard::from_io(buffer)?;
                ((payload, memory, Some(history)), rest)
            }
        };
        if reader.read(&mut [0])? != 0 {
            return Err("trailing bytes in direct neural token checkpoint".into());
        }
        Ok(payload)
    }

    fn with_offsets(
        mut checkpoint: TokenTrainingCheckpoint,
        biases: BTreeMap<NeuronId, f32>,
        memory: BTreeMap<NeuronId, f32>,
        cells: Option<Box<CellTraining>>,
    ) -> TokenResult<Self> {
        if !memory.is_empty()
            && (memory.len() != checkpoint.topology.neuron_count()
                || memory.iter().any(|(id, offset)| {
                    checkpoint.topology.neuron(*id).is_none()
                        || !checkpoint
                            .continuous
                            .is_some_and(|p| (p.memory + offset).is_finite())
                }))
        {
            return Err("invalid cell memory offsets in direct checkpoint".into());
        }
        checkpoint.bias_offsets = biases;
        checkpoint.memory_offsets = memory;
        checkpoint.cell_training = cells;
        if !valid_checkpoint(&checkpoint) {
            return Err("invalid direct neural token checkpoint payload".into());
        }
        Ok(Self(checkpoint))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SynapticWriteGate;

    pub(super) fn rule() -> TokenResult<ActivityTrace> {
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    #[test]
    fn activity_formation_respects_training_phase_and_survives_the_next_update() -> TokenResult<()>
    {
        use nerva::development::ActivityFormationConfig;
        use nerva::training::TransitionConfig;

        let [a, driver, b, quiet] = [1, 2, 3, 4].map(NeuronId);
        let mut network = Network::new();
        for id in [a, driver, b, quiet] {
            network.add_neuron(Neuron::new(
                id,
                Position3D::ORIGIN,
                Polarity::Excitatory,
                None,
                NeuronConfig::default(),
                SimTime::ZERO,
            )?)?;
        }
        let driver_edge = SynapseId(10);
        network.add_synapse(Synapse::new(
            driver_edge,
            driver,
            b,
            Weight::new(0.4)?,
            1,
            true,
        )?)?;
        let mut model = NeuralTokenModel::from_network(
            network,
            vec![a, driver],
            vec![b, quiet],
            NeuralTokenConfig::default(),
        )?;
        let mut formation = ActivityFormation::new(
            model.execution(),
            &[b],
            ActivityFormationConfig {
                radius: 1.0,
                candidates_per_target: 2,
                min_samples: 8,
                min_covariance: 1e-5,
                max_new_synapses: 1,
                initial_weight: Weight::new(0.15)?,
                delay_us: 1,
            },
        )?;
        let activity = rule()?;
        {
            let mut stream = model.activity_stream(&[1., 1.], activity)?;
            for _ in 0..8 {
                for token in [Some(0), Some(1), None, None, None, None, None, None] {
                    stream.tick(token)?;
                    formation.observe(stream.execution())?;
                }
            }
        }
        let mut scheduler = PhaseScheduler::new(TransitionConfig::default())?;
        scheduler.start_in(TrainingPhase::FineTuning);
        model.use_phase_scheduler(scheduler);
        assert!(model.form_activity_synapses(&mut formation).is_err());
        assert_eq!(model.execution().network().synapse_count(), 1);
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
        let at = model.execution().state().time();
        let state = model.execution().outputs().to_vec();
        assert_eq!(model.form_activity_synapses(&mut formation)?, 1);
        assert_eq!(model.execution().state().time(), at);
        assert_eq!(model.execution().outputs(), state);
        let id = SynapseId(11);
        let edge = model.execution().network().synapse(id).unwrap();
        assert_eq!((edge.pre(), edge.post(), edge.weight().get()), (a, b, 0.15));
        assert_eq!(
            model
                .execution()
                .network()
                .synapse(driver_edge)
                .unwrap()
                .weight()
                .get(),
            0.4
        );
        assert_eq!(model.form_activity_synapses(&mut formation)?, 0);

        let mut restored = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let sequence = [vec![0, 0]];
        let left = model.train_activity_language(activity, &sequence)?;
        let right = restored.train_activity_language(activity, &sequence)?;
        assert_eq!(left.loss, right.loss);
        let weight = |model: &NeuralTokenModel| {
            model
                .execution()
                .network()
                .synapse(id)
                .unwrap()
                .weight()
                .get()
        };
        assert_ne!(weight(&model), 0.15);
        assert_eq!(weight(&model), weight(&restored));
        Ok(())
    }

    #[test]
    fn direct_seed_graph_and_session_preserve_the_port_contract() -> TokenResult<()> {
        let options = NeuralTokenConfig::default();
        let mut model = NeuralTokenModel::from_size(64, 8, 4, options)?;
        assert_eq!(model.execution().state().time(), SimTime::ZERO);
        assert_eq!(model.execution().state().step(), 0);
        assert_eq!(model.inner.host_parameters(), 0);
        assert!(model.inner.host_values().iter().all(|value| *value == 0.));
        assert_eq!(
            model.inner.token_drive(2)?,
            [(model.input_ids()[2], options.input_amplitude)]
        );
        assert_eq!(model.execution().edges().len(), 64 * 4);
        for &output in model.output_ids() {
            let graph = model.execution().network();
            assert!(graph.incoming_synapses(output)?.next().is_some());
            assert!(
                graph
                    .outgoing_synapses(output)?
                    .all(|s| s.post().get() >= 16)
            );
        }
        let mut session = model.session(rule()?)?;
        let first = session.push_token(5)?;
        assert_eq!(first.steps, 4);
        assert_eq!(
            first.logits,
            first
                .features
                .iter()
                .map(|x| x / options.temperature)
                .collect::<Vec<_>>()
        );
        assert!((session.probabilities()?.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert_eq!(session.ticks(), 4);
        let _ = session.greedy_next()?;
        session.tick_without_input()?;
        assert_eq!(session.ticks(), 9);
        Ok(())
    }

    #[test]
    fn formation_observes_training_without_altering_updates_or_linking_examples() -> TokenResult<()>
    {
        use nerva::development::ActivityFormationConfig;
        let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        let candidates = model
            .output_ids()
            .iter()
            .flat_map(|&out| (16..64).map(move |pre| (NeuronId(pre), out)));
        let mut window = ActivityFormation::from_candidates(
            model.execution(),
            candidates,
            ActivityFormationConfig {
                radius: 100.,
                candidates_per_target: 48,
                min_samples: 8,
                min_covariance: 1e-12,
                max_new_synapses: 3,
                initial_weight: Weight::new(0.04)?,
                delay_us: 1,
            },
        )?;
        let batch = [vec![0, 3, 5, 6, 1], vec![2, 1, 5]];
        let activity = rule()?;
        assert!(
            model
                .train_activity_language_observing_formation(
                    activity,
                    &batch,
                    None,
                    None,
                    None,
                    &mut window
                )
                .is_err()
        );
        assert_eq!(window.samples(), 0);
        model.use_phase_scheduler(PhaseScheduler::new(
            nerva::training::TransitionConfig::default(),
        )?);
        let mut reference = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let expected = reference.train_activity_language(activity, &batch)?;
        let (actual, plan) = model.train_activity_language_observing_formation(
            activity,
            &batch,
            None,
            None,
            None,
            &mut window,
        )?;
        assert_eq!(actual, expected);
        assert!(plan.is_empty());
        assert_eq!(window.samples(), 6 * TICKS);
        assert_eq!(
            model.execution().edges().amplitudes(),
            reference.execution().edges().amplitudes()
        );
        assert_eq!(
            model.execution().continuous_params(),
            reference.execution().continuous_params()
        );
        assert!(
            model
                .train_activity_language_observing_formation(
                    activity,
                    &[vec![0, 8]],
                    None,
                    None,
                    None,
                    &mut window
                )
                .is_err()
        );
        assert_eq!(window.samples(), 6 * TICKS);
        let before = model.execution().edges().len();
        let added = model.form_activity_synapses(&mut window)?;
        assert!((1..=3).contains(&added));
        assert_eq!(model.execution().edges().len(), before + added);
        assert_eq!(window.samples(), 0);
        model.train_activity_language(activity, &batch)?;
        Ok(())
    }

    #[test]
    fn direct_checkpoint_preserves_optimizer_phase_and_next_update() -> TokenResult<()> {
        let mut model = NeuralTokenModel::from_size(64, 8, 4, NeuralTokenConfig::default())?;
        model.enable_trainable_cell_biases()?;
        model.use_phase_scheduler(PhaseScheduler::new(nerva::training::TransitionConfig {
            max_development_evaluations: 1,
            ..Default::default()
        })?);
        let rule = rule()?;
        let batch = [vec![0, 1, 5, 7]];
        let first = model.train_activity_language(rule, &batch)?;
        model.observe_training_quality(-first.loss, PhaseBudgets::default())?;
        let checkpoint = model.training_checkpoint()?;
        #[cfg(feature = "checkpoint")]
        let checkpoint = {
            let mut bytes = Vec::new();
            let tokenizer = crate::Tokenizer::from_text("abcdefgh");
            checkpoint.write_with_tokenizer(&tokenizer, &mut bytes)?;
            let (restored, vocab) = NeuralTokenCheckpoint::read_with_tokenizer(bytes.as_slice())?;
            assert_eq!(vocab, tokenizer);
            bytes.push(0);
            assert!(NeuralTokenCheckpoint::read_with_tokenizer(bytes.as_slice()).is_err());
            restored
        };
        let mut restored = NeuralTokenModel::from_checkpoint(&checkpoint)?;
        assert_eq!(model.input_ids(), restored.input_ids());
        assert_eq!(model.output_ids(), restored.output_ids());
        assert_eq!(
            model.execution().continuous_bias_offsets(),
            restored.execution().continuous_bias_offsets()
        );
        assert_eq!(
            model.phase_scheduler().unwrap().phase(),
            restored.phase_scheduler().unwrap().phase()
        );
        assert_eq!(
            model.train_activity_language(rule, &batch)?,
            restored.train_activity_language(rule, &batch)?
        );
        assert_eq!(
            model.execution().edges().amplitudes(),
            restored.execution().edges().amplitudes()
        );
        assert_eq!(restored.inner.host_optimizer.steps(), 0);
        Ok(())
    }

    #[test]
    fn relearning_preserves_the_graph_and_resets_optimizer_evidence() -> TokenResult<()> {
        let mut trained = NeuralTokenModel::from_size(64, 8, 4, NeuralTokenConfig::default())?;
        trained.enable_trainable_cell_biases()?;
        trained.set_trainable_cell_memory(|_| 0.3)?;
        trained.use_cell_adam(Some(0.5), Some(1.0))?;
        trained.use_phase_scheduler(PhaseScheduler::new(Default::default())?);
        let batch = [vec![0, 1, 5, 7]];
        let rule = rule()?;
        trained.train_activity_language(rule, &batch)?;
        assert!(trained.cell_optimizer_storage().0 > 0);
        let checkpoint = trained.training_checkpoint()?;
        let mut restarted = NeuralTokenModel::for_relearning(&checkpoint)?;
        assert_eq!(restarted.inner.graph_optimizer.steps(), 0);
        assert_eq!(restarted.cell_adam_factors(), (Some(0.5), Some(1.0)));
        assert_eq!(restarted.cell_optimizer_storage(), (0, 0));
        assert!(restarted.phase_scheduler().is_none());
        assert!(NeuralTokenModel::for_relearning(&trained.inference_checkpoint()?).is_err());
        assert_eq!(trained.input_ids(), restarted.input_ids());
        assert_eq!(trained.output_ids(), restarted.output_ids());
        assert_eq!(
            trained.execution().continuous_bias_offsets(),
            restarted.execution().continuous_bias_offsets()
        );
        assert_eq!(
            trained.execution().continuous_memory_offsets(),
            restarted.execution().continuous_memory_offsets()
        );
        assert_eq!(
            trained.evaluate_activity_language(rule, &batch)?,
            restarted.evaluate_activity_language(rule, &batch)?
        );
        restarted.train_activity_language(rule, &batch)?;
        assert_eq!(restarted.inner.graph_optimizer.steps(), 1);
        assert!(restarted.cell_optimizer_storage().0 > 0);
        let original = NeuralTokenModel::from_checkpoint(&checkpoint)?;
        assert_eq!(original.inner.graph_optimizer.steps(), 1);
        assert!(original.phase_scheduler().is_some());
        assert_eq!(
            original.execution().edges().amplitudes(),
            trained.execution().edges().amplitudes()
        );
        Ok(())
    }

    #[test]
    fn intrinsic_bias_update_matches_a_perturbation_of_the_graph() -> TokenResult<()> {
        let options = NeuralTokenConfig::default();
        let mut model = NeuralTokenModel::from_size(64, 8, 4, options)?;
        model.enable_trainable_cell_biases()?;
        let checkpoint = model.training_checkpoint()?;
        let mut rule = rule()?;
        rule.scale = 0.;
        let batch = [vec![0, 1, 5, 7]];
        let cell = model.output_ids()[5];
        let epsilon = 0.001;
        let loss_at = |offset| -> TokenResult<f32> {
            let mut varied = NeuralTokenModel::from_checkpoint(&checkpoint)?;
            let mut offsets = varied.execution().continuous_bias_offsets().clone();
            offsets.insert(cell, offset);
            varied.inner.use_trainable_bias_offsets(offsets)?;
            Ok(varied.evaluate_activity_language(rule, &batch)?.loss)
        };
        let finite_difference = (loss_at(epsilon)? - loss_at(-epsilon)?) / (2. * epsilon);
        model.train_activity_language(rule, &batch)?;
        let measured = -model.execution().continuous_bias_offsets()[&cell] / options.learning_rate;
        assert!((finite_difference - measured).abs() < 0.002);
        Ok(())
    }
}
