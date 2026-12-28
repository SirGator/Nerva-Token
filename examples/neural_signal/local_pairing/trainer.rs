//! Training adapter for direct ports. The learner is independent of the
//! words, positions and evaluation labels of the individual experiments.
use super::*;
use nerva::development::{CenteredPairing, LocalResponse, PairingRule};
use nerva::runtime::iterative::RoutingConfig;
use nerva_token::EventStream;

/// External training interventions. The plasticity rule observes only
/// physical responses within rows. It receives no row or boundary IDs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum History {
    Reset,
    Full,
    Activity,
    Trace,
    Erase,
    Window(std::num::NonZeroUsize),
}

impl History {
    pub(super) fn before(self, stream: &mut EventStream<'_>, row: usize) -> TokenResult<()> {
        if row == 0 || self == Self::Reset {
            stream.reset_sequence()?;
        } else {
            match self {
                Self::Activity => stream.clear_synaptic_trace(),
                Self::Trace => stream.reset_activity_keep_trace()?,
                Self::Window(n) if row.is_multiple_of(n.get()) => stream.reset_sequence()?,
                Self::Reset | Self::Full | Self::Erase | Self::Window(_) => {}
            }
        }
        Ok(())
    }

    fn tick(self, stream: &mut EventStream<'_>, token: Option<usize>) -> TokenResult<()> {
        stream.tick(token)?;
        if self == Self::Erase {
            stream.clear_synaptic_trace();
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Proposal {
    pub(super) source: NeuronId,
    pub(super) sign: Polarity,
    pub(super) edge: Option<SynapseId>,
}

#[derive(Clone, Copy)]
pub(super) struct Config {
    pub(super) seed: u64,
    pub(super) gain: u32,
    pub(super) rate: f32,
    pub(super) shift: usize,
}

pub(super) struct Development {
    pub(super) cfg: Config,
    pub(super) graph: Network,
    pub(super) input: Vec<NeuronId>,
    pub(super) output: Vec<NeuronId>,
    pub(super) pools: Vec<Vec<Proposal>>,
    pub(super) rule: PairingRule,
    rng: SplitMix64,
    first: u64,
    capacity: usize,
    pub(super) temperature: f32,
    pub(super) scale: Option<f32>,
    /// Fraction of tonic evidence retained when ranking missing contacts.
    pub(super) recruitment_level: f32,
    pub(super) offsets: Vec<f32>,
    pub(super) rows: Vec<Vec<usize>>,
    count: usize,
    pub(super) paired_gain: f32,
    pub(super) use_release: bool,
    /// Optional common receptor and interior coefficients on prior activity.
    pub(super) memory: Option<[f32; 2]>,
    /// Per-cell coefficients for heterogeneous time scale experiments.
    pub(super) cell_memory: Option<Vec<f32>>,
    /// Optional per-row, per-transition external stimulus schedule.
    /// The local plasticity rule observes none of this metadata.
    pub(super) spacing: Option<Vec<Vec<u32>>>,
    pub(super) history: History,
    pub(super) writing: nerva_token::ActivityTrace,
    /// Default quiet ticks between pairs of training events in this epoch.
    pub(super) pause: u32,
    pub(super) ticks: u32,
    pub(super) routing: RoutingConfig,
}

/// Temporary training observations for simultaneous births only. This
/// window belongs to a single epoch and is absent from both checkpoints
/// and streaming inference.
pub(super) struct Observations {
    pub(super) x: Vec<Vec<f32>>,
    pub(super) responses: Vec<Vec<(f32, f32)>>,
}

pub(super) struct Window {
    pub(super) contacts: Vec<Vec<CenteredPairing>>,
    deviations: Vec<LocalResponse<0>>,
    history: Option<Observations>,
}

impl Development {
    pub(super) fn from_examples(
        cfg: Config,
        vocab: usize,
        rows: Vec<Vec<usize>>,
    ) -> TokenResult<Self> {
        Self::with_pool(cfg, vocab, rows, POOL)
    }

    pub(super) fn with_pool(
        cfg: Config,
        vocab: usize,
        rows: Vec<Vec<usize>>,
        width: usize,
    ) -> TokenResult<Self> {
        let base = NeuralTokenModel::seed_graph(N, vocab, 16, cfg.seed)?;
        Self::from_graph(cfg, rows, width, base, FIRST, CAPACITY)
    }

    /// The local sampler addresses the two contiguous port ranges first.
    /// Check that layout and reserve disjoint birth IDs before changing edges.
    pub(super) fn from_graph(
        cfg: Config,
        rows: Vec<Vec<usize>>,
        width: usize,
        (mut graph, input, output): (Network, Vec<NeuronId>, Vec<NeuronId>),
        first: u64,
        capacity: usize,
    ) -> TokenResult<Self> {
        let n = graph.neuron_count();
        let vocab = input.len();
        if rows.is_empty()
            || rows
                .iter()
                .any(|r| r.len() < 2 || r.iter().any(|&t| t >= vocab))
            || !(POOL..=n).contains(&width)
            || !(1..=width).contains(&capacity)
            || vocab == 0
            || output.len() != vocab
            || vocab > (n - width) / 2
            || input
                .iter()
                .chain(&output)
                .enumerate()
                .any(|(i, id)| id.get() != i as u64)
            || (0..n).any(|i| graph.neuron(NeuronId(i as u64)).is_none())
            || graph.synapses().any(|s| s.id().get() >= first)
            || vocab
                .checked_mul(capacity)
                .and_then(|k| first.checked_add(k as u64))
                .is_none()
        {
            return Err("invalid training window, contact budget or port layout".into());
        }
        let count = rows.iter().map(|r| r.len() - 1).sum();
        let remove: Vec<_> = graph
            .synapses()
            .filter(|s| output.contains(&s.post()))
            .map(Synapse::id)
            .collect();
        for id in remove {
            graph.remove_synapse(id)?;
        }
        for syn in graph.synapses_mut() {
            syn.set_weight(Weight::new(syn.weight().get() * cfg.gain as f32)?)?;
        }
        let mut rng = SplitMix64::new(cfg.seed ^ 0x243f6a8885a308d3);
        let pools = (0..vocab)
            .map(|j| {
                let mut ids: Vec<_> = (2 * vocab..n).map(|i| NeuronId(i as u64)).collect();
                for i in 0..POOL {
                    let j = i + (rng.next_u64() % (ids.len() - i) as u64) as usize;
                    ids.swap(i, j);
                }
                // Keep the 64 original samples and the control RNG unchanged.
                // A separate stream extends each individual permutation.
                let mut more = SplitMix64::new(cfg.seed ^ (j as u64) << 32 ^ 0x72946d83e35f01a5);
                for i in POOL..width {
                    let k = i + (more.next_u64() % (ids.len() - i) as u64) as usize;
                    ids.swap(i, k);
                }
                ids[..width]
                    .iter()
                    .map(|&source| Proposal {
                        source,
                        sign: graph.neuron(source).unwrap().polarity(),
                        edge: None,
                    })
                    .collect()
            })
            .collect();
        let rule = PairingRule::new(count, 0.0001, 0.000001, cfg.rate, Weight::new(0.5)?)?;
        Ok(Self {
            cfg,
            graph,
            input,
            output,
            pools,
            rule,
            rng,
            first,
            capacity,
            temperature: NeuralTokenConfig::default().temperature,
            scale: None,
            recruitment_level: 0.,
            offsets: vec![0.; vocab],
            rows,
            count,
            paired_gain: 1.,
            use_release: false,
            memory: None,
            cell_memory: None,
            spacing: None,
            history: History::Reset,
            writing: trace()?,
            pause: 0,
            ticks: TICKS,
            routing: RoutingConfig::soft(0., 0.5),
        })
    }

    /// Common regional source gains for both token tasks. Apply to a
    /// newly seeded graph before the first local update.
    pub(super) fn scale_regions(
        &mut self,
        input: u32,
        excitation: u32,
        inhibition: u32,
        feedback: u32,
    ) -> TokenResult<()> {
        if self.cfg.gain != 1 || self.pools.iter().flatten().any(|p| p.edge.is_some()) {
            return Err("region gains require an unscaled seed graph".into());
        }
        let width = self.input.len();
        let gains: Vec<_> = (0..self.graph.neuron_count())
            .map(|id| {
                if id < width {
                    return input;
                }
                if id < 2 * width {
                    return feedback;
                }
                let sign = self.graph.neuron(NeuronId(id as u64)).unwrap().polarity();
                if sign == Polarity::Inhibitory {
                    inhibition
                } else {
                    excitation
                }
            })
            .collect();
        for syn in self.graph.synapses_mut() {
            let k = gains[syn.pre().get() as usize] as f32;
            syn.set_weight(Weight::new(k * syn.weight().get())?)?;
        }
        Ok(())
    }

    pub(super) fn model(&self, blocked: Option<Polarity>) -> TokenResult<NeuralTokenModel> {
        let mut graph = self.graph.clone();
        if let Some(sign) = blocked {
            for proposal in self.pools.iter().flatten().filter(|p| p.sign == sign) {
                if let Some(id) = proposal.edge {
                    graph.synapse_mut(id).unwrap().set_enabled(false);
                }
            }
        }
        self.with_graph(graph)
    }

    pub(super) fn with_graph(&self, graph: Network) -> TokenResult<NeuralTokenModel> {
        self.build(graph, NeuralTokenConfig::default().learning_rate)
    }

    pub(super) fn build(
        &self,
        graph: Network,
        learning_rate: f32,
    ) -> TokenResult<NeuralTokenModel> {
        let mut net = NeuralTokenModel::from_network_with_routing(
            graph,
            self.input.clone(),
            self.output.clone(),
            NeuralTokenConfig {
                seed: self.cfg.seed,
                temperature: self.temperature,
                learning_rate,
                ..Default::default()
            },
            self.ticks,
            self.routing,
        )?;
        if self.scale.is_some() {
            net.initialize_cell_biases(
                self.output
                    .iter()
                    .copied()
                    .zip(self.offsets.iter().copied())
                    .collect(),
            )?;
        }
        if let Some(values) = &self.cell_memory {
            if self.memory.is_some() || values.len() != self.graph.neuron_count() {
                return Err("unmatched or ambiguous memory profile".into());
            }
            net.set_trainable_cell_memory(|id| values[id.get() as usize])?;
        } else if let Some([receptor, interior]) = self.memory {
            let v = self.input.len();
            let default = net.execution().continuous_params().unwrap().memory;
            net.set_trainable_cell_memory(|id| {
                let i = id.get() as usize;
                if i < v {
                    receptor
                } else if i < 2 * v {
                    default
                } else {
                    interior
                }
            })?;
        }
        Ok(net)
    }

    fn sample(&self, window: &mut Window, x: &[f32], f: &[f32], z: &[f32]) -> TokenResult<()> {
        if let Some(history) = &mut window.history {
            for (record, &u) in history.x.iter_mut().zip(x) {
                record.push(u);
            }
            for (j, record) in history.responses.iter_mut().enumerate() {
                record.push((f[j], self.paired_gain * z[j]));
            }
        }
        for (j, pool) in self.pools.iter().enumerate() {
            if let Some(scale) = self.scale {
                window.deviations[j].observe(&[], scale * z[j] - f[j])?;
            }
            for (p, e) in pool.iter().zip(&mut window.contacts[j]) {
                e.observe(x[p.source.get() as usize], f[j], self.paired_gain * z[j])?;
            }
        }
        Ok(())
    }

    pub(super) fn collect(&self, offset: usize) -> TokenResult<Window> {
        self.observe(offset, false)
    }

    /// Replay one pre-growth trajectory for diagnosis without changing the learner.
    pub(super) fn capture(&self) -> TokenResult<Observations> {
        self.observe(0, true)?
            .history
            .ok_or_else(|| "missing observations".into())
    }

    fn observe(&self, offset: usize, record: bool) -> TokenResult<Window> {
        let v = self.output.len();
        let mut net = self.model(None)?;
        assert!(
            net.execution()
                .neuron_ids()
                .iter()
                .enumerate()
                .all(|(i, id)| id.get() == i as u64)
        );
        let mut stream = net.activity_stream(&[1.], self.writing)?;
        let mut window = Window {
            contacts: self
                .pools
                .iter()
                .map(|p| vec![CenteredPairing::default(); p.len()])
                .collect(),
            deviations: vec![LocalResponse::default(); v],
            history: record.then(|| Observations {
                x: (0..self.graph.neuron_count())
                    .map(|_| Vec::with_capacity(self.count))
                    .collect(),
                responses: (0..v).map(|_| Vec::with_capacity(self.count)).collect(),
            }),
        };
        // Only the rotated control needs other sentences' observations.
        let mut sham = Vec::new();
        let mut x = vec![0.; self.graph.neuron_count()];
        let mut f = vec![0.; v];
        if let Some(gaps) = &self.spacing
            && (gaps.len() != self.rows.len()
                || gaps
                    .iter()
                    .zip(&self.rows)
                    .any(|(g, r)| g.len() + 1 != r.len()))
        {
            return Err("training schedule does not match the examples".into());
        }
        for (row, sentence) in self.rows.iter().enumerate() {
            self.history.before(&mut stream, row)?;
            for (position, &token) in sentence.iter().enumerate() {
                if position > 0 {
                    let pause = self
                        .spacing
                        .as_ref()
                        .map_or(self.pause, |gaps| gaps[row][position - 1]);
                    for _ in 0..pause {
                        self.history.tick(&mut stream, None)?;
                    }
                }
                for _ in 0..self.ticks {
                    self.history.tick(&mut stream, Some(token))?;
                }
                let lane = stream.execution();
                if position > 0 {
                    let z = &lane.outputs()[..v];
                    if offset == 0 {
                        self.sample(&mut window, &x, &f, z)?;
                    } else {
                        sham.push((x.clone(), f.clone(), z.to_vec()));
                    }
                }
                x.copy_from_slice(lane.state().previous_outputs());
                if self.use_release {
                    // Same soft gate as in the graph, before individual contact
                    // weights, signs and fast traces. Apply once per source.
                    let (b, k) = self
                        .routing
                        .soft_source_parameters()
                        .ok_or("source gate required")?;
                    for value in &mut x {
                        *value *= nerva::runtime::iterative::logistic(b + k * *value);
                    }
                }
                f.copy_from_slice(&lane.outputs()[v..2 * v]);
            }
        }
        if offset > 0 {
            let len = self.rows[0].len();
            assert!(self.rows.iter().all(|r| r.len() == len));
            for (i, (x, f, _)) in sham.iter().enumerate() {
                self.sample(
                    &mut window,
                    x,
                    f,
                    &sham[(i + (len - 1) * offset) % sham.len()].2,
                )?;
            }
        }
        Ok(window)
    }

    /// Reorder whole examples, preserving both the pair count and all
    /// observations within each example.
    pub(super) fn shuffle_rows(&mut self, rng: &mut SplitMix64) {
        for n in (1..self.rows.len()).rev() {
            let swap = rng.next_u64() % (n as u64 + 1);
            self.rows.swap(n, swap as usize);
        }
    }

    /// Keep observations and weight updates active even on epochs without
    /// recruitment. Epoch zero is the first opportunity for formation.
    pub(super) fn scheduled_epoch(
        &mut self,
        n: usize,
        interval: usize,
    ) -> TokenResult<Vec<Option<Polarity>>> {
        if interval == 0 {
            return Err("zero growth interval".into());
        }
        if n.is_multiple_of(interval) {
            self.epoch(0, None)
        } else {
            self.epoch(0, Some(&vec![None; self.output.len()]))
        }
    }

    /// Replay *only* the recipient, epoch and polarity in the random arm.
    /// Source IDs, strengths and observations belong to the current graph.
    pub(super) fn epoch(
        &mut self,
        offset: usize,
        replay: Option<&[Option<Polarity>]>,
    ) -> TokenResult<Vec<Option<Polarity>>> {
        if !(0.0..=1.0).contains(&self.recruitment_level) {
            return Err("invalid level for recruitment".into());
        }
        let window = self.collect(offset)?;
        let mut growth = vec![None; self.output.len()];
        for j in 0..self.pools.len() {
            let pool = &self.pools[j];
            let selected = if let Some(signs) = replay {
                let Some(&next) = signs.get(j) else {
                    return Err("incomplete set of matched receivers".into());
                };
                if let Some(sign) = next {
                    let available: Vec<_> = pool
                        .iter()
                        .filter(|p| p.edge.is_none() && p.sign == sign)
                        .collect();
                    if available.is_empty()
                        || pool.iter().filter(|p| p.edge.is_some()).count() >= self.capacity
                    {
                        return Err("no matching free source or receiver slot".into());
                    }
                    Some(available[(self.rng.next_u64() % available.len() as u64) as usize].source)
                } else {
                    None
                }
            } else if pool.iter().filter(|p| p.edge.is_some()).count() < self.capacity {
                self.rule.select(
                    pool.iter()
                        .zip(&window.contacts[j])
                        .filter(|(p, _)| p.edge.is_none())
                        .map(|(p, e)| {
                            let evidence = e
                                .evidence_with_level(self.recruitment_level)
                                .expect("validated level");
                            (p.source, p.sign, evidence)
                        }),
                )
            } else {
                None
            };
            if let Some(id) = selected {
                growth[j] = Some(self.attach(j, id)?);
            }
        }
        self.adjust(window)?;
        Ok(growth)
    }

    /// Control intervention for one-contact epochs. Match the template's
    /// growth after observing the recipient's unchanged graph, never copying
    /// any activity, learned weights, offsets or evidence.
    pub(super) fn matched_epoch(&mut self, template: &Self) -> TokenResult<()> {
        let window = self.collect(0)?;
        if self.output != template.output || self.cfg.seed != template.cfg.seed {
            return Err("unmatched growth template".into());
        }
        let mut births = Vec::new();
        for (j, (ours, theirs)) in self.pools.iter().zip(&template.pools).enumerate() {
            if ours.len() != theirs.len() {
                return Err("unmatched candidate count".into());
            }
            let mut next = None;
            for (p, q) in ours.iter().zip(theirs) {
                if p.source != q.source || p.sign != q.sign {
                    return Err("unmatched sources".into());
                }
                if p.edge != q.edge {
                    if p.edge.is_some() || next.is_some() {
                        return Err("unmatched growth history".into());
                    }
                    next = Some((j, q.source));
                }
            }
            births.extend(next);
        }
        for (j, source) in births {
            self.attach(j, source)?;
        }
        self.adjust(window)
    }

    /// Diagnostic selection on two disjoint parts of one measured epoch.
    /// Only birth scores see this partition. Weights and baseline currents
    /// use every sample with the original joint centering.
    pub(super) fn split_epoch(
        &mut self,
        group: std::ops::Range<usize>,
        center_source: bool,
        inhibitory_only: bool,
    ) -> TokenResult<()> {
        if group.start > group.end || group.end > self.count {
            return Err("invalid subgroup of measured pairs".into());
        }
        let window = self.observe(0, true)?;
        let history = window.history.as_ref().unwrap();
        for j in 0..self.output.len() {
            let pool = &self.pools[j];
            if pool.iter().filter(|p| p.edge.is_some()).count() >= self.capacity {
                continue;
            }
            let mut candidates = Vec::new();
            for (p, original) in pool.iter().zip(&window.contacts[j]) {
                if p.edge.is_some() {
                    continue;
                }
                let observation = if inhibitory_only && p.sign == Polarity::Excitatory {
                    original.evidence()
                } else {
                    let mut groups = [CenteredPairing::default(); 2];
                    let source = &history.x[p.source.get() as usize];
                    for (i, (&x, &(f, z))) in source.iter().zip(&history.responses[j]).enumerate() {
                        groups[usize::from(group.contains(&i))].observe(x, f, z)?;
                    }
                    groups[0].within_groups(&groups[1], center_source)?
                };
                candidates.push((p.source, p.sign, observation));
            }
            if let Some(id) = self.rule.select(candidates) {
                self.attach(j, id)?;
            }
        }
        self.adjust(window)
    }

    /// All proposals come from the same pre-growth trajectory. Only
    /// recruitment sees the temporary response residual; each weight
    /// update uses the original observed pair, exactly as with one birth.
    pub(super) fn group_epoch(&mut self, slots: usize, gain: f32) -> TokenResult<()> {
        let window = self.observe(0, true)?;
        let history = window.history.as_ref().unwrap();
        for j in 0..self.output.len() {
            let pool = &self.pools[j];
            let room = self.capacity - pool.iter().filter(|p| p.edge.is_some()).count();
            let ids = self.rule.select_complementary(
                &history.responses[j],
                pool.iter().filter(|p| p.edge.is_none()).map(|p| {
                    (
                        p.source,
                        p.sign,
                        history.x[p.source.get() as usize].as_slice(),
                    )
                }),
                slots.min(room),
                gain,
            )?;
            for id in ids {
                self.attach(j, id)?;
            }
        }
        self.adjust(window)
    }

    fn attach(&mut self, j: usize, source: NeuronId) -> TokenResult<Polarity> {
        let pool = &mut self.pools[j];
        let count = pool.iter().filter(|p| p.edge.is_some()).count();
        let p = pool.iter_mut().find(|p| p.source == source).unwrap();
        assert!(count < self.capacity && p.edge.is_none());
        let id = SynapseId(self.first + (j * self.capacity + count) as u64);
        self.graph.add_synapse(Synapse::new(
            id,
            p.source,
            self.output[j],
            Weight::ZERO,
            1,
            true,
        )?)?;
        p.edge = Some(id);
        Ok(p.sign)
    }

    fn adjust(&mut self, window: Window) -> TokenResult<()> {
        if self.scale.is_some() {
            for (b, w) in self.offsets.iter_mut().zip(window.deviations) {
                assert_eq!(w.samples(), self.count);
                *b = w.adjusted_baseline(*b, 0.1, 0.5)?;
            }
        }
        for (pool, contacts) in self.pools.iter().zip(window.contacts) {
            for (p, e) in pool.iter().zip(contacts) {
                if let Some(id) = p.edge {
                    let syn = self.graph.synapse_mut(id).unwrap();
                    syn.set_weight(self.rule.updated(p.sign, e.evidence(), syn.weight()))?;
                }
            }
        }
        Ok(())
    }
}

/// Stable wire format for auditing each recruited contact, including lesions.
pub(super) fn contacts(model: &NeuralTokenModel) -> String {
    graph_contacts(model.execution().network())
}

pub(super) fn graph_contacts(g: &Network) -> String {
    graph_contacts_from(g, FIRST)
}

pub(super) fn graph_contacts_from(g: &Network, first: u64) -> String {
    g.synapses()
        .filter(|e| e.id().get() >= first)
        .map(|e| {
            let sign = if g.neuron(e.pre()).unwrap().polarity() == Polarity::Excitatory {
                "E"
            } else {
                "I"
            };
            format!(
                "{}:{}:{}:{sign}:{}:{}",
                e.id().get() - first,
                e.pre().get(),
                e.post().get(),
                e.weight().get(),
                u8::from(e.is_enabled())
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}
