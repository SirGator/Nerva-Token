mod attention;
mod gate_training;
mod packed;
mod routing_budget;
pub use gate_training::RmsGateTraining;
pub use packed::PackedGenerationProfile;

use nerva::framework::mechanism::AssociativeReadOrder;
pub use nerva::framework::mechanism::WindowAttentionSelection;

use super::{SequenceModel, TokenModel};
use crate::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection,
    AssociativeReadout, AssociativeWriteGate, AttentionReadout, GatedAssociativeReadout,
    MultiScaleReadout, SamplingOptions, SequenceReport, SplitMix64, TokenResult,
    generation::{argmax, extend_greedy, greedy_from_logits, nucleus_draw},
    memory::{
        ProjectedAssociation, associative_input, mix_associative_features, mix_features,
        score_prediction_suffix,
    },
};
use nerva::{
    core::NeuronId,
    framework::mechanism::{
        ContinuousGraph, Effects, ExecutionMode, GateBranches, GatedAssociativeMemory,
        MapMechanismError, Mechanism, MemoryState, PlanBudget, PlanRunStats, PlanSpec,
        PortRegistry, RmsGate, TypedPlan,
    },
};
use std::{collections::VecDeque, error::Error, rc::Rc};

type Drive = Vec<(NeuronId, f32)>;
type TokenPlan<'r, 'a> = TypedPlan<'r, 'a, Drive, Vec<f32>, Box<dyn Error>>;
type Scores = (SequenceReport, usize);

/// One explicit operation in an isolated inference session.
pub enum GenerationSessionCommand {
    Append(Vec<usize>),
    Generate(usize),
    Reset,
}

pub use GenerationSessionCommand as GreedySessionCommand;

/// Result and interpreter diagnostics for one independent evaluation sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclarativeSequenceProfile {
    pub report: SequenceReport,
    pub correct: usize,
    /// Number of executed token transitions, including the unscored prefix.
    pub executed_tokens: usize,
    /// Static limits of the plan for one token. Internal graph steps are excluded.
    pub budget_per_token: PlanBudget,
    /// Totals across the executed tokens, including decisions by predicate name.
    pub executed: PlanRunStats,
}

/// Context variant used by a declarative Token inference plan.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum DeclarativeReadout {
    #[default]
    Backbone,
    MultiScale(MultiScaleReadout),
    Associative {
        options: AssociativeReadout,
        key_projection: AssociativeKeyProjection,
    },
    /// Query the previous matrix and then write the current token's features.
    AssociativeReadBeforeWrite {
        options: AssociativeReadout,
        key_projection: AssociativeKeyProjection,
    },
    GatedAssociative(GatedAssociativeReadout),
    AddressedAssociative(AddressedAssociativeReadout),
    AddressedAssociativeReadBeforeWrite(AddressedAssociativeReadout),
    Attention {
        options: AttentionReadout,
        selection: WindowAttentionSelection,
    },
    /// Apply contexts in order, each with its own session state.
    Cascade(Vec<DeclarativeReadout>),
    /// Evaluate both branches on the same features and interpolate their outputs.
    /// The right output receives `right_weight`; both states advance each token.
    Parallel {
        left: Box<DeclarativeReadout>,
        right: Box<DeclarativeReadout>,
        right_weight: f32,
    },
    /// Route by the current feature RMS. An inactive branch retains its state.
    Conditional {
        min_rms: f32,
        when_high: Box<DeclarativeReadout>,
        when_low: Box<DeclarativeReadout>,
    },
    /// Blend both branch outputs with sigmoid((RMS - center) / width).
    /// Both branch states advance at every token.
    SoftGate {
        rms_center: f32,
        rms_width: f32,
        when_high: Box<DeclarativeReadout>,
        when_low: Box<DeclarativeReadout>,
    },
}

impl From<Option<MultiScaleReadout>> for DeclarativeReadout {
    fn from(memory: Option<MultiScaleReadout>) -> Self {
        memory.map_or(Self::Backbone, Self::MultiScale)
    }
}

struct AssociativeProjection {
    addresses: AssociativeAddresses,
    gate: Option<AssociativeWriteGate>,
}

impl Mechanism for AssociativeProjection {
    type Input = [f32];
    type Output = ProjectedAssociation;
    type State = ();
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<()> {
        Ok(())
    }

    fn transition(&self, features: &[f32], _: &()) -> TokenResult<(ProjectedAssociation, ())> {
        let mut projection = associative_input(features, &self.addresses, true)?;
        projection.input.strength = self.gate.as_ref().map(|gate| gate.strength(features));
        Ok((projection, ()))
    }
}

struct Readout<'m, 'a>(&'m SequenceModel<'a>);

impl Mechanism for Readout<'_, '_> {
    type Input = [f32];
    type Output = Vec<f32>;
    type State = ();
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<()> {
        Ok(())
    }

    fn transition(&self, activity: &[f32], _: &()) -> TokenResult<(Vec<f32>, ())> {
        let raw = self.0.gather_readout(std::iter::once(activity));
        Ok((self.0.normalize_readout_rows(&raw)?, ()))
    }
}

impl TokenModel {
    /// Compare one step with full depth at each boundary of a full-depth trace.
    /// The visitor gets both steps for the same input and pre-token state.
    pub fn visit_depth_comparison(
        &mut self,
        tokens: &[usize],
        mut visit: impl FnMut(usize, &crate::TokenStep, &crate::TokenStep) -> TokenResult<()>,
    ) -> TokenResult<()> {
        self.visit_depth_followup(tokens, 0, |position, shallow, full, _, _| visit(position, shallow, full))
    }

    /// Compare a one-step intervention followed by full-depth execution
    /// against an unchanged full-depth trace. Follow-up slices end at the
    /// sequence boundary and contain scores for subsequent positions.
    pub fn visit_depth_followup(
        &mut self,
        tokens: &[usize],
        followup: usize,
        mut visit: impl FnMut(usize, &crate::TokenStep, &crate::TokenStep, &[crate::TokenStep], &[crate::TokenStep]) -> TokenResult<()>,
    ) -> TokenResult<()> {
        self.visit_depth_activity_followup(tokens, followup, |index, shallow, full, a, b, _| {
            visit(index, shallow, full, a, b)
        })
    }

    /// Also expose the first step's mean squared neuron activity.
    pub fn visit_depth_activity_followup(
        &mut self,
        tokens: &[usize],
        followup: usize,
        mut visit: impl FnMut(usize, &crate::TokenStep, &crate::TokenStep, &[crate::TokenStep], &[crate::TokenStep], f64) -> TokenResult<()>,
    ) -> TokenResult<()> {
        use nerva::runtime::iterative::HaltingConfig;
        self.validate_sequence(tokens)?;
        let limit = self.config.steps;
        if limit < 2 || self.execution.continuous_params().is_none() {
            return Err("depth comparison requires continuous dynamics and at least two steps".into());
        }
        let original = self.execution.config().halting;
        let full = HaltingConfig::fixed(limit);
        let short = HaltingConfig::budget(1, limit, 0);
        let result = (|| {
            self.use_halting(full)?;
            self.reset_state()?;
            for (position, &token) in tokens[..tokens.len() - 1].iter().enumerate() {
                let boundary = self.execution.continuous_replay_point()?;
                self.use_halting(short)?;
                let shallow = self.forward(token)?;
                let activity = mean_squared_activity(self.execution.outputs());
                self.use_halting(full)?;
                let tail = &tokens[position + 1..tokens.len() - 1];
                let tail = &tail[..tail.len().min(followup)];
                let shallow_tail = tail.iter().map(|&token| self.forward(token)).collect::<TokenResult<Vec<_>>>()?;
                self.execution.restore_continuous_replay_point(&boundary)?;
                let deep = self.forward(token)?;
                let mut deep_tail = Vec::new();
                if !tail.is_empty() {
                    let resume = self.execution.continuous_replay_point()?;
                    for &token in tail {
                        deep_tail.push(self.forward(token)?);
                    }
                    self.execution.restore_continuous_replay_point(&resume)?;
                }
                visit(position, &shallow, &deep, &shallow_tail, &deep_tail, activity)?;
            }
            Ok(())
        })();
        self.use_halting(original)?;
        result
    }
}

fn mean_squared_activity(outputs: &[f32]) -> f64 {
    outputs.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / outputs.len() as f64
}

struct ActivityHaltScorer {
    threshold: f64,
    high: bool,
}

impl nerva::runtime::iterative::HaltScorer for ActivityHaltScorer {
    fn should_halt(&self, step: u32, outputs: &[f32]) -> bool {
        if step != 1 {
            return false;
        }
        let score = mean_squared_activity(outputs);
        if self.high { score >= self.threshold } else { score <= self.threshold }
    }
}

impl TokenModel {
    /// Score a causal sequence with an inference-only activity threshold.
    /// Returns mean loss, actual executed steps and the number of early exits.
    pub fn score_activity_halting(
        &mut self,
        tokens: &[usize],
        rule: Option<(f64, bool)>,
    ) -> TokenResult<(f64, u64, usize)> {
        use nerva::runtime::iterative::{HaltingConfig, HaltingMode};
        self.validate_sequence(tokens)?;
        let limit = self.config.steps;
        if !self.inference || self.execution.continuous_params().is_none() || limit < 2 {
            return Err("activity halting requires a continuous inference model with at least two steps".into());
        }
        if rule.is_some_and(|(threshold, _)| !threshold.is_finite() || threshold < 0.0) {
            return Err("activity threshold must be finite and nonnegative".into());
        }
        let previous = self.execution.config().halting;
        self.reset_state()?;
        if let Some((threshold, high)) = rule {
            let config = HaltingConfig { mode: HaltingMode::Learned, min_steps: 1, max_steps: limit, ..HaltingConfig::default() };
            self.execution.set_halting(config)?;
            self.execution.set_scorer(Some(Box::new(ActivityHaltScorer { threshold, high })));
        } else {
            self.use_halting(HaltingConfig::fixed(limit))?;
        }
        let result = (|| {
            let mut steps = 0;
            let mut early = 0;
            let mut loss = 0.0;
            for pair in tokens.windows(2) {
                let step = self.forward(pair[0])?;
                steps += u64::from(step.steps);
                early += usize::from(step.steps < limit);
                loss += f64::from(crate::model::cross_entropy(&step.logits, pair[1]));
            }
            Ok((loss / (tokens.len() - 1) as f64, steps, early))
        })();
        self.execution.set_scorer(None);
        self.use_halting(previous)?;
        result
    }
}

impl TokenModel {
    /// Runs requested chunks on one declarative inference state without
    /// replaying prior tokens. Reset clears the graph, readout and noise state.
    /// Only generated tokens are emitted. The model's own state is unchanged.
    pub fn run_greedy_session(
        &mut self,
        readout: impl Into<DeclarativeReadout>,
        commands: impl IntoIterator<Item = TokenResult<GreedySessionCommand>>,
        emit: impl FnMut(&[usize]) -> TokenResult<()>,
    ) -> TokenResult<()> {
        self.run_generation_session(readout.into(), commands, None, emit)
    }

    /// Samples in one isolated inference session. Recent input and generated
    /// tokens count toward the repetition window. Reset also restores the seed.
    pub fn run_sampled_session(
        &mut self,
        readout: impl Into<DeclarativeReadout>,
        commands: impl IntoIterator<Item = TokenResult<GenerationSessionCommand>>,
        options: SamplingOptions,
        seed: u64,
        emit: impl FnMut(&[usize]) -> TokenResult<()>,
    ) -> TokenResult<()> {
        options.validate()?;
        self.run_generation_session(readout.into(), commands, Some((options, seed)), emit)
    }

    fn run_generation_session(
        &mut self,
        readout: DeclarativeReadout,
        commands: impl IntoIterator<Item = TokenResult<GenerationSessionCommand>>,
        sampling: Option<(SamplingOptions, u64)>,
        mut emit: impl FnMut(&[usize]) -> TokenResult<()>,
    ) -> TokenResult<()> {
        let vocabulary = self.vocab_size();
        self.with_declarative_plan(readout, |model, plan| {
            let mut session = plan.session().map_err(|error| error.to_string())?;
            let mut features = None;
            let decoder = || sampling.map(|(options, seed)| (options, SplitMix64::new(seed)));
            let mut sampler = decoder();
            let mut recent = VecDeque::new();
            let window = sampling.map_or(0, |(options, _)| options.repetition_window);
            let remember = |recent: &mut VecDeque<usize>, token| {
                if window > 0 {
                    if recent.len() == window {
                        recent.pop_front();
                    }
                    recent.push_back(token);
                }
            };
            for command in commands {
                match command? {
                    GenerationSessionCommand::Append(tokens) => {
                        if tokens.iter().any(|&token| token >= vocabulary) {
                            return Err("session append requires vocabulary tokens".into());
                        }
                        for token in tokens {
                            remember(&mut recent, token);
                            features = Some(
                                session
                                    .run(model.token_input(token)?)
                                    .map_err(|error| error.to_string())?,
                            );
                        }
                    }
                    GenerationSessionCommand::Generate(count) => {
                        let mut current = features.take().ok_or("session requires a prompt")?;
                        let mut continuation = Vec::new();
                        for _ in 0..count {
                            let logits = model.readout_logits(&current)?;
                            let next = match &mut sampler {
                                Some((options, rng)) => nucleus_draw(
                                    &logits,
                                    recent.make_contiguous(),
                                    *options,
                                    rng.next_f32(),
                                ),
                                None => argmax(&logits),
                            };
                            continuation.push(next);
                            remember(&mut recent, next);
                            current = session
                                .run(model.token_input(next)?)
                                .map_err(|error| error.to_string())?;
                        }
                        features = Some(current);
                        emit(&continuation)?;
                    }
                    GenerationSessionCommand::Reset => {
                        session.reset().map_err(|error| error.to_string())?;
                        features = None;
                        recent.clear();
                        sampler = decoder();
                    }
                }
            }
            Ok(())
        })
    }

    /// Greedy generation through a bounded declarative plan.
    /// Each request starts with independent continuous graph and memory state.
    /// The graph must use continuous dynamics and a built-in halting policy.
    pub fn greedy_declarative(
        &mut self,
        prompt: &[usize],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<usize>> {
        if prompt.is_empty() || prompt.iter().any(|&token| token >= self.vocab_size()) {
            return Err("generation requires a nonempty prompt of vocabulary tokens".into());
        }

        self.with_declarative_plan(readout.into(), |model, plan| {
            with_features(model, plan, None, |forward| {
                greedy_from_logits(prompt, count, |token| {
                    model.readout_logits(&forward(token)?)
                })
            })
        })
    }

    /// Sample through a bounded declarative plan with a caller-owned random stream.
    /// Each request starts with fresh context and leaves model activity and its
    /// sampling stream untouched.
    pub fn sample_declarative(
        &mut self,
        prompt: &[usize],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
        options: SamplingOptions,
        rng: &mut SplitMix64,
    ) -> TokenResult<Vec<usize>> {
        self.sample_declarative_inner(prompt, count, readout.into(), options, rng, None)
    }

    pub(crate) fn sample_declarative_inner(
        &mut self,
        prompt: &[usize],
        count: usize,
        readout: DeclarativeReadout,
        options: SamplingOptions,
        rng: &mut SplitMix64,
        first_mask: Option<&[bool]>,
    ) -> TokenResult<Vec<usize>> {
        options.validate()?;
        if prompt.is_empty() || prompt.iter().any(|&token| token >= self.vocab_size()) {
            return Err("generation requires a nonempty prompt of vocabulary tokens".into());
        }
        self.with_declarative_plan(readout, |model, plan| {
            with_features(model, plan, None, |forward| {
                let mut tokens = prompt.to_vec();
                let (&last, leading) = prompt.split_last().ok_or("empty prompt")?;
                for &token in leading {
                    forward(token)?;
                }
                let features = forward(last)?;
                if count == 0 {
                    return Ok(tokens);
                }
                let mut logits = model.readout_logits(&features)?;
                if let Some(mask) = first_mask {
                    if mask.len() != logits.len() {
                        return Err("prompt boundary mask does not match vocabulary".into());
                    }
                    for (logit, allowed) in logits.iter_mut().zip(mask) {
                        if !allowed {
                            *logit = f32::NEG_INFINITY;
                        } else if !logit.is_finite() {
                            return Err(
                                "nonfinite score for the constrained prompt boundary".into()
                            );
                        }
                    }
                    if !mask.contains(&true) {
                        return Err("no candidate token for the constrained prompt boundary".into());
                    }
                }
                for index in 0..count {
                    let recent = &tokens[tokens.len().saturating_sub(options.repetition_window)..];
                    let next = nucleus_draw(&logits, recent, options, rng.next_f32());
                    tokens.push(next);
                    let features = forward(next)?;
                    if index + 1 < count {
                        logits = model.readout_logits(&features)?;
                    }
                }
                Ok(tokens)
            })
        })
    }

    /// Generate one continuation per supplied suffix, in input order.
    /// The common nonempty prefix runs once. Each branch inherits its memory
    /// and noise position, then advances independently. An empty suffix starts
    /// generation immediately after the prefix.
    pub fn greedy_declarative_branches(
        &mut self,
        prefix: &[usize],
        suffixes: &[Vec<usize>],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<Vec<usize>>> {
        if prefix.is_empty()
            || prefix
                .iter()
                .chain(suffixes.iter().flatten())
                .any(|&token| token >= self.vocab_size())
        {
            return Err("generation requires a nonempty prefix and vocabulary tokens".into());
        }

        self.with_declarative_plan(readout.into(), |model, plan| {
            let mut shared = plan.session().map_err(|error| error.to_string())?;
            let mut features = None;
            for &token in prefix {
                features = Some(
                    shared
                        .run(model.token_input(token)?)
                        .map_err(|error| error.to_string())?,
                );
            }
            let prefix_logits = model.readout_logits(&features.ok_or("empty prefix")?)?;
            let mut results = Vec::with_capacity(suffixes.len());
            for suffix in suffixes {
                let mut branch = shared.fork();
                let mut forward = |token| {
                    let features = branch
                        .run(model.token_input(token)?)
                        .map_err(|error| error.to_string())?;
                    model.readout_logits(&features)
                };
                let mut logits = prefix_logits.clone();
                for &token in suffix {
                    logits = forward(token)?;
                }
                let mut tokens = prefix.to_vec();
                tokens.extend_from_slice(suffix);
                extend_greedy(&mut tokens, logits, count, forward)?;
                results.push(tokens);
            }
            Ok(results)
        })
    }

    /// Score next-token predictions after warming up a fresh declarative session.
    /// The suffix starts at the given prediction index, with index zero scoring
    /// the second token in the sequence. Returns the report and correct count.
    pub fn evaluate_declarative_suffix(
        &mut self,
        tokens: &[usize],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.with_declarative_plan(readout.into(), |model, plan| {
            score_sequence(model, plan, tokens, first_supervised_prediction, None)
        })
    }

    /// Score independent sequences in input order using one validated plan.
    /// Each sequence starts its graph and memory at the same fresh state and seed
    /// as a single call to `evaluate_declarative_suffix`.
    pub fn evaluate_declarative_batch(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<Scores>> {
        self.score_declarative_batch(
            sequences,
            first_supervised_prediction,
            readout.into(),
            |model, plan, tokens| {
                score_sequence(model, plan, tokens, first_supervised_prediction, None)
            },
        )
    }

    /// Score a batch and aggregate interpreter counters per sequence.
    /// Profiling counts only plan execution, excluding work inside callbacks,
    /// embedding and logit projection.
    pub fn evaluate_declarative_batch_profiled(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<DeclarativeSequenceProfile>> {
        self.score_declarative_batch(
            sequences,
            first_supervised_prediction,
            readout.into(),
            |model, plan, tokens| {
                let mut executed = PlanRunStats::default();
                let (report, correct) = score_sequence(
                    model,
                    plan,
                    tokens,
                    first_supervised_prediction,
                    Some(&mut executed),
                )?;
                Ok(DeclarativeSequenceProfile {
                    report,
                    correct,
                    executed_tokens: tokens.len() - 1,
                    budget_per_token: PlanBudget {
                        calls: plan.calls_per_run(),
                        node_visits: plan
                            .node_visits_per_run()
                            .ok_or("plan node budget overflows")?,
                    },
                    executed,
                })
            },
        )
    }

    fn score_declarative_batch<T>(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: DeclarativeReadout,
        mut score: impl FnMut(&SequenceModel<'_>, &TokenPlan<'_, '_>, &[usize]) -> TokenResult<T>,
    ) -> TokenResult<Vec<T>> {
        for sequence in sequences {
            self.validate_prediction_suffix(sequence, first_supervised_prediction)?;
        }
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        self.with_declarative_plan(readout, |model, plan| {
            sequences
                .iter()
                .map(|tokens| score(model, plan, tokens))
                .collect()
        })
    }

    /// Validate the readout against this model's ports and inference policy.
    pub fn validate_declarative_readout(
        &mut self,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<()> {
        self.with_declarative_plan(readout.into(), |_, _| Ok(()))
    }

    fn with_declarative_plan<T>(
        &mut self,
        readout: DeclarativeReadout,
        run: impl FnOnce(&SequenceModel<'_>, &TokenPlan<'_, '_>) -> TokenResult<T>,
    ) -> TokenResult<T> {
        let graph = ContinuousGraph::new(&self.execution, self.execution.noise_stream_state())?;
        #[cfg(feature = "cuda")]
        let graph = if let Some(backend) = &self.cuda {
            graph.with_cuda_backend(backend.clone())
        } else {
            graph
        };
        let (model, _) = self.sequence_parts();
        let mut registry: PortRegistry<'_, Box<dyn Error>> = PortRegistry::default();
        registry.register_borrowed::<Drive, _>(
            "graph".into(),
            MapMechanismError::new(graph, Box::<dyn Error>::from),
        )?;
        registry.register_borrowed::<Vec<f32>, _>("readout".into(), Readout(&model))?;

        let mut chain = vec![
            PlanSpec::Call("graph".into()),
            PlanSpec::Call("readout".into()),
        ];
        let mut context = ContextBuilder {
            model: &model,
            registry: &mut registry,
            next_stage: 0,
            budget: PlanBudget {
                calls: 2,
                node_visits: 3,
            },
        };
        context.append(readout, &mut chain, 1)?;
        let budget = context.budget;

        let plan = registry.compile_bounded::<Drive, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        run(&model, &plan)
    }
}

struct ContextBuilder<'m, 'a> {
    model: &'m SequenceModel<'a>,
    registry: &'m mut PortRegistry<'a, Box<dyn Error>>,
    budget: PlanBudget,
    next_stage: usize,
}

impl ContextBuilder<'_, '_> {
    fn charge(&mut self, calls: usize, node_visits: usize) -> TokenResult<()> {
        self.budget.calls = self
            .budget
            .calls
            .checked_add(calls)
            .ok_or("context call budget overflows")?;
        self.budget.node_visits = self
            .budget
            .node_visits
            .checked_add(node_visits)
            .ok_or("context node budget overflows")?;
        Ok(())
    }

    fn append(
        &mut self,
        readout: DeclarativeReadout,
        chain: &mut Vec<PlanSpec>,
        depth: usize,
    ) -> TokenResult<()> {
        // Bound recursion while expanding the Token configuration, before
        // submitting its compiled form to the framework's own depth check.
        if depth > 64 {
            return Err("declarative context nesting exceeds 64 levels".into());
        }
        let stage = self.next_stage;
        self.next_stage = stage.checked_add(1).ok_or("too many context stages")?;
        match readout {
            DeclarativeReadout::Cascade(stages) => {
                for stage in stages {
                    self.append(stage, chain, depth + 1)?;
                }
            }
            DeclarativeReadout::Parallel {
                left,
                right,
                right_weight,
            } => {
                if !(0.0..=1.0).contains(&right_weight) {
                    return Err("parallel right weight must be finite and in [0, 1]".into());
                }
                self.charge(1, 1)?;
                let branches = vec![
                    self.branch(*left, depth + 1)?,
                    self.branch(*right, depth + 1)?,
                ];
                let join = format!("context/{stage}/parallel_mix");
                self.registry.register_join(
                    join.clone(),
                    move |left: &Vec<f32>, right: &Vec<f32>| {
                        let mut output = left.clone();
                        mix_associative_features(&mut output, right, right_weight);
                        Ok(output)
                    },
                )?;
                chain.push(PlanSpec::Parallel { branches, join });
            }
            DeclarativeReadout::Conditional {
                min_rms,
                when_high,
                when_low,
            } => {
                if !min_rms.is_finite() || min_rms < 0.0 {
                    return Err("conditional RMS threshold must be finite and non-negative".into());
                }
                self.charge(1, 1)?;
                let common = self.budget;
                let high = self.branch(*when_high, depth + 1)?;
                let high_budget = self.budget;
                self.budget = common;
                let low = self.branch(*when_low, depth + 1)?;
                self.budget.calls = self.budget.calls.max(high_budget.calls);
                self.budget.node_visits = self.budget.node_visits.max(high_budget.node_visits);

                let predicate = format!("context/{stage}/rms");
                let limit = f64::from(min_rms).powi(2);
                self.registry
                    .register_predicate(predicate.clone(), move |features: &Vec<f32>| {
                        Ok(feature_mean_square(features)? >= limit)
                    })?;
                chain.push(PlanSpec::Branch {
                    predicate,
                    when_true: Box::new(high),
                    when_false: Box::new(low),
                });
            }
            DeclarativeReadout::SoftGate {
                rms_center,
                rms_width,
                when_high,
                when_low,
            } => {
                let gate = RmsGate::new(rms_center, rms_width)?;
                // The inner fork saves the pair of branch outputs. The outer
                // fork supplies the original features to compute the gate.
                self.charge(2, 3)?;
                let low = self.branch(*when_low, depth + 1)?;
                let high = self.branch(*when_high, depth + 1)?;
                let pair = format!("context/{stage}/gate_pair");
                GateBranches::register_join(self.registry, pair.clone())?;
                let blend = format!("context/{stage}/gate_blend");
                gate.register(self.registry, blend.clone())?;
                chain.push(PlanSpec::Parallel {
                    branches: vec![
                        PlanSpec::Sequence(vec![]),
                        PlanSpec::Parallel {
                            branches: vec![low, high],
                            join: pair,
                        },
                    ],
                    join: blend,
                });
            }
            leaf => {
                if let Some(cost) = append_context(leaf, self.model, self.registry, chain, stage)? {
                    self.charge(cost.calls, cost.node_visits)?;
                }
            }
        }
        Ok(())
    }

    fn branch(&mut self, readout: DeclarativeReadout, depth: usize) -> TokenResult<PlanSpec> {
        let mut nodes = Vec::new();
        self.append(readout, &mut nodes, depth)?;
        if nodes.len() == 1 {
            Ok(nodes.pop().expect("one compiled node"))
        } else {
            self.charge(0, 1)?;
            Ok(PlanSpec::Sequence(nodes))
        }
    }
}

fn feature_mean_square(features: &[f32]) -> TokenResult<f64> {
    let mean_square = features
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        / features.len() as f64;
    if !mean_square.is_finite() {
        return Err("RMS routing needs nonempty finite features".into());
    }
    Ok(mean_square)
}

fn append_context<'a>(
    readout: DeclarativeReadout,
    model: &SequenceModel<'a>,
    registry: &mut PortRegistry<'a, Box<dyn Error>>,
    chain: &mut Vec<PlanSpec>,
    stage: usize,
) -> TokenResult<Option<PlanBudget>> {
    let memory_name = format!("context/{stage}/memory");
    let mix_name = format!("context/{stage}/mix");
    let width = model.width;
    let (context, budget) = match readout {
        DeclarativeReadout::Attention { options, selection } => {
            return attention::append_attention(options, selection, model, registry, chain, stage);
        }
        DeclarativeReadout::Backbone => return Ok(None),
        DeclarativeReadout::Cascade(_)
        | DeclarativeReadout::Parallel { .. }
        | DeclarativeReadout::Conditional { .. }
        | DeclarativeReadout::SoftGate { .. } => {
            unreachable!("compound contexts are expanded before leaf registration")
        }
        DeclarativeReadout::MultiScale(options) => {
            let memory = options.build(width)?;
            if options.mix == 0.0 {
                return Ok(None);
            }
            let scales = memory.retentions().len();
            registry.register_borrowed::<Vec<f32>, _>(
                memory_name.clone(),
                MapMechanismError::new(memory, Box::<dyn Error>::from),
            )?;
            registry.register_join(
                mix_name.clone(),
                move |features: &Vec<f32>, state: &MemoryState| {
                    let mut mixed = features.clone();
                    mix_features(&mut mixed, state, options.mix, scales);
                    Ok(mixed)
                },
            )?;
            (
                PlanSpec::Call(memory_name),
                PlanBudget {
                    calls: 2,
                    node_visits: 3,
                },
            )
        }
        associative @ (DeclarativeReadout::Associative { .. }
        | DeclarativeReadout::AssociativeReadBeforeWrite { .. }
        | DeclarativeReadout::GatedAssociative(_)
        | DeclarativeReadout::AddressedAssociative(_)
        | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(_)) => {
            let (options, addresses, gate, read_order) = match associative {
                DeclarativeReadout::Associative {
                    options,
                    key_projection,
                } => (options, AssociativeAddresses::Block(key_projection), None, AssociativeReadOrder::AfterWrite),
                DeclarativeReadout::AssociativeReadBeforeWrite { options, key_projection } => (
                    options, AssociativeAddresses::Block(key_projection), None, AssociativeReadOrder::BeforeWrite,
                ),
                DeclarativeReadout::GatedAssociative(readout) => (
                    readout.options,
                    AssociativeAddresses::Block(readout.key_projection),
                    Some(readout.gate),
                    AssociativeReadOrder::AfterWrite,
                ),
                DeclarativeReadout::AddressedAssociative(readout) => {
                    (readout.options, readout.addresses, readout.gate, AssociativeReadOrder::AfterWrite)
                }
                DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => {
                    (readout.options, readout.addresses, readout.gate, AssociativeReadOrder::BeforeWrite)
                }
                _ => unreachable!("only associative readouts reach this arm"),
            };
            if let Some(gate) = &gate {
                gate.validate(width)?;
            }
            let memory = GatedAssociativeMemory(options.build_with_addresses(width, &addresses)?.with_read_order(read_order));
            if options.mix == 0.0 {
                return Ok(None);
            }
            let projection_name = format!("context/{stage}/projection");
            registry.register_borrowed::<Vec<f32>, _>(
                projection_name.clone(),
                AssociativeProjection { addresses, gate },
            )?;
            registry.register_borrowed::<ProjectedAssociation, _>(
                memory_name.clone(),
                MapMechanismError::new(memory, Box::<dyn Error>::from),
            )?;
            registry.register_join(
                mix_name.clone(),
                move |features: &Vec<f32>, context: &Vec<f32>| {
                    let mut mixed = features.clone();
                    mix_associative_features(&mut mixed, context, options.mix);
                    Ok(mixed)
                },
            )?;
            (
                PlanSpec::Sequence(vec![
                    PlanSpec::Call(projection_name),
                    PlanSpec::Call(memory_name),
                ]),
                PlanBudget {
                    calls: 3,
                    node_visits: 5,
                },
            )
        }
    };
    chain.push(PlanSpec::Parallel {
        branches: vec![PlanSpec::Sequence(vec![]), context],
        join: mix_name,
    });
    Ok(Some(budget))
}

fn with_features<T>(
    model: &SequenceModel<'_>,
    plan: &TokenPlan<'_, '_>,
    mut profile: Option<&mut PlanRunStats>,
    run: impl FnOnce(&mut dyn FnMut(usize) -> TokenResult<Rc<Vec<f32>>>) -> TokenResult<T>,
) -> TokenResult<T> {
    let mut session = plan.session().map_err(|error| error.to_string())?;
    run(&mut |token| {
        let input = model.token_input(token)?;
        let features = if let Some(totals) = profile.as_deref_mut() {
            let (output, sampled) = session
                .run_profiled(input)
                .map_err(|error| error.to_string())?;
            totals.calls = totals.calls.saturating_add(sampled.calls);
            totals.node_visits = totals.node_visits.saturating_add(sampled.node_visits);
            for (predicate, counts) in sampled.decisions {
                let total = totals.decisions.entry(predicate).or_default();
                total.when_true = total.when_true.saturating_add(counts.when_true);
                total.when_false = total.when_false.saturating_add(counts.when_false);
            }
            output
        } else {
            session.run(input).map_err(|error| error.to_string())?
        };
        Ok(features)
    })
}

fn score_sequence(
    model: &SequenceModel<'_>,
    plan: &TokenPlan<'_, '_>,
    tokens: &[usize],
    first_supervised_prediction: usize,
    profile: Option<&mut PlanRunStats>,
) -> TokenResult<Scores> {
    with_features(model, plan, profile, |forward| {
        score_prediction_suffix(tokens, first_supervised_prediction, |token, scored| {
            let features = forward(token)?;
            // Continuous graph execution emits no spikes.
            let logits = if scored { model.readout_logits(&features)? } else { Vec::new() };
            Ok((logits, 0))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenConfig;

    #[test]
    fn conditional_context_advances_only_the_selected_memory() -> TokenResult<()> {
        let mut token = TokenModel::new(4, TokenConfig::default())?;
        let (model, _) = token.sequence_parts();
        let mut registry = PortRegistry::default();
        let mut chain = Vec::new();
        let mut context = ContextBuilder {
            model: &model,
            registry: &mut registry,
            budget: PlanBudget {
                calls: 0,
                node_visits: 1,
            },
            next_stage: 0,
        };
        let memory = || {
            Box::new(DeclarativeReadout::MultiScale(MultiScaleReadout {
                retentions: vec![0.5],
                mix: 1.0,
            }))
        };
        context.append(
            DeclarativeReadout::Conditional {
                min_rms: 1.0,
                when_high: memory(),
                when_low: memory(),
            },
            &mut chain,
            1,
        )?;
        let budget = context.budget;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        assert_eq!(plan.calls_per_run(), 3);
        assert_eq!(plan.node_visits_per_run(), Some(5));
        let mut session = plan.session().map_err(|error| error.to_string())?;
        for (drive, expected) in [(2.0, 1.0), (0.25, 0.125), (2.0, 1.5), (0.25, 0.1875)] {
            let output = session
                .run(vec![drive; model.width])
                .map_err(|error| error.to_string())?;
            assert_eq!(output.as_slice(), vec![expected; model.width]);
        }
        assert!(session.run(vec![f32::NAN; model.width]).is_err());
        let next = session
            .run(vec![2.0; model.width])
            .map_err(|error| error.to_string())?;
        assert_eq!(next.as_slice(), vec![1.75; model.width]);
        Ok(())
    }

    #[test]
    fn soft_gate_blends_both_updated_memory_branches() -> TokenResult<()> {
        let mut token = TokenModel::new(4, TokenConfig::default())?;
        let (model, _) = token.sequence_parts();
        let mut registry = PortRegistry::default();
        let mut chain = Vec::new();
        let mut context = ContextBuilder {
            model: &model,
            registry: &mut registry,
            budget: PlanBudget {
                calls: 0,
                node_visits: 1,
            },
            next_stage: 0,
        };
        let memory = |retention| {
            Box::new(DeclarativeReadout::MultiScale(MultiScaleReadout {
                retentions: vec![retention],
                mix: 1.0,
            }))
        };
        context.append(
            DeclarativeReadout::SoftGate {
                rms_center: 1.0,
                rms_width: 0.5,
                when_high: memory(0.75),
                when_low: memory(0.25),
            },
            &mut chain,
            1,
        )?;
        let budget = context.budget;
        let plan = registry.compile_bounded::<Vec<f32>, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        let mut session = plan.session().map_err(|error| error.to_string())?;
        let (first, stats) = session
            .run_profiled(vec![1.0; model.width])
            .map_err(|error| error.to_string())?;
        assert_eq!(first.as_slice(), vec![0.5; model.width]);
        assert_eq!(stats.calls, 6);
        assert_eq!(stats.node_visits, 10);
        assert!(stats.decisions.is_empty());
        let next = session
            .run(vec![2.0; model.width])
            .map_err(|error| error.to_string())?;
        let expected = 1.6875_f32 - 1.0 / (1.0 + (-2.0_f32).exp());
        assert!(next.iter().all(|&value| (value - expected).abs() < 1e-6));
        session.reset().map_err(|error| error.to_string())?;
        assert_eq!(
            session
                .run(vec![1.0; model.width])
                .map_err(|error| error.to_string())?,
            first
        );
        Ok(())
    }
}
