//! Prompt loss masking, development and frozen export share the ordinary
//! direct graph implementation with the prose experiments.
use super::*;
use nerva::core::continuous::SlowState;
use nerva::core::gated::UpdateGate;
use nerva::development::{ActivityFormation, ActivityFormationConfig};
use nerva::framework::contacts::{Balance, sample_contacts};
use nerva::primitives::Weight;
use nerva::runtime::iterative::RoutingConfig;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    NeuralBatchConfig, NeuralTokenConfig, NeuralTokenModel, RegionalContacts, ResponseContrast,
    ResponsePairLoss, SplitMix64, StimulusTiming,
};
use std::io::BufWriter;
use std::time::Instant;

#[path = "contrast.rs"]
mod contrast;
#[path = "inspection.rs"]
mod inspection;
#[path = "lessons.rs"]
mod lessons;
#[path = "pauses.rs"]
mod pauses;
#[path = "plasticity.rs"]
mod plasticity;
use plasticity::Plasticity;
#[path = "roles.rs"]
pub(super) mod roles;
#[path = "snapshot.rs"]
mod snapshot;
#[path = "turns.rs"]
mod turns;
pub(super) use snapshot::freeze;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Recipe {
    epochs: usize,
    batch: usize,
    merges: usize,
    core: usize,
    degree: usize,
    ticks: u32,
    initial_memory: f32,
    cell_gate: Option<UpdateGate>,
    separate_spaces: bool,
    writes: Writes,
    rate: f32,
    seed: u64,
    plastic: bool,
    // Nonzero padding is bound by the snapshot digest. Keep the v1 header.
    #[serde(skip)]
    cuda_padding: usize,
    // Preserve the postcard layout for old checkpoints. The data digest
    // also binds non-default optimizer choices (see snapshot::Plan).
    #[serde(skip)]
    bias_adam: Option<f32>,
    #[serde(skip)]
    shared_input: Option<SharedInput>,
    // The fitted values are part of the continuous cell checkpoint.
    #[serde(skip)]
    slow: Option<SlowState>,
    #[serde(skip)]
    slow_drift: Option<SlowDrift>,
    // Stored in the direct neural checkpoint. Only non-default values
    // change the snapshot digest, preserving old 0.02 schedules.
    #[serde(skip)]
    temperature: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SlowDrift {
    All(f64),
    FineTuning(f64),
}

impl SlowDrift {
    fn limit(self, phase: TrainingPhase) -> Option<f64> {
        match self {
            Self::All(limit) => Some(limit),
            Self::FineTuning(limit) => (phase == TrainingPhase::FineTuning).then_some(limit),
        }
    }
}

fn unescape(raw: &str) -> TokenResult<String> {
    let mut chars = raw.chars();
    let mut text = String::new();
    while let Some(c) = chars.next() {
        text.push(if c == '\\' {
            match chars.next() {
                Some('n') => '\n',
                Some('t') => '\t',
                Some('r') => '\r',
                Some('\\') => '\\',
                _ => return Err("unknown escape in training pair".into()),
            }
        } else {
            c
        });
    }
    if text.is_empty() {
        return Err("empty training field".into());
    }
    Ok(text)
}

pub(super) fn pairs(input: impl BufRead) -> TokenResult<Vec<(String, String)>> {
    let mut rows = Vec::new();
    for line in input.lines() {
        let line = line?;
        let (q, a) = line
            .split_once('\t')
            .ok_or("expected question and answer separated by a tab")?;
        if a.contains('\t') {
            return Err("unexpected extra column".into());
        }
        rows.push((unescape(q)?, unescape(a)?));
    }
    if rows.is_empty() {
        return Err("no training data".into());
    }
    Ok(rows)
}

pub(super) fn shuffle<T>(rng: &mut SplitMix64, rows: &mut [T]) {
    for i in (1..rows.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        rows.swap(i, j);
    }
}

pub(super) type Example = (Vec<usize>, Vec<u32>);

impl Format {
    pub(super) fn example(&self, prompt: &str, answer: &str, limit: usize) -> TokenResult<Example> {
        match self {
            Self::Dialog(t) => t.example_with_prompt_limit(prompt, answer, limit),
            Self::Plain(t) => {
                if prompt.is_empty() || answer.is_empty() {
                    return Err("plain training needs a nonempty prefix and target".into());
                }
                let mut tokens = t.encode_with_merge_limit(prompt, limit)?;
                let mut weights = vec![0; tokens.len() - 1];
                tokens.extend(t.encode(answer)?);
                weights.resize(tokens.len() - 1, 1);
                Ok((tokens, weights))
            }
        }
    }

    pub(super) fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Plain(t) => t,
            Self::Dialog(t) => t.tokenizer(),
        }
    }

    fn dialog(&self) -> TokenResult<&DialogTokenizer> {
        match self {
            Self::Plain(_) => Err("background text requires a dialogue tokenizer".into()),
            Self::Dialog(t) => Ok(t),
        }
    }
}

// Consecutive rows of equal length share a GPU trajectory recording.
// Shuffle both within length groups and across batches. No padding
// transitions can influence local learning or the structural observer.
fn batches(
    rng: &mut SplitMix64,
    data: &[Example],
    count: usize,
    mut ids: Vec<usize>,
) -> Vec<Vec<usize>> {
    shuffle(rng, &mut ids);
    ids.sort_by_key(|&i| data[i].0.len());
    let mut batches = ids.chunks(count).map(<[_]>::to_vec).collect::<Vec<_>>();
    shuffle(rng, &mut batches);
    batches
}

const DEFAULT_TEMPERATURE: f32 = 0.02;

fn output_temperature(value: &str) -> TokenResult<f32> {
    let v: f32 = value.parse()?;
    if v.is_finite() && v > 0.0 && (2.0_f32 / v).is_finite() {
        Ok(v)
    } else {
        Err("output temperature must be positive with a finite logit range".into())
    }
}

impl Recipe {
    fn temperature(&self) -> f32 {
        self.temperature.unwrap_or(DEFAULT_TEMPERATURE)
    }

    fn build_with_projection(
        self,
        v: usize,
        per_input: usize,
        projection: impl FnOnce(&mut nerva::core::Network, &[nerva::core::NeuronId]) -> TokenResult<()>,
    ) -> TokenResult<NeuralTokenModel> {
        let n = self
            .core
            .checked_add(v.checked_mul(2).ok_or("too many ports")?)
            .ok_or("too many neurons")?;
        if self.degree == 0
            || self.degree > self.core
            || self.core < 4
            || self.ticks == 0
            || !(0.0..=1.0).contains(&self.initial_memory)
            || n > u32::MAX as usize
        {
            return Err("invalid size, degree or propagation period".into());
        }
        let contacts = RegionalContacts {
            input_to_core: v * self.degree,
            core_to_output: v * self.degree,
            core_to_core: self.core * self.degree.div_ceil(2),
            output_to_core: v * self.degree.div_ceil(8),
        };
        let (mut graph, inputs, outputs) = NeuralTokenModel::regional_graph_with_input_feedback(
            n, v, contacts, self.seed, per_input,
        )?;
        projection(&mut graph, &inputs)?;
        for syn in graph.synapses_mut() {
            let from = syn.pre().get() as usize;
            let factor = if from < v {
                4.0
            } else if from < 2 * v {
                0.125
            } else {
                1.0
            };
            syn.set_weight(Weight::new((factor * syn.weight().get()).min(1.0))?)?;
        }
        let mut model = NeuralTokenModel::from_network_with_routing(
            graph,
            inputs,
            outputs,
            NeuralTokenConfig {
                temperature: self.temperature(),
                learning_rate: self.rate,
                seed: self.seed,
                ..Default::default()
            },
            self.ticks,
            RoutingConfig::sparse(0., 16., 0.50000006),
        )?;
        if let Some(gate) = self.cell_gate {
            model.initialize_update_gate(gate)?;
        }
        if let Some(slow) = self.slow {
            model.initialize_slow_state(slow)?;
        }
        model.enable_trainable_cell_biases()?;
        model.set_trainable_cell_memory(|id| {
            if id.get() < (2 * v) as u64 {
                0.3
            } else {
                self.initial_memory
            }
        })?;
        if let Some(choice) = self.shared_input {
            model.share_input_parameters(choice)?;
        }
        model.use_cell_adam(self.bias_adam, Some(1.))?;
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
            stability_windows: u32::MAX,
            yield_windows: u32::MAX,
            max_development_evaluations: 1,
            max_consolidation_evaluations: 1,
            ..Default::default()
        })?);
        Ok(model)
    }

    fn observe(self, model: &NeuralTokenModel, step: usize) -> TokenResult<ActivityFormation> {
        let lane = model.execution();
        let core = &lane.neuron_ids()[2 * model.vocab_size()..];
        let k = core.len().min(12);
        let candidates = sample_contacts(
            core,
            model.output_ids(),
            k * model.vocab_size(),
            Balance::Incoming,
            self.seed ^ (step as u64).rotate_left(32),
        )?;
        Ok(ActivityFormation::from_candidates(
            lane,
            candidates,
            ActivityFormationConfig {
                radius: 2048.,
                candidates_per_target: k,
                min_samples: 2,
                min_covariance: 1e-8,
                max_new_synapses: 16,
                initial_weight: Weight::new(0.02)?,
                delay_us: 1,
            },
        )?)
    }

    fn train(
        self,
        rows: &[(String, String)],
        out: &Path,
        device: Option<usize>,
        background: Option<(&Path, usize)>,
        cutpoints: Option<&Path>,
        options: snapshot::Options,
    ) -> TokenResult<()> {
        if out.try_exists()? || self.batch == 0 || self.epochs == 0 {
            return Err("expected a fresh path and positive batch size and epochs".into());
        }
        if (self.cuda_padding > 0 || options.cuda_interleave) && device.is_none() {
            return Err("CUDA training options require --device".into());
        }
        let profile = Plasticity::resolve(self.plastic, options.plasticity)?;
        let begin = Instant::now();
        #[cfg(feature = "cuda")]
        let gpu = device
            .map(nerva::compute::CudaCompute::new)
            .transpose()?
            .map(|d| {
                let d = d.with_activity_index_reuse();
                if options.cuda_interleave {
                    d.with_activity_interleaved_edges()
                } else {
                    d
                }
            });
        #[cfg(not(feature = "cuda"))]
        if device.is_some() {
            return Err("build with cuda for GPU recording".into());
        }
        let enc = corpus::training_format(
            rows,
            self.merges,
            self.separate_spaces,
            options.lexicon.as_deref(),
            options.alphabet.as_deref(),
        )?;
        let limits = options.prompt_merges.as_deref();
        let data = corpus::examples(&enc, rows, limits, options.target_prefix.as_deref())?
            .collect::<TokenResult<Vec<_>>>()?;
        let positions = if let Some(cuts) = cutpoints {
            if background.is_none() {
                return Err("cutpoints require a background sequence".into());
            }
            background::positions(
                enc.dialog()?,
                rows,
                &data,
                limits,
                BufReader::new(File::open(cuts)?),
            )?
        } else {
            vec![0; data.len()]
        };
        let mut history = if let Some((path, cap)) = background {
            Some(background::Background::new(
                enc.dialog()?,
                BufReader::new(File::open(path)?),
                cap,
                self.seed,
            )?)
        } else {
            None
        };
        let lessons = lessons::Lessons::new(options.lessons.as_deref(), data.len(), self)?;
        let contrast = options.contrast;
        if options.contrast_loss.is_some() && contrast.is_none() {
            return Err("--contrast-loss requires --contrast-prefix".into());
        }
        if let Some(order) = &options.contrast_order {
            if !options.ordered || contrast.is_none() {
                return Err("--contrast-order requires --ordered and --contrast-prefix".into());
            }
            order.validate(self, &lessons, options.turns.as_ref())?;
        } else {
            if let Some(t) = &options.turns {
                t.validate(self.batch, &lessons, contrast.is_some())?;
            }
            if contrast.is_some()
                && (!options.ordered
                    || (options.turns.is_none()
                        && (!self.batch.is_multiple_of(2) || !lessons.preserves_pairs())))
            {
                return Err("response contrast requires --ordered, even batches and complete adjacent pairs in every lesson".into());
            }
        }
        let steps = lessons.steps;
        if options.onset.as_ref().is_some_and(|o| o.start > steps) {
            return Err("first onset update is after training".into());
        }
        if options.pauses.as_ref().is_some_and(|p| p.start > steps) {
            return Err("first input pause is after training".into());
        }
        if steps < 4 {
            return Err("require at least four updates for the three phases".into());
        }
        let (development_end, consolidation_end) = options.boundaries(steps)?;
        let snapshots =
            snapshot::Plan::new(self, options, rows, &positions, history.as_ref(), &lessons)?;
        let (mut model, mut run) = snapshots.start(enc.tokenizer(), &lessons, history.as_mut())?;
        let mut tail = inspection::Tail::new(&snapshots, steps, run.step)?;
        let prior_seconds = run.seconds;
        let ports = (model.input_ids().to_vec(), model.output_ids().to_vec());
        // The lifetime growth cap must not increase when loading a larger graph.
        let initial = self.core + 2 * model.vocab_size();
        let stride = steps.div_ceil(128);
        let trace = self.writes.rule()?;
        eprintln!(
            "{self:?} profile={profile:?} device={device:?} pairs={} vocab={} initial={} edges={} total_steps={steps} phase_ends={development_end},{consolidation_end}",
            data.len(),
            model.vocab_size(),
            initial,
            model.execution().edges().len()
        );
        let mut extra = String::new();
        if self.cell_gate.is_some() {
            extra.push_str("\tgate_recurrent\tgate_input\tgate_bias");
        }
        if self.slow.is_some() {
            extra.push_str("\tslow_retention\tslow_input\tslow_coupling");
        }
        let objective = if contrast.is_some() {
            extra.push_str("\tinterval_mass");
            "train_objective"
        } else {
            "train_nll"
        };
        println!(
            "epoch\tupdate\tphase\ttransitions\ttargets\t{objective}\tneurons\tedges\tborn\trelays\tformed\tpruned\tretired\tseconds{extra}"
        );
        for epoch in run.epoch..self.epochs {
            let epoch = epoch + 1;
            let indices = lessons.indices(epoch)?;
            let groups = if snapshots.options.ordered {
                indices.chunks(self.batch).map(<[_]>::to_vec).collect()
            } else {
                batches(&mut run.rng, &data, self.batch, indices)
            };
            for ids in groups {
                let turns = snapshots
                    .options
                    .turns
                    .as_ref()
                    .and_then(|cycle| cycle.at(run.step));
                run.step += 1;
                let step = run.step;
                if let Some(tail) = &tail {
                    tail.before(step, &model, enc.tokenizer())?;
                }
                let (mut seq, mut weights): (Vec<_>, Vec<_>) =
                    ids.iter().map(|&i| data[i].clone()).unzip();
                if let Some(h) = history.as_mut() {
                    run.background_tokens +=
                        h.augment(&mut seq, &mut weights, ids.iter().map(|&i| positions[i])) as u64;
                }
                let phase = model.phase_scheduler().unwrap().phase();
                let development = phase == TrainingPhase::Development;
                let active = profile.at(phase, (step - 1).is_multiple_of(stride));
                let mut observer = active
                    .formation
                    .then(|| self.observe(&model, step))
                    .transpose()?;
                let limit = self.slow_drift.and_then(|policy| policy.limit(phase));
                let fixed = snapshots.options.response_wait;
                let output = snapshots.options.output_wait.unwrap_or(0);
                let pauses = snapshots
                    .options
                    .pauses
                    .as_ref()
                    .filter(|p| step >= p.start);
                let onset = snapshots
                    .options
                    .onset
                    .as_ref()
                    .map_or(0, |o| o.ticks(self.seed, step));
                let mut gaps = (fixed.is_some()
                    || pauses.is_some()
                    || onset != 0
                    || output != 0
                    || turns.is_some_and(|t| t.between != 0))
                .then(|| {
                    pauses::schedule(
                        &weights,
                        fixed.unwrap_or(0),
                        output,
                        pauses,
                        self.seed,
                        step,
                    )
                })
                .transpose()?;
                if let Some(t) = turns {
                    t.join(&mut seq, &mut weights, gaps.as_mut())?;
                }
                let config = NeuralBatchConfig {
                    #[cfg(feature = "cuda")]
                    device: gpu.as_ref(),
                    weights: Some(&weights),
                    growth: active.growth.then_some(GradientGrowth {
                        minimum_descent: 0.,
                        max_neurons: initial + 64,
                        initial_weight: Weight::new(0.02)?,
                    }),
                    pruning: active.pruning.then_some(GradientPruning {
                        max_weight: Weight::new(if development { 0.01 } else { 0.07 })?,
                        max_importance: if development { 1e-5 } else { 1e-4 },
                        max_removals: if development { 1 } else { 4 },
                    }),
                    local: active.oja.then_some(LocalOja {
                        learning_rate: 0.0005,
                    }),
                    formation: observer.as_mut(),
                };
                let clock = gaps.as_deref().map(|gaps| StimulusTiming { onset, gaps });
                let (report, plan, added) = if let Some(term) = contrast {
                    let order = snapshots
                        .options
                        .contrast_order
                        .as_ref()
                        .map_or(&[0, 1][..], |o| o.at(step - 1));
                    model.train_activity_language_response_pairs_with_loss(
                        trace,
                        &seq,
                        config,
                        term,
                        clock,
                        self.cuda_padding,
                        limit,
                        turns.is_some(),
                        order,
                        snapshots.options.contrast_loss.unwrap_or_default(),
                    )?
                } else {
                    let (report, plan) = match clock {
                        Some(clock) => model.train_activity_language_timed(
                            trace,
                            &seq,
                            clock,
                            config,
                            self.cuda_padding,
                            limit,
                        ),
                        None => model.train_activity_language_with_drift_limit(
                            trace,
                            &seq,
                            config,
                            self.cuda_padding,
                            limit,
                        ),
                    }?;
                    (report, plan, 0)
                };
                let n = weights.iter().flatten().map(|&w| u64::from(w)).sum::<u64>();
                let mass = n
                    .checked_add(u64::try_from(added)?)
                    .ok_or("training mass overflow")?;
                run.loss += f64::from(report.loss) * mass as f64;
                run.mass = run.mass.checked_add(mass).ok_or("interval mass overflow")?;
                run.transitions += report.tokens as u64;
                run.targets += n;
                run.births += plan.neurons.len();
                run.relays += plan.synapses.len();
                run.removed += plan.removed_synapses.len();
                run.retired += plan.removed_neurons.len();
                if let Some(mut window) = observer {
                    run.formed += model.form_activity_synapses(&mut window)?;
                }
                if model.input_ids() != ports.0
                    || model.output_ids() != ports.1
                    || (!active.growth && (!plan.neurons.is_empty() || !plan.synapses.is_empty()))
                    || (!active.pruning
                        && (!plan.removed_neurons.is_empty() || !plan.removed_synapses.is_empty()))
                {
                    return Err("port identity or phase invariant violated".into());
                }
                if let Some(tail) = &mut tail {
                    tail.after(&run, epoch, (n, report.loss), &model, enc.tokenizer())?;
                }
                let boundary = step == development_end || step == consolidation_end;
                if boundary || step == steps || step.is_multiple_of(steps.div_ceil(16)) {
                    let avg = run.loss / run.mass as f64;
                    let snapshot::State {
                        transitions,
                        targets,
                        births,
                        relays,
                        formed,
                        removed,
                        retired,
                        ..
                    } = &run;
                    let cells = model.execution().continuous_params().unwrap();
                    let gate = cells.gate;
                    if gate.is_some() != self.cell_gate.is_some()
                        || cells.slow.is_some() != self.slow.is_some()
                    {
                        return Err("structural change altered the cell update rule".into());
                    }
                    let mut extra = gate.map_or_else(String::new, |g| {
                        format!("\t{}\t{}\t{}", g.recurrent, g.input, g.bias)
                    });
                    if let Some(s) = cells.slow {
                        extra.push_str(&format!(
                            "\t{}\t{}\t{}",
                            s.retention, s.input_gain, s.coupling
                        ));
                    }
                    if contrast.is_some() {
                        extra.push_str(&format!("\t{}", run.mass));
                    }
                    println!(
                        "{epoch}\t{step}\t{phase:?}\t{transitions}\t{targets}\t{avg:.7}\t{}\t{}\t{births}\t{relays}\t{formed}\t{removed}\t{retired}\t{:.5}{extra}",
                        model.execution().edges().rows(),
                        model.execution().edges().len(),
                        prior_seconds + begin.elapsed().as_secs_f64()
                    );
                    if boundary {
                        model.observe_training_quality(-avg as f32, PhaseBudgets::default())?;
                    }
                    run.loss = 0.;
                    run.mass = 0;
                }
            }
            if let Some(path) = snapshots.target(epoch) {
                run.epoch = epoch;
                run.seconds = prior_seconds + begin.elapsed().as_secs_f64();
                run.background = history.as_ref().map(background::Background::cursor);
                snapshots.save(&path, &run, &model, enc.tokenizer())?;
                eprintln!("saved training snapshot {}", path.display());
                if snapshots.options.stop == Some(epoch) {
                    return Ok(());
                }
            }
        }
        if model.phase_scheduler().unwrap().phase() != TrainingPhase::FineTuning {
            return Err("incomplete schedule".into());
        }
        if history.is_some() {
            eprintln!("masked_background_tokens={}", run.background_tokens);
        }
        self.writes.export(
            &model.inference_checkpoint()?,
            enc.tokenizer(),
            BufWriter::new(File::create_new(out)?),
        )
    }
}

pub(super) fn run(args: &[String], device: Option<usize>) -> TokenResult<()> {
    let [
        path,
        out,
        epochs,
        batch,
        merges,
        core,
        degree,
        ticks,
        rate,
        seed,
        policy,
        options @ ..,
    ] = args
    else {
        return Err("expected train PAIRS.tsv FROZEN.nvt EPOCHS BATCH MERGES CORE DEGREE TICKS RATE SEED plastic|fixed [--plasticity LIST] [--phase-ends DEVELOPMENT CONSOLIDATION] [--temperature T] [--initial-memory COEFFICIENT] [--cell-gate RECURRENT INPUT BIAS] [--separate-spaces] [--writes SCALE BIAS DRIVE MAGNITUDE AGREEMENT] [--background FILE MAX_TOKENS [--cutpoints OFFSETS]] [--save-every EPOCHS DIR] [--inspect-tail UPDATES DIR] [--resume SNAPSHOT] [--stop-at EPOCH] [--cuda-pad MAX_EXTRA_PERIODS] [--cuda-interleave] [--bias-adam FACTOR] [--input-feedback PER_INPUT] [--shared-input bias|memory|both] [--lessons FILE] [--lexicon INDICES] [--prompt-merges LIMITS] [--target-prefix LENGTHS] [--alphabet SYMBOLS] [--ordered [--contrast-prefix COUNT WEIGHT TEMPERATURE [--contrast-loss assignment|separate] [--contrast-order CYCLE]]] [--turns COUNT[,COUNT...] [--between-turns TICKS]] [--response-wait TICKS] [--output-wait TICKS] [--input-pauses uniform|even|random|choose|within TICKS_COUNT_OR_POSITIONS FIRST_UPDATE] [--quiet-start TICKS FIRST_UPDATE] [--slow-state RETENTION GAIN COUPLING] [--slow-drift LIMIT | --fine-slow-drift LIMIT]".into());
    };
    let (mut initial_memory, mut cell_gate) = (None, None);
    let mut separate_spaces = false;
    let mut background = None;
    let mut cutpoints = None;
    let mut writes = None;
    let mut snapshots = snapshot::Options::default();
    let mut cuda_padding = None;
    let mut bias_adam = None;
    let mut temperature = None;
    let mut shared_input = None;
    let mut slow = None;
    let mut slow_drift = None;
    let mut remaining = options;
    while !remaining.is_empty() {
        match remaining {
            [arg, value, rest @ ..]
                if (arg == "--slow-drift" || arg == "--fine-slow-drift")
                    && slow_drift.is_none() =>
            {
                let d: f64 = value.parse()?;
                if !d.is_finite() || d < 0. {
                    return Err("slow drift requires a finite nonnegative limit".into());
                }
                slow_drift = Some(if arg == "--fine-slow-drift" {
                    SlowDrift::FineTuning(d)
                } else {
                    SlowDrift::All(d)
                });
                remaining = rest;
            }
            [arg, retention, gain, coupling, rest @ ..]
                if arg == "--slow-state" && slow.is_none() =>
            {
                slow = Some(SlowState {
                    retention: retention.parse()?,
                    input_gain: gain.parse()?,
                    coupling: coupling.parse()?,
                });
                remaining = rest;
            }
            [arg, count, rest @ ..] if arg == "--turns" && snapshots.turns.is_none() => {
                let (between, tail) = match rest {
                    [flag, ticks, tail @ ..] if flag == "--between-turns" => (ticks.parse()?, tail),
                    _ => (0, rest),
                };
                snapshots.turns = Some(turns::Cycle::parse(count, between)?);
                remaining = tail;
            }
            [arg, value, rest @ ..]
                if arg == "--input-feedback" && snapshots.input_feedback.is_none() =>
            {
                snapshots.input_feedback = Some(value.parse()?);
                remaining = rest;
            }
            [arg, kind, rest @ ..] if arg == "--shared-input" && shared_input.is_none() => {
                shared_input = Some(input_offsets(kind)?);
                remaining = rest;
            }
            [arg, value, rest @ ..] if arg == "--temperature" && temperature.is_none() => {
                temperature = Some(output_temperature(value)?);
                remaining = rest;
            }
            [arg, factor, rest @ ..] if arg == "--bias-adam" && bias_adam.is_none() => {
                let x: f32 = factor.parse()?;
                if !x.is_finite() || x <= 0. {
                    return Err("bias AdamW requires a positive finite factor".into());
                }
                bias_adam = Some(x);
                remaining = rest;
            }
            [arg, limit, rest @ ..] if arg == "--cuda-pad" && cuda_padding.is_none() => {
                cuda_padding = Some(limit.parse()?);
                remaining = rest;
            }
            [arg, period, dir, rest @ ..] if arg == "--save-every" && snapshots.every.is_none() => {
                snapshots.every = Some((period.parse()?, dir.into()));
                remaining = rest;
            }
            [arg, count, dir, rest @ ..]
                if arg == "--inspect-tail" && snapshots.inspect.is_none() =>
            {
                snapshots.inspect = Some((count.parse()?, dir.into()));
                remaining = rest;
            }
            [arg, file, rest @ ..] if arg == "--resume" && snapshots.resume.is_none() => {
                snapshots.resume = Some(file.into());
                remaining = rest;
            }
            [arg, epoch, rest @ ..] if arg == "--stop-at" && snapshots.stop.is_none() => {
                snapshots.stop = Some(epoch.parse()?);
                remaining = rest;
            }
            [arg, rest @ ..] if arg == "--cuda-interleave" && !snapshots.cuda_interleave => {
                snapshots.cuda_interleave = true;
                remaining = rest;
            }
            [arg, n, rest @ ..]
                if arg == "--response-wait" && snapshots.response_wait.is_none() =>
            {
                snapshots.response_wait = Some(n.parse()?);
                remaining = rest;
            }
            [arg, n, rest @ ..] if arg == "--output-wait" && snapshots.output_wait.is_none() => {
                snapshots.output_wait = Some(n.parse()?);
                remaining = rest;
            }
            [arg, values, start, rest @ ..]
                if arg == "--quiet-start" && snapshots.onset.is_none() =>
            {
                snapshots.onset = Some(pauses::Onset::parse(values, start)?);
                remaining = rest;
            }
            [arg, kind, n, start, rest @ ..]
                if arg == "--input-pauses" && snapshots.pauses.is_none() =>
            {
                snapshots.pauses = Some(pauses::Pauses::parse(kind, n, start)?);
                remaining = rest;
            }
            [arg, development, consolidation, rest @ ..]
                if arg == "--phase-ends" && snapshots.phase_ends.is_none() =>
            {
                snapshots.phase_ends = Some((development.parse()?, consolidation.parse()?));
                remaining = rest;
            }
            [arg, list, rest @ ..] if arg == "--plasticity" && snapshots.plasticity.is_none() => {
                snapshots.plasticity = Some(Plasticity::parse(list)?);
                remaining = rest;
            }
            [arg, raw, rest @ ..]
                if arg == "--contrast-loss" && snapshots.contrast_loss.is_none() =>
            {
                snapshots.contrast_loss = Some(match raw.as_str() {
                    "assignment" => ResponsePairLoss::Assignment,
                    "separate" => ResponsePairLoss::Separate,
                    _ => return Err("expected assignment or separate after --contrast-loss".into()),
                });
                remaining = rest;
            }
            [arg, raw, rest @ ..]
                if arg == "--contrast-order" && snapshots.contrast_order.is_none() =>
            {
                snapshots.contrast_order = Some(contrast::Order::parse(raw)?);
                remaining = rest;
            }
            [arg, n, weight, temp, rest @ ..]
                if arg == "--contrast-prefix" && snapshots.contrast.is_none() =>
            {
                let term = ResponseContrast {
                    prefix: n.parse()?,
                    weight: weight.parse()?,
                    temperature: temp.parse()?,
                };
                if term.prefix == 0
                    || term.weight == 0
                    || !term.temperature.is_finite()
                    || term.temperature <= 0.
                {
                    return Err(
                        "expected positive response prefix, weight and finite temperature".into(),
                    );
                }
                snapshots.contrast = Some(term);
                remaining = rest;
            }
            [arg, rest @ ..] if arg == "--ordered" && !snapshots.ordered => {
                snapshots.ordered = true;
                remaining = rest;
            }
            [arg, symbols, rest @ ..] if arg == "--alphabet" && snapshots.alphabet.is_none() => {
                snapshots.alphabet = Some(symbols.clone());
                remaining = rest;
            }
            [arg, file, rest @ ..]
                if arg == "--prompt-merges" && snapshots.prompt_merges.is_none() =>
            {
                snapshots.prompt_merges = Some(corpus::read_limits(path, file, merges.parse()?)?);
                remaining = rest;
            }
            [arg, file, rest @ ..]
                if arg == "--target-prefix" && snapshots.target_prefix.is_none() =>
            {
                snapshots.target_prefix = Some(corpus::read_prefixes(path, file)?);
                remaining = rest;
            }
            [arg, file, rest @ ..] if arg == "--lexicon" && snapshots.lexicon.is_none() => {
                snapshots.lexicon = Some(corpus::selection(path, file)?);
                remaining = rest;
            }
            [arg, file, rest @ ..] if arg == "--lessons" && snapshots.lessons.is_none() => {
                let base = Path::new(path)
                    .parent()
                    .ok_or("training data path has no parent")?;
                snapshots.lessons = Some(base.join(file));
                remaining = rest;
            }
            [arg, file, rest @ ..] if arg == "--cutpoints" && cutpoints.is_none() => {
                let base = Path::new(path)
                    .parent()
                    .ok_or("training data path has no parent")?;
                cutpoints = Some(base.join(file));
                remaining = rest;
            }
            [arg, file, cap, rest @ ..] if arg == "--background" && background.is_none() => {
                let base = Path::new(path)
                    .parent()
                    .ok_or("training data path has no parent")?;
                background = Some((base.join(file), cap.parse()?));
                remaining = rest;
            }
            [arg, values @ ..] if arg == "--writes" && writes.is_none() && values.len() >= 5 => {
                writes = Some(Writes::parse(&values[..5])?);
                remaining = &values[5..];
            }
            [arg, rest @ ..] if arg == "--separate-spaces" && !separate_spaces => {
                separate_spaces = true;
                remaining = rest;
            }
            [arg, value, rest @ ..] if arg == "--initial-memory" && initial_memory.is_none() => {
                initial_memory = Some(value.parse()?);
                remaining = rest;
            }
            [arg, r, a, b, rest @ ..] if arg == "--cell-gate" && cell_gate.is_none() => {
                cell_gate = Some(UpdateGate {
                    recurrent: r.parse()?,
                    input: a.parse()?,
                    bias: b.parse()?,
                });
                remaining = rest;
            }
            _ => return Err("unknown, incomplete or duplicate training option".into()),
        }
    }
    if slow_drift.is_some() && slow.is_none_or(|s| !(0.0..1.0).contains(&s.retention)) {
        return Err("slow drift requires --slow-state with retention below one".into());
    }
    let recipe = Recipe {
        epochs: epochs.parse()?,
        batch: batch.parse()?,
        merges: merges.parse()?,
        core: core.parse()?,
        degree: degree.parse()?,
        ticks: ticks.parse()?,
        initial_memory: initial_memory.unwrap_or(0.3),
        cell_gate,
        separate_spaces,
        writes: writes.unwrap_or_default(),
        rate: rate.parse()?,
        seed: seed.parse()?,
        cuda_padding: cuda_padding.unwrap_or(0),
        bias_adam,
        temperature,
        shared_input,
        slow,
        slow_drift,
        plastic: match policy.as_str() {
            "plastic" => true,
            "fixed" => false,
            _ => return Err("expected plastic or fixed".into()),
        },
    };
    let examples = pairs(BufReader::new(File::open(path)?))?;
    recipe.train(
        &examples,
        Path::new(out),
        device,
        background.as_ref().map(|(p, n)| (p.as_path(), *n)),
        cutpoints.as_deref(),
        snapshots,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_free_interval_before_the_first_target_only() -> TokenResult<()> {
        assert_eq!(
            pauses::schedule(
                &[vec![1, 1], vec![0, 0, 1, 1, 1], vec![0, 1]],
                2,
                0,
                None,
                11,
                1
            )?,
            [vec![2, 0], vec![0, 0, 2, 0, 0], vec![0, 2]]
        );
        assert!(pauses::schedule(&[vec![0]], 2, 0, None, 11, 1).is_err());
        Ok(())
    }

    #[test]
    fn explicit_symbols_only_supervise_the_requested_continuation() -> TokenResult<()> {
        let enc = Format::Plain(Tokenizer::from_text("ABC12.ß"));
        assert_eq!(
            enc.example("AB1", "A.", usize::MAX)?,
            (vec![0, 1, 3, 0, 5], vec![0, 0, 1, 1])
        );
        assert_eq!(enc.example("ß", "ß", usize::MAX)?, (vec![6, 6], vec![1]));
        for (q, a) in [("A", ""), ("", "B"), ("AC", "D"), ("EB", "B")] {
            assert!(enc.example(q, a, usize::MAX).is_err());
        }
        assert!(enc.dialog().is_err());
        Ok(())
    }

    #[test]
    fn slow_drift_matches_the_phase_before_the_update() {
        for phase in [
            TrainingPhase::Development,
            TrainingPhase::Consolidation,
            TrainingPhase::FineTuning,
        ] {
            assert_eq!(SlowDrift::All(0.02).limit(phase), Some(0.02));
            assert_eq!(
                SlowDrift::FineTuning(0.02).limit(phase),
                (phase == TrainingPhase::FineTuning).then_some(0.02)
            );
        }
    }
    use std::fs;

    #[test]
    fn framing_and_bucketing_preserve_every_sample() -> TokenResult<()> {
        assert_eq!(
            pairs("A\\nB\tC\\tD\\\\\n".as_bytes())?,
            vec![("A\nB".into(), "C\tD\\".into())]
        );
        for invalid in ["", "abc\n", "x\t\n", "\tA\n", "x\ty\tz\n", "\\x\ty"] {
            assert!(pairs(invalid.as_bytes()).is_err());
        }
        assert_eq!(from_hex("c3a40a00")?, "ä\n\0");
        for invalid in ["0", "zz", "💭", "+2", "ff"] {
            assert!(from_hex(invalid).is_err());
        }
        let data = vec![(vec![0, 1], vec![1]); 17];
        let mut ids =
            batches(&mut SplitMix64::new(1), &data, 4, (0..data.len()).collect()).concat();
        ids.sort();
        assert_eq!(ids, (0..17).collect::<Vec<_>>());
        Ok(())
    }

    fn round_trip(device: Option<usize>) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-dialog-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let rows = pairs("Haus\tgrün\nBär\tgroß\nÖl\tja\nHütte\tnein\n🇩🇪\t🙂\n".as_bytes())?;
        let gate = UpdateGate {
            recurrent: -0.5,
            input: 1.5,
            bias: -0.2,
        };
        for (plastic, cell_gate) in [(false, None), (true, None), (true, Some(gate))] {
            let r = Recipe {
                epochs: 2,
                batch: 2,
                merges: 12,
                core: 16,
                degree: 6,
                ticks: 3,
                initial_memory: 0.3,
                cell_gate,
                separate_spaces: cell_gate.is_some(),
                writes: if cell_gate.is_some() {
                    Writes::parse(&["0.65", "-0.5", "12", "-6", "-12"].map(String::from))?
                } else {
                    Writes::default()
                },
                rate: 0.002,
                seed: 16342,
                cuda_padding: 0,
                bias_adam: cell_gate.map(|_| 0.5),
                temperature: cell_gate.map(|_| 0.04),
                shared_input: None,
                slow_drift: cell_gate.map(|_| SlowDrift::FineTuning(0.01)),
                slow: cell_gate.map(|_| SlowState {
                    retention: 0.91,
                    input_gain: 0.09,
                    coupling: 0.6,
                }),
                plastic,
            };
            let path = dir.join(format!("graph-{plastic}-{}", cell_gate.is_some()));
            let source = dir.join("background.txt");
            fs::write(&source, "Die nächste Lieferung kommt erst am Freitag.\n")?;
            let history = cell_gate.is_some().then_some((source.as_path(), 16));
            r.train(
                &rows,
                &path,
                device,
                history,
                None,
                snapshot::Options::default(),
            )?;
            let bytes = fs::read(&path)?;
            assert!(
                r.train(
                    &rows,
                    &path,
                    device,
                    history,
                    None,
                    snapshot::Options::default()
                )
                .is_err()
            );
            assert_eq!(fs::read(&path)?, bytes);
            let (stored, archive, t) = Writes::read(bytes.as_slice())?;
            assert_eq!(stored, r.writes);
            let mut plain = Vec::new();
            archive.write_with_tokenizer(&t, &mut plain)?;
            if stored == Writes::default() {
                assert_eq!(bytes, plain);
            } else {
                assert_eq!(bytes[28..], plain);
            }
            let trace = stored.rule()?;
            let vocab = t.vocab_size();
            let format = Format::Dialog(DialogTokenizer::from_tokenizer(t)?);
            let mut model = NeuralTokenInference::from_checkpoint(&archive)?;
            assert_eq!(model.temperature(), r.temperature());
            let trained_gate = model.execution().continuous_params().unwrap().gate;
            assert_eq!(trained_gate.is_some(), cell_gate.is_some());
            if let Some(initial) = cell_gate {
                assert_ne!(trained_gate.unwrap(), initial);
            }
            assert_eq!(model.input_ids().len(), vocab);
            assert_eq!(model.output_ids().len(), vocab);
            assert_eq!(model.execution().edges().rows() > vocab * 2 + 16, plastic);
            let query = "Bär 🌲?";
            let mut stream = model.session(trace)?;
            let before = format.generate(&mut stream, query, 6)?;
            assert_eq!(
                stream.ticks(),
                3 * (before.prefix + before.ids.len()) as u64
            );
            format.generate(&mut stream, "Fremde Frage", 4)?;
            let after = format.generate(&mut stream, query, 6)?;
            assert_eq!(after.ids, before.ids);
            assert_eq!(stream.ticks(), 3 * (after.prefix + after.ids.len()) as u64);
            drop(stream);
            #[cfg(feature = "cuda")]
            if let Some(n) = device {
                let gpu = nerva::compute::CudaCompute::new(n)?;
                let mut stream = model.cuda_session(&gpu, trace)?;
                let accelerated = format.generate(&mut stream, query, 6)?;
                assert_eq!(after.ids, accelerated.ids);
            }
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn cpu_dialogue_is_continuous_and_restarts_at_new_questions() -> TokenResult<()> {
        round_trip(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn same_greedy_answers_on_cpu_after_cuda_training() -> TokenResult<()> {
        round_trip(Some(0))
    }
}
