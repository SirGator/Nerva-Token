//! H70-B: bounded, short-lived gain changes on the graph's actual synapses.

#[path = "edge_attribution.rs"]
pub(super) mod attribution;
#[path = "edge_continuous.rs"]
pub(super) mod continuous;
#[path = "edge_correction.rs"]
pub(super) mod correction;
#[path = "edge_credit.rs"]
pub(super) mod credit;
#[path = "edge_cross.rs"]
pub(super) mod cross;
#[path = "edge_diagnosis.rs"]
pub(super) mod diagnosis;
#[path = "edge_diversity.rs"]
pub(super) mod diversity;
#[path = "edge_dynamics.rs"]
pub(super) mod dynamics;
#[path = "edge_forecast_memory.rs"]
pub(super) mod forecast_memory;
#[path = "edge_joint.rs"]
pub(super) mod joint;
#[path = "edge_local.rs"]
pub(super) mod local;
#[path = "edge_novelty.rs"]
pub(super) mod novelty;
#[path = "edge_pattern.rs"]
pub(super) mod pattern;
#[path = "edge_periodic.rs"]
pub(super) mod periodic;
#[path = "edge_prediction.rs"]
pub(super) mod prediction;
#[path = "edge_read.rs"]
pub(super) mod read;
#[path = "edge_readout.rs"]
mod readout;
#[path = "edge_repetition.rs"]
pub(super) mod repetition;
#[path = "edge_revision.rs"]
pub(super) mod revision;
#[path = "edge_stream.rs"]
pub(super) mod stream;
#[path = "edge_surprise.rs"]
pub(super) mod surprise;
#[path = "edge_timeline.rs"]
pub(super) mod timeline;
#[path = "edge_transfer.rs"]
pub(super) mod transfer;

use super::*;
use nerva::{
    core::{NeuronId, SynapseId},
    runtime::iterative::{
        ContinuousExecutionTemplate, HaltingConfig, IterativeExecution, SignalChannel,
    },
};
use nerva_token::{SplitMix64, SynapticReadGate, SynapticWriteGate, TransmissionDynamics};
use readout::{Head, Standardization};
use std::collections::BTreeMap;

const SLOW: f32 = 0.9995;
const FAST: f32 = 0.98;
const MEAN: f32 = 0.98975;
const DELAYS: [usize; 5] = [0, 16, 64, 256, 1024];

fn shuffle<T>(values: &mut [T], seed: &mut SplitMix64) {
    for index in (1..values.len()).rev() {
        let other = (seed.next_u64() % (index as u64 + 1)) as usize;
        values.swap(index, other);
    }
}

fn filler(length: usize, seed: u64) -> Vec<usize> {
    let mut random = SplitMix64::new(seed);
    let mut tokens = Vec::new();
    while tokens.len() < length {
        let mut block: Vec<_> = (0..VALUES + COPY_WIDTH).collect();
        shuffle(&mut block, &mut random);
        tokens.extend(block);
    }
    tokens.truncate(length);
    tokens
}

#[derive(Clone, Copy)]
enum WriteStudy {
    Standard,
    Pattern(pattern::Mode),
    Prediction(prediction::Mode),
    RestoreForecast,
}

struct Graph {
    reads: read::Gates,
    release_before_revision: bool,
    write_study: WriteStudy,
    prefix_dynamics: Option<TransmissionDynamics>,
    boundary: continuous::Boundary,
    query_dynamics: Option<TransmissionDynamics>,
    template: ContinuousExecutionTemplate,
    drives: Vec<Vec<(NeuronId, f32)>>,
    standard: Standardization,
    permutation: Vec<usize>,
    inhibitory: Vec<SynapseId>,
    control: Vec<SynapseId>,
}

impl Graph {
    fn new(seed: u64) -> TokenResult<Self> {
        let size = ModelSize {
            neurons: 128,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: 1040,
            vocabulary_size: VOCABULARY as u64,
        };
        let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
        let drives: Vec<_> = (0..VOCABULARY)
            .map(|token| model.token_drive(token))
            .collect::<TokenResult<_>>()?;
        let template = model.execution().continuous_template()?;
        let mut calibration = Vec::new();
        for drive in &drives[..VOCABULARY - 1] {
            let mut lane = template.spawn(0)?;
            lane.run_inference(drive)?;
            calibration.push(lane.outputs().to_vec());
        }
        let edges = model.execution().edges();
        let mut random = SplitMix64::new(seed ^ 0x70b);
        let mut permutation: Vec<_> = (0..edges.len()).collect();
        shuffle(&mut permutation, &mut random);
        let mut inhibitory = Vec::new();
        let mut control = Vec::new();
        for (&id, &channel) in edges.synapse_ids().iter().zip(edges.channels()) {
            match channel {
                SignalChannel::Excitatory => control.push(id),
                SignalChannel::Inhibitory => inhibitory.push(id),
                SignalChannel::Gate => return Err("unexpected gate channel".into()),
            }
        }
        shuffle(&mut control, &mut random);
        control.truncate(inhibitory.len());
        assert_eq!(control.len(), inhibitory.len());
        Ok(Self {
            reads: read::Gates::default(),
            release_before_revision: false,
            write_study: WriteStudy::Standard,
            prefix_dynamics: None,
            boundary: continuous::Boundary::Rest,
            query_dynamics: None,
            template,
            drives,
            standard: Standardization::fit(&calibration),
            permutation,
            inhibitory,
            control,
        })
    }

    /// Fork the query boundary and install its transient edge state.
    fn read(
        &self,
        source: &IterativeExecution,
        gain: &[f32],
        silence: &[SynapseId],
        reset: bool,
        steps: u32,
    ) -> TokenResult<Vec<Vec<f32>>> {
        let mut lane = if reset {
            self.template.spawn(0)?
        } else {
            self.template
                .spawn_from_replay(&source.continuous_replay_point()?)?
        };
        if !silence.is_empty() {
            let network = lane.network_mut();
            for &id in silence {
                network
                    .synapse_mut(id)
                    .ok_or("missing ablated edge")?
                    .set_enabled(false);
            }
            lane.refresh_edges()?;
        }
        if !gain.is_empty() {
            lane.set_synaptic_trace(gain.to_vec())?;
            lane.set_synaptic_trace_read(true);
        }
        lane.set_synaptic_read_gate(self.reads.query);
        if self.query_dynamics.is_some() {
            lane.set_transmission_dynamics(self.query_dynamics)?;
        }
        self.read_keys(lane, steps)
    }

    fn read_keys(&self, mut lane: IterativeExecution, steps: u32) -> TokenResult<Vec<Vec<f32>>> {
        lane.set_halting(HaltingConfig::fixed(steps))?;
        let point = lane.continuous_replay_point()?;
        let mut responses = Vec::with_capacity(COPY_WIDTH);
        for drive in &self.drives[VALUES..VALUES + COPY_WIDTH] {
            lane.restore_continuous_replay_point(&point)?;
            let report = lane.run_inference(drive)?;
            assert_eq!(report.steps, steps);
            responses.push(lane.outputs().to_vec());
        }
        Ok(responses)
    }
}

/// A sweep carries parallel copies solely to compare counterfactuals.
/// Each individual read sees one scalar per synapse.
struct Traces {
    slow: Vec<f32>,
    fast: Vec<f32>,
    mean: Vec<f32>,
    unit: Vec<f32>,
    open: Vec<f32>,
    previous: Vec<f32>,
}

fn update(old: f32, retention: f32, change: f32) -> f32 {
    (retention * old + change).clamp(-0.9, 0.9)
}

fn local_change(
    edges: &nerva::runtime::iterative::EdgeTable,
    i: usize,
    previous: &[f32],
    current: &[f32],
) -> f32 {
    let polarity = if edges.channels()[i] == SignalChannel::Inhibitory {
        -1.0
    } else {
        1.0
    };
    let pre = previous[edges.sources()[i] as usize];
    let post = current[edges.targets()[i] as usize];
    0.225 * polarity * pre * post
}

impl Traces {
    fn new(lane: &IterativeExecution) -> Self {
        let zeros = || vec![0.0; lane.edges().len()];
        Self {
            slow: zeros(),
            fast: zeros(),
            mean: zeros(),
            unit: zeros(),
            open: zeros(),
            previous: vec![0.0; lane.edges().rows()],
        }
    }

    fn observe(&mut self, graph: &Graph, lane: &IterativeExecution, store: bool, distractor: bool) {
        let current = graph.standard.activity(lane.outputs());
        let edges = lane.edges();
        for i in 0..edges.len() {
            let association = local_change(edges, i, &self.previous, &current);
            let change = if store { association } else { 0.0 };
            self.slow[i] = update(self.slow[i], SLOW, change);
            self.fast[i] = update(self.fast[i], FAST, change);
            self.mean[i] = update(self.mean[i], MEAN, change);
            self.unit[i] = update(self.unit[i], 1.0, change);
            self.open[i] = update(
                self.open[i],
                SLOW,
                if distractor { association } else { change },
            );
        }
        self.previous = current;
    }

    /// Apply the read marker's one decay step. The marker never writes.
    fn after_marker(&self, graph: &Graph) -> BTreeMap<&'static str, Vec<f32>> {
        let decay = |trace: &[f32], rate: f32| trace.iter().map(|x| rate * x).collect::<Vec<_>>();
        let slow = decay(&self.slow, SLOW);
        let fast = decay(&self.fast, FAST);
        let mut mixed = slow.clone();
        for &edge in &graph.permutation[..slow.len() / 2] {
            mixed[edge] = fast[edge];
        }
        let shuffled = graph.permutation.iter().map(|&i| slow[i]).collect();
        BTreeMap::from([
            ("Slow", slow),
            ("Fast", fast),
            ("Mixed", mixed),
            ("Mean", decay(&self.mean, MEAN)),
            ("Unit", self.unit.clone()),
            ("Open", decay(&self.open, SLOW)),
            ("Shuffled", shuffled),
        ])
    }
}

fn episodes(
    graph: &Graph,
    rows: &[Vec<usize>],
    delays: &[usize],
    filler_seed: u64,
    mut observe: impl FnMut(usize, &IterativeExecution, &Traces, &[Vec<usize>]) -> TokenResult<()>,
) -> TokenResult<()> {
    let noise = filler(*delays.last().ok_or("missing delay")?, filler_seed);
    assert_eq!(rows.len() % COPY_WIDTH, 0);
    for group in rows.chunks_exact(COPY_WIDTH) {
        let writes = &group[0][..2 * COPY_WIDTH];
        for (index, row) in group.iter().enumerate() {
            assert_eq!(&row[..2 * COPY_WIDTH], writes);
            assert_eq!(row[FIRST_TARGET], VALUES + index);
        }
        let mut lane = graph.template.spawn(0)?;
        let mut traces = Traces::new(&lane);
        for (pos, &token) in writes.iter().enumerate() {
            lane.run_inference(&graph.drives[token])?;
            traces.observe(graph, &lane, pos % 2 == 1, false);
        }
        let mut seen = 0;
        for &delay in delays {
            for &token in &noise[seen..delay] {
                lane.run_inference(&graph.drives[token])?;
                traces.observe(graph, &lane, false, true);
            }
            seen = delay;
            let mut marker = graph
                .template
                .spawn_from_replay(&lane.continuous_replay_point()?)?;
            marker.run_inference(&graph.drives[VOCABULARY - 1])?;
            observe(delay, &marker, &traces, group)?;
        }
    }
    Ok(())
}
fn train(graph: &Graph, rows: &[Vec<usize>]) -> TokenResult<Head> {
    let mut features = Vec::new();
    let mut targets = Vec::new();
    episodes(graph, rows, &[0, 16], 701, |_, lane, traces, group| {
        let gains = traces.after_marker(graph);
        features.extend(graph.read(lane, &gains["Slow"], &[], false, 4)?);
        targets.extend(group.iter().map(|row| row[FIRST_TARGET + 1]));
        Ok(())
    })?;
    Head::fit(&features, &targets)
}

pub(super) fn run(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let graph = Graph::new(seed)?;
    let head = train(&graph, training)?;
    let substitutions = addresses::h70::write_pairs(test);
    let mut results = BTreeMap::<_, Vec<bool>>::new();
    let reference = graph.template.spawn(0)?;
    let first_step = graph.read(&reference, &[], &[], true, 1)?;
    let silent = graph.read(&reference, &[], &[], true, 4)?;
    episodes(&graph, test, &DELAYS, 709, |delay, lane, traces, group| {
        let gains = traces.after_marker(&graph);
        let slow = &gains["Slow"];
        let mut record = |arm: &'static str, responses: &[Vec<f32>]| {
            let hits = results.entry((delay, arm)).or_default();
            for (row, response) in group.iter().zip(responses) {
                hits.push(head.predict(response) == row[FIRST_TARGET + 1]);
            }
        };
        record("Full", &graph.read(lane, slow, &[], false, 4)?);
        record("ClearTrace", &graph.read(lane, &[], &[], false, 4)?);
        record("ClearBoth", &silent);
        record(
            "NoInhibition",
            &graph.read(lane, slow, &graph.inhibitory, true, 4)?,
        );
        record(
            "ExcitatoryControl",
            &graph.read(lane, slow, &graph.control, true, 4)?,
        );
        let one = graph.read(lane, slow, &[], true, 1)?;
        if one != first_step {
            return Err("information leaked through the first step from rest".into());
        }
        record("OneStep", &one);
        for (&arm, trace) in &gains {
            record(arm, &graph.read(lane, trace, &[], true, 4)?);
        }
        Ok(())
    })?;
    println!(
        "seed\tdelay\tcondition\tremoved_edges\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs"
    );
    for ((delay, arm), hits) in results {
        assert_eq!(hits.len(), test.len());
        let (query_correct, query_pairs) = contrastive_pairs(test, &hits);
        let write_correct = substitutions
            .iter()
            .filter(|&&(a, b)| hits[a] && hits[b])
            .count();
        if matches!(arm, "ClearBoth" | "OneStep") && write_correct != 0 {
            return Err("target leakage in edge controls".into());
        }
        let removed = match arm {
            "NoInhibition" | "ExcitatoryControl" => graph.inhibitory.len(),
            _ => 0,
        };
        println!(
            "{seed}\t{delay}\t{arm}\t{removed}\t{}\t{}\t{query_correct}\t{query_pairs}\t{write_correct}\t{}",
            hits.iter().filter(|&&hit| hit).count(),
            test.len(),
            substitutions.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_reads_are_isolated_and_need_a_second_step_from_rest() -> TokenResult<()> {
        let graph = Graph::new(607)?;
        let mut lane = graph.template.spawn(0)?;
        let mut traces = Traces::new(&lane);
        for token in [3, 0, 4, 1, 5, 0, 6, 2] {
            lane.run_inference(&graph.drives[token])?;
            traces.observe(&graph, &lane, token < VALUES, false);
        }
        let before = lane.outputs().to_vec();
        let base = lane.edges().amplitudes().to_vec();
        let gains = traces.after_marker(&graph);
        assert_eq!(gains["Open"], gains["Slow"]);
        let zero = vec![0.0; base.len()];
        let response = graph.read(&lane, &[], &[], true, 4)?;
        assert_eq!(response, graph.read(&lane, &zero, &[], true, 4)?);
        assert_ne!(response, graph.read(&lane, &gains["Slow"], &[], true, 4)?);
        assert_eq!(
            graph.read(&lane, &[], &[], true, 1)?,
            graph.read(&lane, &gains["Slow"], &[], true, 1)?
        );
        assert_eq!(lane.outputs(), before);
        assert_eq!(lane.edges().amplitudes(), base);
        assert_eq!(graph.template.spawn(0)?.edges().amplitudes(), base);
        assert_eq!(graph.inhibitory.len(), graph.control.len());
        Ok(())
    }

    #[test]
    fn copied_token_drives_reproduce_native_model_activity() -> TokenResult<()> {
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: 16,
            vocabulary_size: 8,
        };
        let mut original = TokenModel::from_size_with_seed(size, 73)?.into_model();
        let mut lane = original.execution().continuous_template()?.spawn(0)?;
        for token in [4, 2, 6, 1, 7] {
            let drive = original.token_drive(token)?;
            lane.run_inference(&drive)?;
            original.forward(token)?;
            assert_eq!(lane.outputs(), original.execution().outputs());
        }
        Ok(())
    }
}
