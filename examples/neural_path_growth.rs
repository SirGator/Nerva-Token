//! H102. Distinguish an absent path, a dormant edge and a parallel relay.
use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::IterativeExecution,
    training::{GradientGrowth, PhaseBudgets, PhaseScheduler, TrainingPhase, TransitionConfig},
};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult,
};

const V: usize = 8;
const BASE: usize = 5 * V;
const EDGES: usize = V + 2 * V * V;
const TICKS: usize = 4;
const MASK: u64 = (1 << BASE) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Cut,
    Mixed,
    Dormant,
    Weak,
}

#[derive(Clone, Copy)]
struct Case {
    seed: u64,
    shift: usize,
    first: usize,
    layout: Layout,
    relay: bool,
}

fn id(i: usize) -> NeuronId {
    NeuronId(i as u64)
}

impl Case {
    fn connected(self, i: usize) -> bool {
        match self.layout {
            Layout::Cut => false,
            Layout::Mixed => i / (V / 2) == self.first,
            _ => true,
        }
    }

    fn model(self) -> TokenResult<NeuralTokenModel> {
        let mut net = Network::new();
        for i in 0..BASE {
            net.add_neuron(Neuron::new(
                id(i),
                Position3D::new(i as f32, 0., 0.),
                Polarity::Excitatory,
                None,
                NeuronConfig::default(),
                SimTime::ZERO,
            )?)?;
        }
        let mut rng = SplitMix64::new(self.seed);
        let mut connect = |source, target, w| -> TokenResult<()> {
            let next = SynapseId(net.synapse_count() as u64 + 1);
            net.add_synapse(Synapse::new(
                next,
                id(source),
                id(target),
                Weight::new(w)?,
                1,
                true,
            )?)?;
            Ok(())
        };
        for i in 0..V {
            let r = 2 * V + i;
            let s = 3 * V + i;
            connect(i, r, rng.range(0.30, 0.45))?;
            let (to_output, to_sink) = if self.connected(i) { (r, s) } else { (s, r) };
            for j in 0..V {
                // Consume identical RNG draws in every condition.
                let sampled = rng.range(0.001, 0.003);
                let w = if self.layout == Layout::Dormant {
                    0.
                } else {
                    sampled
                };
                connect(to_output, V + j, w)?;
                connect(to_sink, 4 * V + j, w)?;
            }
        }
        let mut model = NeuralTokenModel::from_network(
            net,
            (0..V).map(id).collect(),
            (V..2 * V).map(id).collect(),
            NeuralTokenConfig {
                seed: self.seed,
                input_amplitude: 0.9,
                temperature: 0.125,
                learning_rate: 0.001,
            },
        )?;
        model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
        Ok(model)
    }

    fn examples(self) -> Vec<Vec<usize>> {
        (0..V)
            .map(|k| {
                let i = (k + self.first * V / 2) % V;
                vec![i, (i + self.shift) % V]
            })
            .collect()
    }
}

// IDs are 0..40 initially and each of the at most eight births appends one ID.
fn closure(net: &Network, positive: bool) -> [u64; 64] {
    assert!(net.neuron_count() < 64);
    let mut paths = [0u64; 64];
    for e in net
        .synapses()
        .filter(|e| e.is_enabled() && (!positive || e.weight().get() > 0.))
    {
        paths[e.pre().0 as usize] |= 1u64 << e.post().0;
    }
    for k in 0..net.neuron_count() {
        let downstream = paths[k];
        for row in &mut paths[..net.neuron_count()] {
            if *row & (1 << k) != 0 {
                *row |= downstream;
            }
        }
    }
    paths
}

fn original_paths(net: &Network) -> [u64; BASE] {
    let paths = closure(net, false);
    std::array::from_fn(|i| paths[i] & MASK)
}

// A positive directed path through the relay need not be fast enough
// for a particular four-tick response. Muting tests the actual response.
fn on_routes(paths: &[u64; 64]) -> usize {
    let inputs = paths[..V].iter().fold(0u64, |acc, &value| acc | value);
    (BASE..64)
        .filter(|&i| inputs & (1 << i) != 0 && (paths[i] >> V) & 255 != 0)
        .count()
}

// Single direct pulse from rest. In this four-tick task a first release
// reads a zero origin. Check the unmuted calculation against Fast for every
// trial before reading a second copy with only the appended edges muted.
fn replay(
    model: &NeuralTokenModel,
    examples: &[Vec<usize>],
    mute: bool,
) -> TokenResult<Vec<Vec<f32>>> {
    let source = model.execution();
    let mut net = source.network().clone();
    if mute {
        for j in EDGES..net.synapse_count() {
            net.synapse_mut(SynapseId(j as u64 + 1))
                .unwrap()
                .set_weight(Weight::new(0.)?)?;
        }
    }
    let mut lane = IterativeExecution::new_continuous(
        net,
        source.config().clone(),
        source.continuous_params().unwrap(),
    )?;
    let mut rows = Vec::new();
    for example in examples {
        lane.reset()?;
        for _ in 0..TICKS {
            lane.tick_inference(&[(id(example[0]), model.input_amplitude())])?;
        }
        rows.push(
            lane.outputs()[V..2 * V]
                .iter()
                .map(|x| x / model.temperature())
                .collect(),
        );
    }
    Ok(rows)
}

#[derive(Default)]
struct Score {
    hits: u8,
    loss: f64,
    margin: f64,
}

fn score(rows: &[Vec<f32>], examples: &[Vec<usize>]) -> Score {
    let mut score = Score::default();
    for (n, (row, example)) in rows.iter().zip(examples).enumerate() {
        let target = example[1];
        let best_other = row
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != target)
            .map(|(_, x)| *x)
            .fold(f32::NEG_INFINITY, f32::max);
        if row[target] > best_other {
            score.hits |= 1 << n;
        }
        score.margin += (f64::from(row[target]) - f64::from(best_other)) / rows.len() as f64;
        score.loss += row
            .iter()
            .map(|&x| (f64::from(x) - f64::from(row[target])).exp())
            .sum::<f64>()
            .ln()
            / rows.len() as f64;
    }
    score
}

fn run(case: Case, rule: ActivityTrace) -> TokenResult<()> {
    let mut model = case.model()?;
    let all = case.examples();
    let initial = original_paths(model.execution().network());
    for (i, &row) in initial[..V].iter().enumerate() {
        assert_eq!((row >> V) & 255, if case.connected(i) { 255 } else { 0 });
    }
    let mut learned = 0;
    let mut work = 0;
    let mut targets = 0;
    for (stage, updates, data) in [
        ("Start", 0, &all[..]),
        ("A", 64, &all[..4]),
        ("B", 64, &all[4..]),
        ("Both", 32, &all[..]),
    ] {
        let growth = case.relay.then_some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: model.execution().edges().rows() + 4,
            initial_weight: Weight::new(0.02)?,
        });
        for _ in 0..updates {
            let n = model.execution().edges().rows();
            let (report, plan) =
                model.train_activity_language_with_structure(rule, data, growth, None, None)?;
            work += n * TICKS * report.tokens;
            targets += report.tokens;
            if !plan.is_empty() {
                assert!(case.relay && stage != "Both");
                assert_eq!((plan.neurons.len(), plan.synapses.len()), (1, 2));
                let (a, b) = (&plan.synapses[0], &plan.synapses[1]);
                assert_eq!(a.post(), id(n));
                assert_eq!(b.pre(), id(n));
                let net = model.execution().network();
                assert!(
                    net.outgoing_synapses(a.pre())?
                        .any(|e| e.is_enabled() && e.post() == b.post())
                );
                assert_eq!(original_paths(net), initial);
            }
        }
        let mut rows = Vec::new();
        model.evaluate_activity_language_observed(rule, &all, |_, _, step| {
            rows.push(step.logits.clone())
        })?;
        assert_eq!(replay(&model, &all, false)?, rows);
        let muted = replay(&model, &all, true)?;
        let mut disconnected = None;
        for (row, example) in rows.iter().zip(&all) {
            if !case.connected(example[0]) {
                assert_eq!(disconnected.get_or_insert(row), &row);
            }
        }
        let a = score(&rows[..4], &all[..4]);
        let b = score(&rows[4..], &all[4..]);
        let off = score(&muted, &all);
        let off_a = score(&muted[..4], &all[..4]);
        let off_b = score(&muted[4..], &all[4..]);
        if stage == "A" {
            learned = a.hits;
        }
        let net = model.execution().network();
        assert_eq!(original_paths(net), initial);
        let positive = closure(net, true);
        let active = all
            .iter()
            .filter(|e| positive[e[0]] & (1 << (V + e[1])) != 0)
            .count();
        let paths = all
            .iter()
            .filter(|e| initial[e[0]] & (1 << (V + e[1])) != 0)
            .count();
        let born = net.neuron_count() - BASE;
        assert_eq!(net.synapse_count(), EDGES + 2 * born);
        println!(
            "{}\t{}\t{}\t{:?}\t{}\t{stage}\t{targets}\t{work}\t{born}\t{paths}\t{active}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{}\t{:.9}\t{}\t{}\t{:.9}\t{:.9}\t{}",
            case.seed,
            case.shift,
            case.first,
            case.layout,
            if case.relay { "Relay" } else { "Fixed" },
            a.hits.count_ones(),
            b.hits.count_ones(),
            (a.hits & learned).count_ones(),
            a.loss,
            b.loss,
            a.margin,
            b.margin,
            off.hits.count_ones(),
            off.loss,
            off_a.hits.count_ones(),
            off_b.hits.count_ones(),
            off_a.margin,
            off_b.margin,
            on_routes(&positive)
        );
        if stage == "B" {
            let change = model
                .observe_training_quality(
                    -b.loss as f32,
                    PhaseBudgets {
                        updates: work as u64,
                        ..PhaseBudgets::default()
                    },
                )?
                .unwrap();
            assert_eq!(change.to, TrainingPhase::Consolidation);
        }
    }
    Ok(())
}

fn main() -> TokenResult<()> {
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    println!(
        "seed\tshift\tfirst_half\tlayout\tarm\tstage\ttrain_targets\tcell_ticks\tborn\tpaths\tpositive\thits_a\thits_b\tretained_a\tnll_a\tnll_b\tmargin_a\tmargin_b\tmuted_hits\tmuted_nll\tmuted_a\tmuted_b\tmuted_margin_a\tmuted_margin_b\tpositive_relays"
    );
    for seed in 13501..=13503 {
        for shift in 0..V {
            for first in 0..2 {
                for layout in [Layout::Cut, Layout::Mixed, Layout::Dormant, Layout::Weak] {
                    for relay in [false, true] {
                        run(
                            Case {
                                seed,
                                shift,
                                first,
                                layout,
                                relay,
                            },
                            rule,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reachability_detector_distinguishes_a_missing_edge_from_a_zero_edge() -> TokenResult<()> {
    let base = Case {
        seed: 13501,
        shift: 0,
        first: 0,
        layout: Layout::Cut,
        relay: false,
    }
    .model()?;
    let mut net = base.execution().network().clone();
    let before = original_paths(&net);
    let bridge = SynapseId(EDGES as u64 + 1);
    net.add_synapse(Synapse::new(
        bridge,
        id(2 * V),
        id(V),
        Weight::new(0.)?,
        1,
        true,
    )?)?;
    assert_ne!(original_paths(&net), before);
    assert_eq!(original_paths(&net)[0] & (1 << V), 1 << V);
    assert_eq!(closure(&net, true)[0] & (1 << V), 0);
    net.synapse_mut(bridge)
        .unwrap()
        .set_weight(Weight::new(0.01)?)?;
    assert_eq!(closure(&net, true)[0] & (1 << V), 1 << V);
    Ok(())
}
