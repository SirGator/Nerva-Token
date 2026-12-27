//! H102. Distances and causal activity differences on the untrained H101 graph.
use nerva::core::{NeuronId, Polarity};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult,
};
use std::collections::{BTreeMap, VecDeque};

const VOCAB: usize = 135;
const STEPS: usize = 32;
const LEVELS: [f64; 4] = [0., 1e-6, 1e-4, 1e-3];
const TICKS: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32];

#[derive(Clone, Copy, PartialEq, Debug)]
struct Paths {
    hops: usize,
    ways: [u64; 2], // positive, negative
}

fn shortest(edges: &[Vec<(usize, bool)>], start: usize) -> Vec<Paths> {
    let mut paths = vec![
        Paths {
            hops: usize::MAX,
            ways: [0; 2]
        };
        edges.len()
    ];
    let mut queue = VecDeque::from([start]);
    paths[start] = Paths {
        hops: 0,
        ways: [1, 0],
    };
    while let Some(i) = queue.pop_front() {
        let Paths { hops, ways } = paths[i];
        for &(j, negative) in &edges[i] {
            if paths[j].hops == usize::MAX {
                paths[j].hops = hops + 1;
                queue.push_back(j);
            }
            if paths[j].hops == hops + 1 {
                for (sign, n) in ways.into_iter().enumerate() {
                    let count = &mut paths[j].ways[sign ^ usize::from(negative)];
                    *count = count.checked_add(n).unwrap();
                }
            }
        }
    }
    paths
}

fn topology(model: &NeuralTokenModel) -> TokenResult<Vec<Vec<Paths>>> {
    let network = model.execution().network();
    let mut edges = vec![Vec::new(); network.neuron_count()];
    let id = |x: NeuronId| x.get() as usize;
    for syn in network.synapses() {
        assert!(syn.is_enabled() && syn.weight().get() > 0.);
        let negative = network.neuron(syn.pre()).unwrap().polarity() == Polarity::Inhibitory;
        edges[id(syn.pre())].push((id(syn.post()), negative));
    }
    let table = model
        .input_ids()
        .iter()
        .map(|&x| {
            let paths = shortest(&edges, id(x));
            model
                .output_ids()
                .iter()
                .map(|&y| paths[id(y)])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // Independent check in the other direction, traversing actual inbound lists.
    for (j, &target) in model.output_ids().iter().enumerate() {
        let mut d = vec![usize::MAX; edges.len()];
        d[id(target)] = 0;
        let mut layer = vec![target];
        let mut hops = 0;
        while !layer.is_empty() {
            hops += 1;
            let mut next = Vec::new();
            for node in layer {
                for edge in network.incoming_synapses(node)? {
                    if d[id(edge.pre())] == usize::MAX {
                        d[id(edge.pre())] = hops;
                        next.push(edge.pre());
                    }
                }
            }
            layer = next;
        }
        for (i, &x) in model.input_ids().iter().enumerate() {
            assert_eq!(table[i][j].hops, d[id(x)]);
        }
    }
    Ok(table)
}

fn response(
    model: &mut NeuralTokenModel,
    prefix: &[usize],
    stimulus: Option<usize>,
    scale: f32,
) -> TokenResult<Vec<Vec<f32>>> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let temperature = model.temperature();
    let mut stream = model.activity_stream(&[1.; 4], rule)?;
    for &token in prefix {
        for phase in 0..4 {
            stream.tick((phase == 0).then_some(token))?;
        }
    }
    (1..=STEPS)
        .map(|t| {
            stream.tick(if t == 1 { stimulus } else { None })?;
            let step = stream.observe()?;
            for (&h, &z) in step.features.iter().zip(&step.logits) {
                assert!(h.is_finite() && h.abs() <= 1.);
                assert_eq!(h / temperature, z);
            }
            Ok(step.features)
        })
        .collect()
}

#[derive(Default)]
struct Stats {
    abs: Vec<f64>,
    mixed: usize,
    causal: usize,
    positive: usize,
    near: usize,
    saturated: usize,
    now: [usize; 4],
    ever: [usize; 4],
}

fn crossed(delta: f64) -> [bool; 4] {
    LEVELS.map(|level| delta > 0. && delta >= level)
}

impl Stats {
    fn record(&mut self, p: Paths, t: usize, h: f32, base: f32, arrival: [usize; 4]) {
        let delta = (f64::from(h) - f64::from(base)).abs();
        self.abs.push(delta);
        self.mixed += usize::from(!p.ways.contains(&0));
        self.causal += usize::from(t > p.hops);
        self.positive += usize::from(h > base);
        let magnitude = h.abs().max(base.abs());
        let ulp = f64::from(magnitude.next_up() - magnitude);
        self.near += usize::from(delta > 0. && delta <= 4. * ulp);
        self.saturated += usize::from(magnitude >= 0.99);
        for (i, pass) in crossed(delta).into_iter().enumerate() {
            self.now[i] += usize::from(pass);
            self.ever[i] += usize::from(arrival[i] > 0);
        }
    }
    fn print(&mut self) {
        self.abs.sort_unstable_by(f64::total_cmp);
        let n = self.abs.len();
        let q = |percent: usize| self.abs[(percent * n).div_ceil(100) - 1];
        print!(
            "\t{n}\t{}\t{}\t{}\t{}\t{}",
            self.mixed, self.causal, self.positive, self.near, self.saturated
        );
        for k in self.now.iter().chain(&self.ever) {
            print!("\t{k}");
        }
        println!("\t{:.9e}\t{:.9e}\t{:.9e}", q(50), q(95), q(100));
    }
}

fn main() -> TokenResult<()> {
    let pairs = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--pairs" => true,
        _ => return Err("expected no arguments or --pairs".into()),
    };
    if pairs {
        print!(
            "seed\tcondition\tinput\toutput\thops\tpaths_pos\tpaths_neg\tfirst_nonzero\tfirst_e6\tfirst_e4\tfirst_e3"
        );
        for t in TICKS {
            print!("\tdelta_{t}");
        }
        println!();
    } else {
        println!(
            "seed\tcondition\ttick\thops\tpairs\tmixed_sign\treachable\tpositive\twithin_4ulp\tsaturated\tnonzero\tge_e6\tge_e4\tge_e3\tever_nonzero\tever_e6\tever_e4\tever_e3\tmedian\tp95\tmax"
        );
    }
    let mut rng = SplitMix64::new(102000);
    let prefix = (0..4)
        .map(|_| (rng.next_u64() % VOCAB as u64) as usize)
        .collect::<Vec<_>>();
    eprintln!("prefix {prefix:?}");
    let mut summary = BTreeMap::new();
    for seed in 13501..=13503 {
        let options = NeuralTokenConfig {
            seed,
            ..Default::default()
        };
        let mut model = NeuralTokenModel::from_size(1000, VOCAB, 16, options)?;
        let paths = topology(&model)?;
        let empty = &[][..];
        for (name, context, scale) in [
            ("Rest", empty, 0.65),
            ("NoWrite", empty, 0.),
            ("Prefix", &prefix[..], 0.65),
            ("PrefixNoWrite", &prefix[..], 0.),
        ] {
            let base = response(&mut model, context, None, scale)?;
            if context.is_empty() {
                assert!(base.iter().flatten().all(|&h| h == 0.));
            }
            for (i, row) in paths.iter().enumerate() {
                let signal = response(&mut model, context, Some(i), scale)?;
                for (j, &p) in row.iter().enumerate() {
                    let mut first = [0; 4]; // 0 means no response through tick 32
                    let delta = |t: usize| f64::from(signal[t - 1][j]) - f64::from(base[t - 1][j]);
                    for t in 1..=STEPS {
                        let d = delta(t);
                        assert!(d == 0. || t > p.hops, "response before causal horizon");
                        for (level, hit) in crossed(d.abs()).into_iter().enumerate() {
                            if hit && first[level] == 0 {
                                first[level] = t;
                            }
                        }
                        if !pairs && TICKS.contains(&t) {
                            for (s, hops) in [(seed, p.hops), (seed, 0), (0, p.hops), (0, 0)] {
                                summary
                                    .entry((s, name, t, hops))
                                    .or_insert_with(Stats::default)
                                    .record(p, t, signal[t - 1][j], base[t - 1][j], first);
                            }
                        }
                    }
                    if pairs {
                        print!(
                            "{seed}\t{name}\t{i}\t{j}\t{}\t{}\t{}",
                            p.hops, p.ways[0], p.ways[1]
                        );
                        for tick in first {
                            print!("\t{tick}");
                        }
                        for tick in TICKS {
                            print!("\t{:.9e}", delta(tick));
                        }
                        println!();
                    }
                }
            }
            assert_eq!(base, response(&mut model, context, None, scale)?);
        }
    }
    for ((seed, name, t, hops), mut stats) in summary {
        print!("{seed}\t{name}\t{t}\t{hops}");
        stats.print();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_paths_count_only_shortest_directed_routes() {
        let g = vec![
            vec![(1, false), (2, false)],
            vec![(3, false)],
            vec![(3, true)],
            vec![(1, false)],
            vec![(3, true)],
        ];
        let p = shortest(&g, 0);
        assert_eq!(
            p[3],
            Paths {
                hops: 2,
                ways: [1, 1]
            }
        );
        assert_eq!(
            p[1],
            Paths {
                hops: 1,
                ways: [1, 0]
            }
        );
        assert_eq!(p[4].hops, usize::MAX);
    }
    #[test]
    fn two_equal_relay_paths_can_cancel_exactly() -> TokenResult<()> {
        use nerva::{
            core::{Network, Neuron, SimTime, Synapse, SynapseId},
            math::Position3D,
            primitives::Weight,
        };
        for cancellation in [false, true] {
            let mut network = Network::new();
            for id in 0..4 {
                network.add_neuron(Neuron::new(
                    NeuronId(id),
                    Position3D::new(id as f32, 0., 0.),
                    if id == 2 && cancellation {
                        Polarity::Inhibitory
                    } else {
                        Polarity::Excitatory
                    },
                    None,
                    Default::default(),
                    SimTime::ZERO,
                )?)?;
            }
            for (i, (a, b)) in [(0, 1), (0, 2), (1, 3), (2, 3)].into_iter().enumerate() {
                network.add_synapse(Synapse::new(
                    SynapseId(i as u64 + 1),
                    NeuronId(a),
                    NeuronId(b),
                    Weight::new(0.1)?,
                    1,
                    true,
                )?)?;
            }
            let mut model = NeuralTokenModel::from_network(
                network,
                vec![NeuronId(0)],
                vec![NeuronId(3)],
                Default::default(),
            )?;
            let p = topology(&model)?[0][0];
            assert_eq!(p.hops, 2);
            assert_eq!(p.ways, if cancellation { [1, 1] } else { [2, 0] });
            let signal = response(&mut model, &[], Some(0), 0.65)?;
            assert_eq!(signal[0][0], 0.);
            assert_eq!(signal[1][0], 0.);
            assert_eq!(signal[2][0] == 0., cancellation);
        }
        Ok(())
    }
    #[test]
    fn thresholds_distinguish_zero_and_one_ulp() {
        let mut s = Stats::default();
        for h in [1., 1.0_f32.next_down()] {
            s.record(
                Paths {
                    hops: 1,
                    ways: [1, 0],
                },
                2,
                h,
                1.,
                [0; 4],
            );
        }
        assert_eq!(s.now, [1, 0, 0, 0]);
        assert_eq!(s.near, 1);
        assert_eq!(s.saturated, 2);
        assert_eq!(crossed(1e-4), [true, true, true, false]);
    }
}
