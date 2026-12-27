//! H104. Form genuinely absent contacts using the native Fast token stream.
//! H107. Compare resting-output penalties via --homeostasis.
use nerva::{
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    development::{ActivityFormation, ActivityFormationConfig},
    math::Position3D,
    primitives::Weight,
};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, OutputHomeostasis, SplitMix64,
    SynapticWriteGate, TokenResult,
};

const N: usize = 8;
const V: usize = 2 * N;
const X: usize = 2 * V; // first source
const Y: usize = X + N; // first receiver
const CELLS: usize = Y + N;
const EDGES: usize = 3 * N;
const STEPS: usize = 12;
const SAMPLES: usize = N * N * STEPS;
const THRESHOLD: f64 = 0.0015;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Fixed,
    Paired,
    Shift,
    Balanced,
}

fn id(i: usize) -> NeuronId {
    NeuronId(i as u64)
}

fn model(seed: u64) -> TokenResult<NeuralTokenModel> {
    let mut net = Network::new();
    for i in 0..CELLS {
        let x = if i < X {
            1. + i as f32
        } else {
            (i - X) as f32 * 0.001
        };
        net.add_neuron(Neuron::new(
            id(i),
            Position3D::new(x, 0., 0.),
            Polarity::Excitatory,
            None,
            Default::default(),
            SimTime::ZERO,
        )?)?;
    }
    let mut rng = SplitMix64::new(seed);
    for i in 0..N {
        for (u, v) in [(i, X + i), (N + i, Y + i), (Y + i, V + N + i)] {
            net.add_synapse(Synapse::new(
                SynapseId(net.synapse_count() as u64 + 1),
                id(u),
                id(v),
                Weight::new(rng.range(0.35, 0.45))?,
                1,
                true,
            )?)?;
        }
    }
    NeuralTokenModel::from_network(
        net,
        (0..V).map(id).collect(),
        (V..X).map(id).collect(),
        NeuralTokenConfig {
            seed,
            ..Default::default()
        },
    )
}

fn rule() -> TokenResult<ActivityTrace> {
    Ok(ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    })
}

fn permutation(seed: u64) -> [usize; N] {
    let mut rng = SplitMix64::new(seed);
    let mut p = std::array::from_fn(|i| i);
    for i in (1..N).rev() {
        p.swap(i, (rng.next_u64() % (i + 1) as u64) as usize);
    }
    p
}

struct Schedule {
    order: [usize; N],
    target: [usize; N],
    alternative: [usize; N],
}

impl Schedule {
    fn new(seed: u64, rotation: usize) -> Self {
        let order = permutation(seed + 100_000);
        let target = permutation(seed + 200_000).map(|j| (j + rotation) % N);
        let mut alternative = [0; N];
        for i in 0..N {
            alternative[order[(i + 1) % N]] = target[order[i]];
        }
        Self {
            order,
            target,
            alternative,
        }
    }

    fn episodes(&self, arm: Arm) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..N).flat_map(move |block| {
            let lag = match arm {
                Arm::Shift => 1,
                Arm::Balanced => block,
                _ => 0,
            };
            (0..N).map(move |episode| {
                let t = (block + episode) % N;
                (self.order[(t + lag) % N], N + self.target[self.order[t]])
            })
        })
    }
}

// Independent raw moments for the observed separation and false positives.
// They are never supplied to formation or training.
#[derive(Default)]
struct Moments {
    x: [f64; V],
    y: [f64; N],
    xy: [[f64; N]; V],
}

impl Moments {
    fn record(&mut self, old: &[f32], new: &[f32]) {
        for (j, &value) in new[Y..].iter().enumerate() {
            self.y[j] += f64::from(value.abs());
        }
        for (i, &value) in old[X..].iter().enumerate() {
            let x = f64::from(value.abs());
            self.x[i] += x;
            for (j, &v) in new[Y..].iter().enumerate() {
                self.xy[i][j] += x * f64::from(v.abs());
            }
        }
    }

    fn ranges(&self, targets: &[usize; N]) -> (f64, f64) {
        let n = SAMPLES as f64;
        let (mut weakest, mut strongest) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, row) in self.xy.iter().enumerate() {
            for (j, &sum) in row.iter().enumerate() {
                if X + i == Y + j {
                    continue;
                }
                let cov = sum / n - (self.x[i] / n) * (self.y[j] / n);
                if targets.get(i) == Some(&j) {
                    weakest = weakest.min(cov);
                } else {
                    strongest = strongest.max(cov);
                }
            }
        }
        (weakest, strongest)
    }
}

fn observe(
    m: &mut NeuralTokenModel,
    plan: &Schedule,
    arm: Arm,
    weight: f32,
) -> TokenResult<(ActivityFormation, Moments)> {
    let cfg = ActivityFormationConfig {
        radius: 0.05,
        candidates_per_target: V - 1,
        min_samples: SAMPLES,
        min_covariance: THRESHOLD,
        max_new_synapses: N,
        initial_weight: Weight::new(weight)?,
        delay_us: 1,
    };
    let receivers = (Y..CELLS).map(id).collect::<Vec<_>>();
    let mut selector = ActivityFormation::new(m.execution(), &receivers, cfg)?;
    let mut audit = Moments::default();
    let mut samples = 0;
    assert!(
        m.execution()
            .neuron_ids()
            .iter()
            .copied()
            .eq((0..CELLS).map(id))
    );
    for (stimulus, context) in plan.episodes(arm) {
        m.reset_state()?;
        m.clear_synaptic_trace();
        let mut stream = m.activity_stream(&[1.; 4], rule()?)?;
        for t in 0..STEPS {
            stream.tick(match t {
                0 => Some(stimulus),
                1 => Some(context),
                _ => None,
            })?;
            let lane = stream.execution();
            selector.observe(lane)?;
            audit.record(lane.state().previous_outputs(), lane.outputs());
            samples += 1;
        }
    }
    assert_eq!(samples, SAMPLES);
    Ok((selector, audit))
}

// Directed positive-weight reachability, independent of any four-tick response.
fn paths(net: &Network, targets: &[usize; N]) -> usize {
    let mut rows = [0u64; CELLS];
    for syn in net
        .synapses()
        .filter(|e| e.is_enabled() && e.weight().get() > 0.)
    {
        rows[syn.pre().0 as usize] |= 1 << syn.post().0;
    }
    for k in 0..CELLS {
        let through = rows[k];
        for row in &mut rows {
            if *row & (1 << k) != 0 {
                *row |= through;
            }
        }
    }
    targets
        .iter()
        .enumerate()
        .filter(|&(i, j)| rows[i] & (1 << (V + N + j)) != 0)
        .count()
}

fn probe(m: &mut NeuralTokenModel, token: Option<usize>) -> TokenResult<Vec<f32>> {
    m.reset_state()?;
    m.clear_synaptic_trace();
    let mut lane = m.activity_stream(&[1.; 4], rule()?)?;
    for t in 0..4 {
        lane.tick(if t == 0 { token } else { None })?;
    }
    Ok(lane.observe()?.features)
}

fn wins(row: &[f32], j: usize) -> bool {
    row.iter().enumerate().all(|(k, &h)| k == j || h < row[j])
}

fn report(
    m: &mut NeuralTokenModel,
    s: &Schedule,
    label: &str,
    stage: &str,
    extended: bool,
) -> TokenResult<()> {
    let graph = m.execution().network();
    assert_eq!(graph.neuron_count(), CELLS);
    let added = graph.synapse_count() - EDGES;
    let new_to = |targets: &[usize; N]| {
        graph
            .synapses()
            .filter(|e| {
                let src = e.pre().0 as usize;
                (X..Y).contains(&src) && e.post() == id(Y + targets[src - X])
            })
            .count()
    };
    let counts = (
        new_to(&s.target),
        new_to(&s.alternative),
        paths(graph, &s.target),
    );
    let quiet = probe(m, None)?;
    let min = quiet[N..].iter().copied().fold(f32::INFINITY, f32::min);
    let max = quiet[N..].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = f64::from(max) - f64::from(min);
    let (mut raw, mut tied) = (0, 0);
    let (mut centered, mut strong) = (0, 0);
    let (mut hits, mut alternate, mut contexts) = (0, 0, 0);
    let (mut sum, mut minimum, mut loss) = (0., f64::INFINITY, 0.);
    for i in 0..N {
        let row = probe(m, Some(i))?;
        let expected = N + s.target[i];
        let delta = f64::from(row[expected]) - f64::from(quiet[expected]);
        sum += delta;
        strong += usize::from(delta >= 0.005);
        centered += usize::from(
            row.iter()
                .zip(&quiet)
                .enumerate()
                .all(|(j, (&h, &q))| j == expected || f64::from(h) - f64::from(q) < delta),
        );
        minimum = minimum.min(delta);
        if extended {
            // Match NeuralTokenSession::greedy_next, including its tie rule.
            let (winner, _) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            raw += usize::from(winner == expected);
            tied += usize::from(!wins(&row, winner));
        }
        hits += usize::from(wins(&row, expected));
        alternate += usize::from(wins(&row, N + s.alternative[i]));
        contexts += usize::from(wins(&probe(m, Some(N + i))?, N + i));
        loss += row
            .iter()
            .map(|&h| {
                ((f64::from(h) - f64::from(row[expected])) / f64::from(m.temperature())).exp()
            })
            .sum::<f64>()
            .ln();
    }
    let extra = if extended {
        format!("\t{raw}\t{tied}")
    } else {
        String::new()
    };
    println!(
        "{label}\t{stage}\t{added}\t{}\t{}\t{}\t{hits}\t{alternate}\t{contexts}\t{minimum:.9}\t{:.9}\t{:.9}\t{centered}\t{strong}\t{span:.9}{extra}",
        counts.0,
        counts.1,
        counts.2,
        sum / N as f64,
        loss / N as f64
    );
    Ok(())
}

fn run(
    seed: u64,
    rotation: usize,
    arm: Arm,
    weight: f32,
    strength: Option<f32>,
) -> TokenResult<()> {
    let s = Schedule::new(seed, rotation);
    let mut m = model(seed)?;
    let original = m.execution().network().clone();
    let (mut selector, audit) = observe(&mut m, &s, arm, weight)?;
    let (weakest, strongest) = audit.ranges(&s.target);
    let prefix = strength
        .map(|v| format!("{weight}\t{v}\t"))
        .unwrap_or_default();
    let label = format!("{prefix}{seed}\t{rotation}\t{arm:?}\t{weakest:.9}\t{strongest:.9}");
    report(&mut m, &s, &label, "Before", strength.is_some())?;
    if arm != Arm::Fixed {
        let added = m.form_activity_synapses(&mut selector)?;
        assert_eq!(m.execution().network().synapse_count(), EDGES + added);
        assert_eq!(m.form_activity_synapses(&mut selector)?, 0);
    }
    let graph = m.execution().network();
    for old in original.synapses() {
        assert_eq!(graph.synapse(old.id()), Some(old));
    }
    for added in graph
        .synapses()
        .filter(|e| original.synapse(e.id()).is_none())
    {
        assert!(added.is_enabled() && added.is_plastic());
        assert_eq!(added.weight().get(), weight);
    }
    report(&mut m, &s, &label, "After", strength.is_some())?;
    let batch = s
        .target
        .iter()
        .enumerate()
        .map(|(i, j)| vec![i, N + j])
        .collect::<Vec<_>>();
    for _ in 0..64 {
        let r = if let Some(strength) = strength {
            m.train_activity_language_homeostatic(
                rule()?,
                &batch,
                OutputHomeostasis { strength, ticks: 4 },
            )?
        } else {
            m.train_activity_language(rule()?, &batch)?
        };
        assert_eq!(r.tokens, N);
        assert!(r.loss.is_finite());
    }
    report(&mut m, &s, &label, "Trained", strength.is_some())
}

const ARMS: [Arm; 4] = [Arm::Fixed, Arm::Paired, Arm::Shift, Arm::Balanced];

fn main() -> TokenResult<()> {
    const HEADER: &str = "seed\trotation\tarm\tmin_expected_cov\tmax_other_cov\tstage\tformed\tcorrect_edges\tshift_edges\tpaths\thits\tshift_hits\tcontexts\tmin_delta\tmean_delta\tnll\tcentered_hits\tstrong\tquiet_span";
    let (weights, strengths, arms): (&[f32], &[Option<f32>], &[Arm]) =
        match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
            [] => (&[0.1], &[None], &ARMS),
            [flag] if flag == "--strong" => (&[0.4], &[None], &ARMS),
            [flag] if flag == "--homeostasis" => {
                (&[0.1, 0.4], &[Some(0.), Some(2.), Some(16.)], &ARMS)
            }
            [flag] if flag == "--homeostasis-extra" => {
                (&[0.1, 0.4], &[Some(4.), Some(8.)], &[Arm::Paired])
            }
            _ => {
                return Err(
                    "expected no arguments, --strong, --homeostasis or --homeostasis-extra".into(),
                );
            }
        };
    if strengths[0].is_some() {
        println!("weight\tstrength\t{HEADER}\traw_hits\ttied");
    } else {
        println!("{HEADER}");
    }
    for &weight in weights {
        for &strength in strengths {
            for seed in 13501..=13503 {
                for rotation in 0..N {
                    for &arm in arms {
                        run(seed, rotation, arm, weight, strength)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_token_marginals_with_or_without_a_mapping() {
        for seed in 13501..=13503 {
            let mut covered = [[0; N]; N];
            for index in 0..N {
                let s = Schedule::new(seed, index);
                for (i, &j) in s.target.iter().enumerate() {
                    covered[i][j] += 1;
                }
                for arm in ARMS {
                    let mut pairs = [[0; N]; N];
                    for (i, c) in s.episodes(arm) {
                        pairs[i][c - N] += 1;
                    }
                    for (i, row) in pairs.iter().enumerate() {
                        assert_eq!(row.iter().sum::<usize>(), N);
                        assert_eq!(pairs.iter().map(|r| r[i]).sum::<usize>(), N);
                        assert_ne!(s.target[i], s.alternative[i]);
                        match arm {
                            Arm::Balanced => assert_eq!(row, &[1; N]),
                            Arm::Shift => assert_eq!(row[s.alternative[i]], N),
                            _ => assert_eq!(row[s.target[i]], N),
                        }
                    }
                }
            }
            assert_eq!(covered, [[1; N]; N]);
        }
    }

    #[test]
    fn no_stimulus_can_reach_any_readout_at_start() -> TokenResult<()> {
        let mut m = model(13501)?;
        let base = probe(&mut m, None)?;
        for rotation in 0..N {
            assert_eq!(
                paths(
                    m.execution().network(),
                    &Schedule::new(13501, rotation).target
                ),
                0
            );
            assert_eq!(probe(&mut m, Some(rotation))?, base);
            assert!(wins(&probe(&mut m, Some(N + rotation))?, N + rotation));
        }
        assert!(!wins(&base, 0));
        Ok(())
    }
}

#[cfg(test)]
#[path = "neural_formation/rest.rs"]
mod rest;
