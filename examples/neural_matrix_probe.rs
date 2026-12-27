//! H102. Approximate a predeclared eight-token matrix using graph weights.
use nerva::core::{Network, NeuronId, Synapse, SynapseId};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SynapticWriteGate, TokenResult,
};
use std::io::{self, Write};
use std::time::Instant;

const VOCAB: usize = 8;
const NEURONS: usize = 96;
const FREQUENCIES: [u32; VOCAB] = [40, 20, 12, 8, 6, 5, 5, 4];

fn target_weight(input: usize, output: usize) -> u32 {
    FREQUENCIES[(output + VOCAB - ((input + 3) % VOCAB)) % VOCAB]
}

fn retarget(graph: &mut Network, edge: SynapseId, target: NeuronId) -> TokenResult<()> {
    let synapse = graph.remove_synapse(edge)?;
    graph.add_synapse(Synapse::new(
        edge,
        synapse.pre(),
        target,
        synapse.weight(),
        synapse.delay_us(),
        synapse.is_plastic(),
    )?)?;
    Ok(())
}

fn route_ports(graph: &mut Network, inputs: &[NeuronId], outputs: &[NeuronId]) -> TokenResult<()> {
    // The H101 seed puts one inhibitory cell in each five-cell core group.
    let relays = (0..)
        .filter(|offset| offset % 5 != 4)
        .map(|offset| NeuronId((2 * VOCAB + offset) as u64));
    for (&input, relay) in inputs.iter().zip(relays) {
        let (first_id, has_route) = {
            let mut edges = graph.outgoing_synapses(input)?;
            let first = edges.next().expect("seed graph has outgoing edges");
            let has_route = first.post() == relay || edges.any(|edge| edge.post() == relay);
            (first.id(), has_route)
        };
        if !has_route {
            retarget(graph, first_id, relay)?;
        }
        let relay_edges = graph.outgoing_synapse_ids(relay).to_vec();
        assert_eq!(relay_edges.len(), outputs.len());
        for (&edge, &output) in relay_edges.iter().zip(outputs) {
            retarget(graph, edge, output)?;
        }
    }
    graph.validate_indices()?;
    Ok(())
}

#[derive(Default)]
struct Metrics {
    rows: usize,
    correct: usize,
    sum_kl: f64,
    max_tv: f64,
}

impl Metrics {
    fn add(&mut self, input: usize, logits: &[f32]) {
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|value| value.is_finite()));
        let (winner, &max_logit) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let log_partition = f64::from(max_logit)
            + logits
                .iter()
                .map(|&x| (f64::from(x) - f64::from(max_logit)).exp())
                .sum::<f64>()
                .ln();
        let mut variation = 0.0;
        for (output, &logit) in logits.iter().enumerate() {
            let goal = f64::from(target_weight(input, output)) / 100.0;
            let log_p = f64::from(logit) - log_partition;
            self.sum_kl += goal * (goal.ln() - log_p);
            variation += (goal - log_p.exp()).abs();
        }
        self.max_tv = self.max_tv.max(variation / 2.0);
        self.correct += usize::from(winner == (input + 3) % VOCAB);
        self.rows += 1;
    }
}

#[derive(Clone, Copy)]
enum Context {
    Isolated,
    Prefix,
    HeldOut,
}

fn score(
    model: &mut NeuralTokenModel,
    rule: ActivityTrace,
    context: Context,
) -> TokenResult<Metrics> {
    let mut result = Metrics::default();
    let with_prefix = !matches!(context, Context::Isolated);
    for prefix in 0..if with_prefix { VOCAB } else { 1 } {
        for input in 0..VOCAB {
            if matches!(context, Context::HeldOut) && (prefix + VOCAB - input) % VOCAB < 4 {
                continue;
            }
            model.reset_state()?;
            model.clear_synaptic_trace();
            let mut session = model.session(rule)?;
            if with_prefix {
                session.push_token(prefix)?;
            }
            result.add(input, &session.push_token(input)?.logits);
        }
    }
    Ok(result)
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (seed, arm, limit, background) = match args.as_slice() {
        [seed, arm] => (seed, arm, 512, false),
        [seed, arm, limit] if limit == "8192" => (seed, arm, 8192, false),
        [seed, arm, limit, history] if limit == "8192" && history == "background" => {
            (seed, arm, 8192, true)
        }
        _ => return Err("expected SEED random|routed [8192 [background]]".into()),
    };
    let seed = seed.parse()?;
    let options = NeuralTokenConfig {
        seed,
        ..NeuralTokenConfig::default()
    };
    let start = Instant::now();
    let (mut graph, inputs, outputs) = NeuralTokenModel::seed_graph(NEURONS, VOCAB, VOCAB, seed)?;
    match arm.as_str() {
        "random" => {}
        "routed" => route_ports(&mut graph, &inputs, &outputs)?,
        _ => return Err("expected random or routed".into()),
    }
    assert_eq!(graph.neuron_count(), NEURONS);
    assert_eq!(graph.synapse_count(), NEURONS * VOCAB);
    let mut model = NeuralTokenModel::from_network(graph, inputs, outputs, options)?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut examples = Vec::new();
    let mut weights = Vec::new();
    for input in 0..VOCAB {
        for output in 0..VOCAB {
            if background {
                examples.push(vec![input, input, output]);
                weights.push(vec![0, target_weight(input, output)]);
            } else {
                examples.push(vec![input, output]);
                weights.push(vec![target_weight(input, output)]);
            }
        }
    }
    let arm = if background {
        format!("{arm}-background")
    } else {
        arm.clone()
    };
    println!("seed\tarm\tupdates\ttrain_targets\tcontext\trows\tmean_kl\tmax_tv\ttop1\tseconds");
    for updates in 0..=limit {
        if updates > 0 {
            if background {
                for example in &mut examples {
                    example[0] = (example[1] + (updates - 1) % 4) % VOCAB;
                }
            }
            let update = model.train_activity_language_weighted(rule, &examples, &weights)?;
            assert_eq!(
                update.tokens,
                examples.len() * if background { 2 } else { 1 }
            );
        }
        if matches!(updates, 0 | 64 | 256 | 512 | 2048 | 8192) {
            for (label, context) in [
                ("isolated", Context::Isolated),
                ("prefix", Context::Prefix),
                ("held_out", Context::HeldOut),
            ] {
                if matches!(context, Context::HeldOut) && !background {
                    continue;
                }
                let result = score(&mut model, rule, context)?;
                println!(
                    "{seed}\t{arm}\t{updates}\t{}\t{label}\t{}\t{:.9}\t{:.9}\t{}\t{:.6}",
                    updates * examples.len(),
                    result.rows,
                    result.sum_kl / result.rows as f64,
                    result.max_tv,
                    result.correct,
                    start.elapsed().as_secs_f64()
                );
            }
            io::stdout().flush()?;
        }
    }
    Ok(())
}
