//! Counterfactual currents at the final tick of a frozen direct model.
//! Only the native, unperturbed tick advances the parent trajectory.
use super::super::VOCAB;
use super::{LEN, Library, Path, TokenResult, cross, top, trace};
use nerva::core::{NeuronId, SynapseId, continuous::ContinuousParams};
use nerva::runtime::iterative::{IterativeExecution, SignalChannel};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
use std::io::BufReader;

const NAMES: [&str; 8] = [
    "live",
    "drop_i",
    "drop_ep",
    "drop_en",
    "drop_ip",
    "drop_in",
    "drop_reversed",
    "stream_i",
];
// Group bits refer to positive and negative current for each type.
const SKIP: [u8; 7] = [0, 12, 1, 2, 4, 8, 6];
type Logits = [f32; VOCAB];

struct Contact {
    edge: usize,
    source: usize,
    target: usize,
    inhibitory: bool,
}

struct Projection {
    contacts: Vec<Contact>,
    inhibitory: Vec<SynapseId>,
    cells: Vec<(usize, ContinuousParams)>,
    temperature: f32,
}

impl Projection {
    fn new(model: &NeuralTokenInference) -> TokenResult<Self> {
        let lane = model.execution();
        let edges = lane.edges();
        let params = lane
            .continuous_params()
            .ok_or("expected continuous cells")?;
        if model.input_ids().len() != VOCAB
            || model.output_ids().len() != VOCAB
            || lane.neuron_ids().len() != 526
            || model.ticks_per_token() != 4
            || lane.config().routing.soft_source_parameters() != Some((0., 0.5))
            || model.temperature() != 0.02
            || lane.synaptic_read_gate().is_some()
            || lane.transmission_dynamics().is_some()
            || edges.enabled().contains(&false)
            || params.noise.is_some()
            || params.slow.is_some()
            || params.gate.is_some()
        {
            return Err("unexpected diagnostic graph".into());
        }
        let mut cells = Vec::new();
        let mut output = vec![None; lane.neuron_ids().len()];
        for (i, &id) in model.output_ids().iter().enumerate() {
            if id != NeuronId((VOCAB + i) as u64) || model.input_ids()[i] != NeuronId(i as u64) {
                return Err("unexpected port order".into());
            }
            let row = edges.row_of(id).ok_or("missing output")?;
            output[row] = Some(i);
            let mut cell = params;
            cell.bias += lane
                .continuous_bias_offsets()
                .get(&id)
                .copied()
                .unwrap_or_default();
            cell.memory += lane
                .continuous_memory_offsets()
                .get(&id)
                .copied()
                .unwrap_or_default();
            cells.push((row, cell));
        }
        let mut contacts = Vec::new();
        let mut inhibitory = Vec::new();
        for (k, &dst) in edges.targets().iter().enumerate() {
            if let Some(target) = output[dst as usize] {
                let source = edges.sources()[k] as usize;
                if lane.neuron_ids()[source].get() < 2 * VOCAB as u64 {
                    return Err("non-core projection to output".into());
                }
                let negative = match edges.channels()[k] {
                    SignalChannel::Excitatory => false,
                    SignalChannel::Inhibitory => true,
                    SignalChannel::Gate => return Err("unexpected modulation".into()),
                };
                if negative {
                    inhibitory.push(edges.synapse_ids()[k]);
                }
                contacts.push(Contact {
                    edge: k,
                    source,
                    target,
                    inhibitory: negative,
                });
            }
        }
        Ok(Self {
            contacts,
            inhibitory,
            cells,
            temperature: model.temperature(),
        })
    }

    fn predict(&self, lane: &IterativeExecution, energy: &mut [f64; 4]) -> [Logits; 7] {
        assert!(lane.synaptic_trace_read());
        let mut values = [[-0.; VOCAB]; 7];
        let amplitudes = lane.edges().amplitudes();
        let gates = lane.state().gates();
        let traces = lane.synaptic_trace();
        for link in &self.contacts {
            let k = link.edge;
            let x = lane.outputs()[link.source];
            let base = gates[k] * amplitudes[k];
            let current = base * (1. + traces.get(k).copied().unwrap_or_default()) * x;
            let index = 2 * usize::from(link.inhibitory) + usize::from(current < 0.);
            energy[index] += f64::from(current.abs());
            for (row, skip) in values.iter_mut().zip(SKIP) {
                if skip & (1 << index) == 0 {
                    row[link.target] += current;
                }
            }
        }
        for row in &mut values {
            for (value, &(i, cell)) in row.iter_mut().zip(&self.cells) {
                *value = cell.forward(lane.outputs()[i], *value).output / self.temperature;
            }
        }
        values
    }
}

#[derive(Default)]
struct Decisions {
    loss: f64,
    hits: usize,
    changes: usize,
}

impl Decisions {
    fn add(&mut self, logits: &[f32], target: usize, base: usize) {
        let predicted = top(logits);
        let peak = f64::from(logits[predicted]);
        self.loss += peak - f64::from(logits[target])
            + logits
                .iter()
                .map(|&v| (f64::from(v) - peak).exp())
                .sum::<f64>()
                .ln();
        self.hits += usize::from(predicted == target);
        self.changes += usize::from(base != predicted);
    }
}

pub(super) fn run(dir: &Path, file: &str) -> TokenResult<()> {
    let books = Library::with_held_books(dir, &cross::TEST)?;
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(std::fs::File::open(file)?))?;
    if tokenizer != books.tokenizer {
        return Err("unexpected tokenizer".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let projection = Projection::new(&model)?;
    let mut blocked =
        NeuralTokenInference::from_checkpoint_blocking(&checkpoint, &projection.inhibitory)?;
    let mut ordinary = model.tick_stream(trace()?)?;
    let mut lesion = blocked.session(trace()?)?;
    print!("book\trow\tcontacts\tinhibitory\tscored\tmax_error\tep\ten\tip\tin");
    for name in NAMES {
        print!("\t{name}_loss\t{name}_hits\t{name}_changes");
    }
    println!();
    for (book, rows) in &books.test {
        assert_eq!(rows.len(), 512);
        for (index, row) in rows.iter().enumerate().step_by(4) {
            assert_eq!(row.len(), LEN);
            ordinary.reset_sequence()?;
            lesion.reset_sequence()?;
            let mut mass = [0.; 4];
            let mut max_error = 0f32;
            let mut scores: [Decisions; 8] = Default::default();
            for pair in row.windows(2) {
                let (x, y) = (pair[0], pair[1]);
                for _ in 0..3 {
                    ordinary.tick(Some(x))?;
                }
                let curves = projection.predict(ordinary.execution(), &mut mass);
                ordinary.tick(Some(x))?;
                let live = ordinary.observe()?.logits;
                for (&a, b) in live.iter().zip(curves[0]) {
                    let delta = (a - b).abs();
                    if !delta.is_finite() || delta > 1e-4 {
                        return Err(format!(
                            "current reconstruction error {delta} at {book}/{index}"
                        )
                        .into());
                    }
                    max_error = max_error.max(delta);
                }
                let base = top(&live);
                scores[0].add(&live, y, base);
                for (report, v) in scores[1..7].iter_mut().zip(&curves[1..]) {
                    report.add(v, y, base);
                }
                scores[7].add(&lesion.push_token(x)?.logits, y, base);
            }
            print!(
                "{book}\t{index}\t{}\t{}\t{}\t{max_error}",
                projection.contacts.len(),
                projection.inhibitory.len(),
                LEN - 1
            );
            for v in mass {
                print!("\t{v:.12}");
            }
            for r in scores {
                print!("\t{:.12}\t{}\t{}", r.loss, r.hits, r.changes);
            }
            println!();
        }
    }
    Ok(())
}

#[test]
fn current_masks_separate_polarity_from_direction() {
    assert_eq!(SKIP[1], SKIP[4] | SKIP[5]);
    assert_eq!(SKIP[6], SKIP[3] | SKIP[4]);
    let mut sample = [0.; VOCAB];
    sample[3] = 1.;
    let mut d = Decisions::default();
    d.add(&sample, 3, 7);
    assert_eq!((d.hits, d.changes), (1, 1));
    assert!((d.loss - (1. + (VOCAB - 1) as f64 / std::f64::consts::E).ln()).abs() < 1e-12);
}
