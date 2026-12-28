//! Observe all cell responses and the existing signed inputs to each output.
//! Raw little-endian arrays stay outside Git. No stimulus uses the following verb.
use super::{ActivityTrace, BufWriter, File, Path, Split, TokenResult, Write, data, scenes, trace};
use nerva::core::{Polarity, continuous::Activation};
use nerva::runtime::iterative::IterativeExecution;
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
use std::io::BufReader;

fn floats(out: &mut impl Write, xs: impl IntoIterator<Item = f32>) -> TokenResult<()> {
    for x in xs {
        if !x.is_finite() {
            return Err("non-finite cell or edge observation".into());
        }
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

struct Incoming {
    edges: Vec<usize>,
}

impl Incoming {
    fn header(model: &NeuralTokenInference, out: &mut impl Write) -> TokenResult<Self> {
        let lane = model.execution();
        let p = lane
            .continuous_params()
            .ok_or("expected continuous cells")?;
        if p.activation != Activation::Tanh
            || p.noise.is_some()
            || p.gate.is_some()
            || p.slow.is_some()
            || lane.transmission_dynamics().is_some()
            || lane.synaptic_read_gate().is_some()
        {
            return Err("unsupported decomposition of the final transition".into());
        }
        let e = lane.edges();
        let mut roles = Vec::new();
        let mut target = vec![None; e.rows()];
        for &id in lane.neuron_ids() {
            let inhibitory = lane.network().neuron(id).unwrap().polarity() == Polarity::Inhibitory;
            let block = if model.input_ids().contains(&id) {
                0
            } else if model.output_ids().contains(&id) {
                2
            } else {
                1
            };
            roles.push(2 * block + u8::from(inhibitory));
        }
        for (i, &id) in model.output_ids().iter().enumerate() {
            target[e.row_of(id).unwrap()] = Some(i as u32);
        }
        let edges: Vec<_> = (0..e.len())
            .filter(|&k| {
                target[e.targets()[k] as usize].is_some() && e.channels()[k].carries_amplitude()
            })
            .collect();
        out.write_all(b"NVSEL01\n")?;
        for size in [e.rows(), model.output_ids().len(), edges.len()] {
            out.write_all(&u32::try_from(size)?.to_le_bytes())?;
        }
        out.write_all(&model.temperature().to_le_bytes())?;
        out.write_all(&roles)?;
        for &id in model.output_ids() {
            out.write_all(&u32::try_from(e.row_of(id).unwrap())?.to_le_bytes())?;
        }
        for (offsets, base) in [
            (lane.continuous_bias_offsets(), p.bias),
            (lane.continuous_memory_offsets(), p.memory),
        ] {
            floats(
                out,
                model
                    .output_ids()
                    .iter()
                    .map(|id| base + offsets.get(id).copied().unwrap_or_default()),
            )?;
        }
        for &k in &edges {
            out.write_all(&e.sources()[k].to_le_bytes())?;
            out.write_all(&target[e.targets()[k] as usize].unwrap().to_le_bytes())?;
        }
        Ok(Self { edges })
    }

    fn observe(&self, lane: &IterativeExecution, out: &mut impl Write) -> TokenResult<()> {
        let e = lane.edges();
        let amplitudes = e.amplitudes();
        let trace = lane.synaptic_trace();
        let read = lane.synaptic_trace_read();
        // Preserve the actual gates, activity and trace *before* this step's writes.
        // Reconstruction of tanh and every observed winner is checked independently.
        for &k in &self.edges {
            let weight = lane.gates()[k] * amplitudes[k];
            let h = lane.outputs()[e.sources()[k] as usize];
            let s = if read {
                trace.get(k).copied().unwrap_or_default()
            } else {
                0.
            };
            floats(out, [weight * h, weight * (1. + s) * h])?;
        }
        Ok(())
    }
}

pub(super) fn run(path: &Path, raw: &Path, split: Split) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(path)?))?;
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    if vocab != data::vocabulary() || model.ticks_per_token() != 3 {
        return Err("expected the three-step location graph with the original ports".into());
    }
    let examples = scenes(&vocab, 12, split, None);
    let stage = if split == Split::Test {
        "test"
    } else {
        "validation"
    };
    let at = super::super::verb_indices(examples[0].len())[0];
    assert_eq!((examples.len(), at), (96, 16));
    let mut out = BufWriter::new(File::create_new(raw)?);
    let incoming = Incoming::header(&model, &mut out)?;
    let rule = trace()?;
    println!("stage\trow\ttarget_id\ttarget\tprediction_id\tprediction");
    for (stage, rule) in [
        (stage, rule),
        ("no-write", ActivityTrace { scale: 0., ..rule }),
    ] {
        let mut stream = model.tick_stream(rule)?;
        for (i, row) in examples.iter().enumerate() {
            stream.reset_sequence()?;
            for &token in &row[..at] {
                for _ in 0..3 {
                    stream.tick(Some(token))?;
                    if (39..=47).contains(&stream.ticks()) {
                        floats(&mut out, stream.execution().outputs().iter().copied())?;
                    }
                    if stream.ticks() == 47 {
                        incoming.observe(stream.execution(), &mut out)?;
                    }
                }
            }
            assert_eq!(stream.ticks(), 48);
            floats(&mut out, stream.execution().outputs().iter().copied())?;
            let logits = stream.observe()?.logits;
            let top = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap();
            let y = row[at];
            println!("{stage}\t{i}\t{y}\t{}\t{top}\t{}", vocab[y], vocab[top]);
        }
    }
    out.flush()?;
    Ok(())
}
