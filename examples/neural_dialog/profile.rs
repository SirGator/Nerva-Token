//! Time one frozen training batch. No optimizer or parameter mutation.
//! The derivative seeds are synthetic and identical on every replay.
use super::*;
use nerva::compute::cuda::{CudaActivityInput, CudaCompute};
use nerva::learning::ActivityReleaseConfig;
use nerva::training::{LocalOja, ParameterBuffers};
use sha2::{Digest, Sha256};
use std::time::Instant;

struct Job<'a> {
    model: &'a NeuralTokenInference,
    input: CudaActivityInput<'a>,
    seeds: Vec<f32>,
    groups: Vec<usize>,
    lengths: Vec<usize>,
}

fn digest(hash: &mut Sha256, values: &[f32]) {
    for v in values {
        hash.update(v.to_le_bytes());
    }
}

impl Job<'_> {
    fn run(
        &self,
        gpu: &CudaCompute,
        packed: bool,
        local: bool,
        inspect: bool,
    ) -> TokenResult<([u8; 32], f64, f64)> {
        let lane = self.model.execution();
        let start = Instant::now();
        let (tape, update) = if local {
            let (tape, update) = gpu.record_activity_with_oja_prefixes(
                lane,
                self.input,
                LocalOja {
                    learning_rate: 0.0005,
                },
                &self.lengths,
            )?;
            (tape, Some(update))
        } else {
            (gpu.record_activity(lane, self.input)?, None)
        };
        let forward = start.elapsed().as_secs_f64() * 1000.;
        if tape.interleaved_edges() != packed {
            return Err("unmatched CUDA edge layout".into());
        }
        let mut hash = Sha256::new();
        if inspect {
            digest(&mut hash, tape.observations());
            digest(&mut hash, &tape.states()?);
            digest(&mut hash, &tape.slow_states()?);
            for t in tape.release_origins()? {
                hash.update(t.to_le_bytes());
            }
            digest(&mut hash, &tape.terminal_traces()?);
            if let Some(update) = update {
                let mut params = ParameterBuffers::from_execution(
                    lane.network(),
                    lane.edges(),
                    &lane.config().routing,
                )?;
                update.apply(&mut params)?;
                digest(&mut hash, params.weights());
            }
        }
        let start = Instant::now();
        let gradients = tape.backward_groups(&self.seeds, &self.groups)?;
        let backward = start.elapsed().as_secs_f64() * 1000.;
        if inspect {
            for g in gradients {
                digest(&mut hash, &g.weights);
                digest(&mut hash, &g.biases);
                digest(&mut hash, &g.memories);
                digest(&mut hash, &g.update_gate);
                digest(&mut hash, &g.slow);
            }
        }
        Ok((hash.finalize().into(), forward, backward))
    }
}

pub(super) fn profile(args: &[String], device: Option<usize>) -> TokenResult<()> {
    let [path, source, count, options @ ..] = args else {
        return Err("expected --device N profile MODEL.nvt TRAIN.tsv ROUNDS [BATCH]".into());
    };
    let batch = match options {
        [] => 32,
        [n] => n.parse::<usize>()?,
        _ => return Err("expected at most one batch size".into()),
    };
    if !matches!(batch, 8 | 16 | 32 | 64) {
        return Err("use a batch size of 8, 16, 32 or 64".into());
    }
    let count: usize = count.parse()?;
    if count == 0 || !count.is_multiple_of(4) {
        return Err("use a positive multiple of four rounds".into());
    }
    let base =
        CudaCompute::new(device.ok_or("profile requires --device")?)?.with_activity_index_reuse();
    let interleaved = base.clone().with_activity_interleaved_edges();
    let (writes, checkpoint, vocab) = Writes::read(BufReader::new(File::open(path)?))?;
    let rule = writes.rule()?;
    let enc = DialogTokenizer::from_tokenizer(vocab)?;
    let model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    drop(checkpoint);
    let mut rows = train::pairs(BufReader::new(File::open(source)?))?
        .into_iter()
        .map(|(q, a)| enc.example(&q, &a))
        .collect::<TokenResult<Vec<_>>>()?;
    let first = rows
        .len()
        .checked_sub(batch)
        .ok_or("fewer training rows than the requested batch size")?
        / 2;
    rows.sort_by_key(|r| r.0.len());
    let rows = &rows[first..first + batch];
    let lengths = rows
        .iter()
        .map(|(tokens, _)| tokens.len() - 1)
        .collect::<Vec<_>>();
    let groups = lengths
        .chunk_by(|a, b| a == b)
        .map(<[_]>::len)
        .collect::<Vec<_>>();
    let periods = lengths[batch - 1];
    let mut drives = Vec::new();
    let mut seeds = Vec::new();
    for (tokens, mask) in rows {
        for t in 0..periods {
            let valid = t < mask.len();
            drives.push(valid.then(|| model.input_ids()[tokens[t]]));
            for i in 0..model.output_ids().len() {
                let seed = if valid && mask[t] != 0 {
                    ((i + drives.len() * 17) % 37) as f32 * 0.001 - 0.018
                } else {
                    0.
                };
                seeds.push(seed);
            }
        }
    }
    let input = CudaActivityInput {
        periods,
        ticks_per_period: model.ticks_per_token() as usize,
        drives: &drives,
        observe: model.output_ids(),
        amplitude: model.input_amplitude(),
        release: ActivityReleaseConfig::new(
            rule.peak_retention,
            rule.threshold,
            rule.release_fraction,
            rule.delayed,
        )?,
        gate: rule.gate,
        write_scale: rule.scale,
    };
    let job = Job {
        model: &model,
        input,
        groups,
        seeds,
        lengths,
    };
    let variants = [
        (&base, false, false),
        (&interleaved, true, false),
        (&base, false, true),
        (&interleaved, true, true),
    ];
    let mut keys = Vec::new();
    for (k, (gpu, packed, local)) in variants.iter().copied().enumerate() {
        let (key, _, _) = job.run(gpu, packed, local, true)?;
        if packed && key != keys[k - 1] {
            return Err("CUDA recording or derivative mismatch".into());
        }
        keys.push(key);
    }
    println!(
        "round\tposition\tinterleaved\toja\tcells\tedges\tbatch\tperiods\tticks\tforward_ms\tbackward_ms\tsha256"
    );
    for round in 0..count {
        for i in 0..4 {
            let k = (i + round) % 4;
            let (gpu, packed, local) = variants[k];
            let (_, f, b) = job.run(gpu, packed, local, false)?;
            print!(
                "{round}\t{i}\t{packed}\t{local}\t{}\t{}\t{batch}\t{periods}\t{}\t{f:.6}\t{b:.6}\t",
                model.execution().edges().rows(),
                model.execution().edges().len(),
                input.ticks_per_period
            );
            for x in keys[k] {
                print!("{x:02x}");
            }
            println!();
        }
    }
    Ok(())
}
