#[path = "compare/copy_data.rs"]
mod copy_data;

use copy_data::{COPY_WIDTH, VOCABULARY, shuffled_copy_sequences};
use nerva_token::{
    DeclarativeReadout, ModelSize, MultiScaleReadout, TokenModel, TokenResult, Tokenizer,
    export_declarative_model_with_quantized_synapses, load_declarative_model,
};
use std::{fs, path::PathBuf, time::Instant};

struct ExportDirectory(PathBuf);

impl ExportDirectory {
    fn new() -> TokenResult<Self> {
        let path = std::env::temp_dir().join(format!(
            "nerva-token-declarative-cuda-{}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for ExportDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn main() -> TokenResult<()> {
    let scaling = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--scaling") => true,
        Some(_) => return Err("expected --scaling or no argument".into()),
    };
    let sizes: &[u64] = if scaling {
        &[32, 256, 1024, 4096]
    } else {
        &[32, 256]
    };
    let widths: &[usize] = if scaling { &[1, 4, 15] } else { &[15] };
    let directory = ExportDirectory::new()?;
    let path = directory.0.join("model.nt");
    let tokenizer = Tokenizer::from_text("abcd");
    let delay = 64;
    let dataset = shuffled_copy_sequences(delay);
    let sequences = &dataset[66..];
    let first = COPY_WIDTH + delay;
    let readout = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.75, 0.99],
        mix: 0.35,
    });
    if scaling {
        println!(
            "neurons,edges,lanes,backend,executed_tokens,median_ms,tokens_per_second,max_loss_delta"
        );
    } else {
        println!(
            "neurons,edges,backend,executed_tokens,median_ms,tokens_per_second,max_loss_delta"
        );
    }
    for &neurons in sizes {
        let size = ModelSize {
            neurons,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: sequences[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        let mut model = TokenModel::from_size_with_seed(size, 17)?.into_model();
        export_declarative_model_with_quantized_synapses(&mut model, &tokenizer, &readout, &path)?;
        let (cpu, _, config) = load_declarative_model(&path)?;
        let (mut cuda, _, _) = load_declarative_model(&path)?;
        let (mut compact, _, _) = load_declarative_model(&path)?;
        cuda.use_cuda(0)?;
        compact.use_cuda_with_compact_synapse_aggregation(0)?;
        let (cpu_packed, _, _) = load_declarative_model(&path)?;
        let (mut cuda_packed, _, _) = load_declarative_model(&path)?;
        cuda_packed.use_cuda(0)?;
        let mut paths = [
            ("cpu", cpu, false),
            ("cuda", cuda, false),
            ("cuda-compact", compact, false),
            ("cpu-packed", cpu_packed, true),
            ("cuda-packed", cuda_packed, true),
        ];
        for &lanes in widths {
            let group = &sequences[..lanes];
            let records = profile(&mut paths, group, first, &config)?;
            let edges = paths[0].1.execution().edges().len();
            let tokens = group
                .iter()
                .map(|sequence| sequence.len() - 1)
                .sum::<usize>();
            let lane_column = if scaling {
                format!("{lanes},")
            } else {
                String::new()
            };
            for ((backend, _, _), (median, max_delta)) in paths.iter().zip(records) {
                println!(
                    "{neurons},{edges},{lane_column}{backend},{tokens},{:.3},{:.2},{max_delta:.9}",
                    median * 1_000.0,
                    tokens as f64 / median,
                );
            }
        }
    }
    Ok(())
}

fn profile(
    paths: &mut [(&str, TokenModel, bool); 5],
    sequences: &[Vec<usize>],
    first: usize,
    config: &DeclarativeReadout,
) -> TokenResult<[(f64, f32); 5]> {
    let evaluate = |model: &mut TokenModel, packed| {
        if packed {
            model.evaluate_declarative_batch_packed(sequences, first, config.clone())
        } else {
            model.evaluate_declarative_batch(sequences, first, config.clone())
        }
    };
    let reference = evaluate(&mut paths[0].1, false)?;
    for (_, model, packed) in &mut paths[1..] {
        evaluate(model, *packed)?;
    }

    let mut times = [[0.0; 5]; 5];
    let mut max_delta = [0.0_f32; 5];
    for (trial, elapsed) in times.iter_mut().enumerate() {
        for offset in 0..paths.len() {
            let index = (trial + offset) % paths.len();
            let start = Instant::now();
            let (_, model, packed) = &mut paths[index];
            let scores = evaluate(model, *packed)?;
            elapsed[index] = start.elapsed().as_secs_f64();
            for ((report, hits), (target, reference_hits)) in scores.iter().zip(&reference) {
                if report.tokens != target.tokens || hits != reference_hits {
                    return Err("CPU/CUDA prediction counts differ".into());
                }
                let delta = (report.loss - target.loss).abs();
                if !delta.is_finite() || delta > 0.00002 {
                    return Err(format!("CPU/CUDA loss delta exceeds tolerance: {delta}").into());
                }
                max_delta[index] = max_delta[index].max(delta);
            }
        }
    }
    Ok(std::array::from_fn(|index| {
        let mut timings = times.map(|trial| trial[index]);
        timings.sort_by(f64::total_cmp);
        (timings[2], max_delta[index])
    }))
}
