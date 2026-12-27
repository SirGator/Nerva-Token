//! H97. Cache native readout inputs on a frozen H95 graph. A separate
//! numerical solver supplies weights. Replay them with the CPU projection.
#[path = "fast_language/corpus.rs"]
mod corpus;

use nerva_token::{ActivityTrace, ModelSize, SynapticWriteGate, TokenModel, TokenResult};
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::Path;

fn read(path: &Path) -> TokenResult<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err("truncated f32 file".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&x| f32::from_le_bytes(x))
        .collect())
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [seed, mode, operation, dir] = args.as_slice() else {
        return Err("expected SEED fast|no-write export|export-train|export-eval|export-validation|score|score-validation DIR".into());
    };
    let dir = Path::new(dir);
    let data = corpus::build(256, 64, 64);
    let shape = ModelSize {
        neurons: 1000,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let mut model = TokenModel::from_size_with_width_scaled_head(
        shape,
        seed.parse()?,
        1e-4,
        0.003 * 64. / 250.,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: match mode.as_str() {
            "fast" => 0.65,
            "no-write" => 0.,
            _ => return Err("unknown mode".into()),
        },
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    for (name, split) in [
        ("train", &data.train),
        ("validation", &data.validation),
        ("test", &data.test),
    ] {
        if (operation == "export-train" && name != "train")
            || (operation == "export-eval" && name == "train")
            || (matches!(operation.as_str(), "export-validation" | "score-validation")
                && name != "validation")
        {
            continue;
        }
        let path = dir.join(format!("{name}.bin"));
        match operation.as_str() {
            "export" | "export-train" | "export-eval" | "export-validation" => {
                let mut features = Vec::new();
                let mut targets = Vec::new();
                let report =
                    model.evaluate_activity_language_observed(rule, split, |_, target, step| {
                        features.extend_from_slice(&step.features);
                        targets.push(target);
                    })?;
                if operation == "export-eval" {
                    println!("{name}\t{:.9}", report.loss);
                }
                let mut out = BufWriter::new(std::fs::File::create(path)?);
                for v in features {
                    out.write_all(&v.to_le_bytes())?;
                }
                out.flush()?;
                let mut out =
                    BufWriter::new(std::fs::File::create(dir.join(format!("{name}.targets")))?);
                for v in targets {
                    out.write_all(&u32::try_from(v)?.to_le_bytes())?;
                }
                out.flush()?;
            }
            "score" | "score-validation" => {
                let params = read(&dir.join("head.bin"))?;
                let (bias, weights) = params
                    .split_at_checked(data.vocab.len())
                    .ok_or("short head file")?;
                let logits = model.project_fitted_head(&read(&path)?, weights, bias)?;
                let mut out =
                    BufWriter::new(std::fs::File::create(dir.join(format!("{name}.logits")))?);
                for v in logits {
                    out.write_all(&v.to_le_bytes())?;
                }
                out.flush()?;
            }
            _ => return Err("unknown operation".into()),
        }
    }
    Ok(())
}
