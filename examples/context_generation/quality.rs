use super::*;
use std::io::{BufWriter, Write};
use std::path::Path;

// H87. Only the training matrices and the fitted readout cross the
// numerical solver boundary. Test generation stays in the Fast stream.
pub(super) fn run(
    seed: u64,
    width: u64,
    mode: &str,
    dir: &Path,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    if !matches!(width, 256 | 1000 | 10_000 | 50_000) {
        return Err("unsupported quality width".into());
    }
    let mut model = sized_graph(width, seed)?;
    let arm = Arm::Forecast(ForecastMode::Observe);
    match mode {
        "collect" => {
            let mut out = BufWriter::new(std::fs::File::create(dir.join("train.bin"))?);
            for row in examples(&mut model, arm, training)? {
                for v in [row.context.0, row.context.1, row.next] {
                    out.write_all(&u32::try_from(v)?.to_le_bytes())?;
                }
                for x in row.outputs {
                    out.write_all(&x.to_le_bytes())?;
                }
            }
            out.flush()?;
            Ok(())
        }
        "generate" | "restricted" => {
            generate_cases(&mut model, arm, test, dir, seed, mode == "restricted")
        }
        _ => Err("expected collect, generate or restricted".into()),
    }
}

fn generate_cases(
    model: &mut TokenModel,
    arm: Arm,
    test: &[Vec<usize>],
    dir: &Path,
    seed: u64,
    restricted: bool,
) -> TokenResult<()> {
    let width = model.execution().outputs().len();
    let mut columns = Vec::new();
    if restricted {
        let raw = std::fs::read(dir.join("columns.bin"))?;
        columns.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&x| u32::from_le_bytes(x) as usize),
        );
        if raw.len() != 4 * 256 || columns.windows(2).any(|p| p[0] >= p[1]) || columns[255] >= width
        {
            return Err("invalid width-control columns".into());
        }
    }
    let features = if restricted { columns.len() } else { width };
    let input = model.input_ids().len();
    let scale = model.embedding_scale();
    println!(
        "seed\tneurons\tinput_width\tembedding_scale\tfeatures\tstory\tseason\tanimal\tgenerated"
    );
    for (s, season) in SEASONS.iter().enumerate() {
        for (a, animal) in ANIMALS.iter().enumerate() {
            let bytes = std::fs::read(dir.join(format!("head-{s}-{a}.bin")))?;
            if bytes.len() != 8 * (features * (2 + VALUES) + VALUES) {
                return Err("wrong size for H87 readout".into());
            }
            let params: Vec<_> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&x| f64::from_le_bytes(x))
                .collect();
            let (mean, rest) = params.split_at(features);
            let (inverse_std, rest) = rest.split_at(features);
            let (bias, weights) = rest.split_at(VALUES);
            let head = Head::from_parameters(mean, inverse_std, bias, weights)?;
            for (story, words) in test.iter().enumerate() {
                let mut stream = prompt(model, arm, &beginning(s, a), words)?;
                let generated = if restricted {
                    generate_with(&mut stream, |row| {
                        let values: Vec<_> = columns.iter().map(|&i| row[i]).collect();
                        head.predict(&values)
                    })?
                } else {
                    generate(&mut stream, &head)?
                };
                let output = generated.map(|w| WORDS[w]).join(" ");
                println!(
                    "{seed}\t{width}\t{input}\t{scale}\t{features}\t{story}\t{season}\t{animal}\t{output}"
                );
            }
        }
    }
    Ok(())
}
