//! H95. Measure verb readout on the H94 task with a frozen Fast graph.
#[allow(dead_code)]
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/verb_probe.rs"]
mod verb_probe;

use nerva_token::{ActivityTrace, ModelSize, SynapticWriteGate, TokenModel, TokenResult};

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (seed, normalize_native) = match args.as_slice() {
        [seed] => (seed, false),
        [seed, flag] if flag == "--native-normalized" => (seed, true),
        _ => return Err("expected SEED [--native-normalized]".into()),
    };
    let seed = seed.parse()?;
    let data = corpus::build(256, 64, 64);
    let size = ModelSize {
        neurons: 1000,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
    println!("seed\tmode\tfeatures\tcase\ttarget\tpredicted");
    for (mode, scale) in [("fast", 0.65), ("no-write", 0.)] {
        let rule = ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        for profile in verb_probe::fit_and_predict(
            &mut model,
            rule,
            &data.train,
            &data.test,
            normalize_native,
        )? {
            for (i, (expected, predicted)) in profile.cases.into_iter().enumerate() {
                println!(
                    "{seed}\t{mode}\t{}\t{i}\t{}\t{}",
                    profile.features, data.vocab[expected], data.vocab[predicted]
                );
            }
        }
    }
    Ok(())
}
