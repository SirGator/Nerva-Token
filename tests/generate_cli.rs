#![cfg(feature = "checkpoint")]

use nerva_token::{
    DeclarativeReadout, ModelSize, MultiScaleReadout, SamplingOptions, SplitMix64, TokenModel,
    Tokenizer, export_declarative_model, export_model, greedy, sample_space_boundary,
};
use std::process::Command;

#[test]
fn generates_from_plain_and_declarative_exports() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("nerva-token-cli-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let plain = path.join("plain.nt");
    let stored = path.join("stored.nt");
    let tokenizer = Tokenizer::from_text("the test");
    let mut model = TokenModel::from_size_with_seed(
        ModelSize {
            neurons: 16,
            layers: 2,
            degree: 2,
            steps: 2,
            context_length: 16,
            vocabulary_size: tokenizer.vocab_size() as u64,
        },
        17,
    )?
    .into_model();
    let readout = DeclarativeReadout::MultiScale(MultiScaleReadout {
        mix: 0.15,
        retentions: vec![0.25, 0.75],
    });
    export_model(&model, &tokenizer, &plain)?;
    export_declarative_model(&mut model, &tokenizer, &readout, &stored)?;
    let invoke = |archive: &std::path::Path, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_nerva-token"))
            .arg("generate")
            .arg(archive)
            .args(["the ", "8"])
            .args(flags)
            .output()
    };
    let prompt = tokenizer.encode("the ")?;
    let ordinary = invoke(&plain, &[])?;
    assert!(ordinary.status.success(), "{:?}", ordinary.stderr);
    let expected = tokenizer.decode(&greedy(&mut model, &prompt, 8)?)?;
    assert_eq!(String::from_utf8(ordinary.stdout)?, format!("{expected}\n"));

    let flags = [
        "--archived-readout",
        "--sample-seed=73",
        "--temperature=0.8",
        "--repetition-penalty=1.4",
    ];
    let sampled = invoke(&stored, &flags)?;
    assert!(sampled.status.success(), "{:?}", sampled.stderr);
    let mut restored = nerva_token::load_declarative_model(&stored)?.0;
    let continuation = sample_space_boundary(
        &mut restored,
        &tokenizer,
        "the ",
        8,
        readout,
        SamplingOptions {
            temperature: 0.8,
            repetition_penalty: 1.4,
            repetition_window: 24,
            ..SamplingOptions::default()
        },
        &mut SplitMix64::new(73),
    )?;
    assert_eq!(
        String::from_utf8(sampled.stdout)?,
        format!("the {continuation}\n")
    );
    assert!(
        !invoke(&stored, &["--archived-readout", "--temperature=0.8"])?
            .status
            .success()
    );
    assert!(!invoke(&plain, &["--archived-readout"])?.status.success());
    std::fs::remove_dir_all(path)?;
    Ok(())
}
