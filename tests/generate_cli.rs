#![cfg(feature = "checkpoint")]

use nerva_token::{
    DeclarativeReadout, ModelSize, MultiScaleReadout, SamplingOptions, SplitMix64, TokenModel,
    Tokenizer, export_declarative_model, export_model, greedy, sample_space_boundary,
};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn generates_from_plain_and_declarative_exports() -> Result<(), Box<dyn std::error::Error>> {
    check_generation("cpu", &[])
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_generation_matches_cpu_and_resets_session_state() -> Result<(), Box<dyn std::error::Error>> {
    check_generation("cuda", &["--cuda-device=0"])
}

fn check_generation(label: &str, backend: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("nerva-token-cli-{}-{label}", std::process::id()));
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
            .args(backend)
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
    for (archive, options) in [(&plain, &[][..]), (&stored, &flags[..])] {
        let mut stream = Command::new(env!("CARGO_BIN_EXE_nerva-token"))
            .arg("generate-stream")
            .arg(archive)
            .arg("8")
            .args(options)
            .args(backend)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let prompts = ["the ", "test", "the "];
        let mut expected = String::new();
        for prompt in prompts {
            let single = Command::new(env!("CARGO_BIN_EXE_nerva-token"))
                .arg("generate")
                .arg(archive)
                .args([prompt, "8"])
                .args(options)
                .args(backend)
                .output()?;
            assert!(single.status.success(), "{:?}", single.stderr);
            let text = String::from_utf8(single.stdout)?;
            expected.push_str(&format!("{:?}\n", text.strip_suffix('\n').unwrap()));
        }
        stream
            .stdin
            .take()
            .unwrap()
            .write_all(format!("{}\n", prompts.join("\n")).as_bytes())?;
        let output = stream.wait_with_output()?;
        assert!(output.status.success());
        assert_eq!(String::from_utf8(output.stdout)?, expected);

        let session = |device: &[&str]| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let mut child = Command::new(env!("CARGO_BIN_EXE_nerva-token"))
                .arg("generate-session")
                .arg(archive)
                .arg("8")
                .args(options)
                .args(device)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            child.stdin.take().unwrap().write_all(b"the \ntest\n:reset\nthe \ntest\n")?;
            let result = child.wait_with_output()?;
            assert!(result.status.success());
            let text = std::str::from_utf8(&result.stdout)?;
            let lines: Vec<_> = text.lines().collect();
            assert_eq!(lines.len(), 4);
            assert_eq!(lines[..2], lines[2..]);
            Ok(result.stdout)
        };
        let observed = session(backend)?;
        if !backend.is_empty() {
            assert_eq!(observed, session(&[])?);
        }
    }
    assert!(
        !invoke(&stored, &["--archived-readout", "--temperature=0.8"])?
            .status
            .success()
    );
    assert!(!invoke(&plain, &["--archived-readout"])?.status.success());
    std::fs::remove_dir_all(path)?;
    Ok(())
}
