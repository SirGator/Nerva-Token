//! Exact probabilities of short continuations under unmasked sampling.
//! Evaluating a conditional likelihood uses the specified prefix. Drawing
//! from a saved graph in sample() feeds back each choice on its live state.
use super::*;
#[path = "spacing.rs"]
mod spacing;
#[path = "stories.rs"]
mod stories;
use nerva_token::NeuralTokenCheckpoint;
use std::{fs::File, io::BufReader, path::Path};

const LONG: usize = 256;
const SHORT: usize = 64;

fn vocabulary() -> Vec<String> {
    WORDS[..16]
        .iter()
        .chain(MODALS.iter())
        .chain(["."].iter())
        .map(|s| s.to_string())
        .collect()
}

fn config(seed: &str, shift: &str) -> TokenResult<Config> {
    let cfg = Config {
        seed: seed.parse()?,
        shift: shift.parse()?,
        gain: 3,
        rate: 0.003,
    };
    if !matches!(cfg.shift, 0 | 3) {
        return Err("invalid transfer dictionary".into());
    }
    Ok(cfg)
}

fn values(xs: &[f32]) -> String {
    assert_eq!(xs.len(), WIDTH);
    assert!(xs.iter().all(|v| v.is_finite()));
    xs.iter().map(f32::to_string).collect::<Vec<_>>().join(",")
}

fn evaluate(cfg: Config, arm: &str, model: NeuralTokenModel) -> TokenResult<()> {
    measure(cfg, arm, model, true, "")
}

fn measure(
    cfg: Config,
    arm: &str,
    model: NeuralTokenModel,
    include_unseen: bool,
    extra: &str,
) -> TokenResult<()> {
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    assert_eq!(frozen.temperature(), 0.125);
    let mut session = frozen.session(trace()?)?;
    for unseen in [false, true]
        .into_iter()
        .take(if include_unseen { 2 } else { 1 })
    {
        for row in sentences(cfg, unseen) {
            session.reset_sequence()?;
            let mut observe = |i| -> TokenResult<String> {
                if arm == "no-write" {
                    session.advance_without_trace_writes(i)?;
                } else {
                    session.advance_token(i)?;
                }
                Ok(values(&session.observe()?.logits))
            };
            let modal = observe(row[0])?;
            let verb = observe(row[1])?;
            let stop = observe(row[2])?;
            assert_eq!(row[3], STOP);
            println!(
                "{}\t{}\t{arm}\t{}\t{}\t{}\t{}\t{modal}\t{verb}\t{stop}{extra}",
                cfg.seed,
                cfg.shift,
                usize::from(unseen),
                row[0],
                row[1],
                row[2]
            );
        }
    }
    Ok(())
}

fn distribution(cfg: Config) -> TokenResult<()> {
    let controls = match cfg.seed {
        15696..=15700 => false,
        15701..=15720 => true,
        _ => return Err("invalid distribution seed".into()),
    };
    println!("seed\tshift\tarm\tunseen\trow\tmodal\ttarget\tfirst\tsecond\tthird");
    for signal in [0.5, 1.0] {
        let mut local = learning(cfg, N - 2 * WIDTH, signal)?;
        let mut random = if controls && signal == 0.5 {
            Some(learning(cfg, N - 2 * WIDTH, signal)?)
        } else {
            None
        };
        for n in 1..=LONG {
            let signs = local.epoch(0, None)?;
            if let Some(other) = random.as_mut() {
                assert_eq!(other.epoch(0, Some(&signs))?, signs);
            }
            if matches!(n, SHORT | LONG) {
                evaluate(cfg, &format!("{signal}/{n}"), local.model(None)?)?;
            }
        }
        if let Some(random) = random {
            evaluate(cfg, "random", random.model(None)?)?;
            evaluate(cfg, "no-write", local.model(None)?)?;
            for (name, sign) in [
                ("block-e", Polarity::Excitatory),
                ("block-i", Polarity::Inhibitory),
            ] {
                evaluate(cfg, name, local.model(Some(sign))?)?;
            }
            for i in 0..4 {
                let (graph, _) = permute(&local, i)?;
                evaluate(cfg, &format!("permuted-{i}"), local.with_graph(graph)?)?;
            }
            local.offsets.fill(0.);
            evaluate(cfg, "zeroed", local.model(None)?)?;
        }
    }
    Ok(())
}

fn save(cfg: Config, signal: f32, n: usize, file: &Path) -> TokenResult<()> {
    if !matches!(n, SHORT | LONG) || !matches!(signal, 0.5 | 1.) {
        return Err("expected signal 0.5 or 1 and 64 or 256 epochs".into());
    }
    let mut local = learning(cfg, N - 2 * WIDTH, signal)?;
    for _ in 0..n {
        local.epoch(0, None)?;
    }
    crate::words::save(file, &local.model(None)?, &vocabulary())
}

fn sample(file: &Path, count: usize, temperature: f32, seed: u64) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(file)?))?;
    if vocab != vocabulary() || count == 0 {
        return Err("expected transfer vocabulary and positive draw count".into());
    }
    let mut frozen = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut session = frozen.session(trace()?)?;
    let mut rng = SplitMix64::new(seed);
    println!("row\tdraw\tfirst\tsecond\tthird");
    for id in 0..8 {
        for d in 0..count {
            session.reset_sequence()?;
            session.advance_token(id)?;
            let mut next = || session.sample_next(temperature, 1., &mut rng);
            println!("{id}\t{d}\t{}\t{}\t{}", next()?, next()?, next()?);
        }
    }
    Ok(())
}

pub(super) fn run(cmd: &str, args: &[String]) -> TokenResult<()> {
    match (cmd, args) {
        ("spacing", tail) => spacing::run(tail),
        ("stories", tail) => stories::run(tail),
        ("distribution", [s, d]) => distribution(config(s, d)?),
        ("save", [s, d, c, n, path]) => {
            save(config(s, d)?, c.parse()?, n.parse()?, path.as_ref())
        }
        ("sample", [path, n, t, s]) => {
            sample(path.as_ref(), n.parse()?, t.parse()?, s.parse()?)
        }
        _ => Err("expected distribution SEED SHIFT, save SEED SHIFT GAIN EPOCHS FILE or sample FILE DRAWS TEMPERATURE SEED".into()),
    }
}
