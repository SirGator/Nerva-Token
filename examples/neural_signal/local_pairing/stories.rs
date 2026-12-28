//! Transfer to held-out pairs and free continuations on one live trajectory.
//! The observer logs actual inputs and responses. No answer lookup in the loop.
use super::*;
use trainer::History;

fn train(cfg: Config, arm: &str) -> TokenResult<Development> {
    let mut net = learning(cfg, N - 2 * WIDTH, 1.)?;
    net.scale = Some(0.5);
    net.history = match arm {
        "original" | "reset" => History::Reset,
        "four" => History::Window(std::num::NonZeroUsize::new(4).unwrap()),
        "full" | "old" => History::Full,
        _ => return Err("unknown training history".into()),
    };
    if !matches!(arm, "original" | "old") {
        net.writing = crate::signed_trace()?;
    }
    let mut rng = SplitMix64::new(920000 + cfg.seed);
    for n in 0..LONG {
        if arm != "original" {
            net.shuffle_rows(&mut rng);
        }
        net.scheduled_epoch(n, 4)?;
    }
    Ok(net)
}

fn order(seed: u64) -> Vec<usize> {
    let mut tasks = (0..16).cycle().take(256).collect::<Vec<_>>();
    let mut rng = SplitMix64::new(930000 + seed);
    for n in (1..tasks.len()).rev() {
        let i = (rng.next_u64() % (n as u64 + 1)) as usize;
        tasks.swap(i, n);
    }
    tasks
}

fn play(cfg: Config, model: NeuralTokenModel, arm: &str) -> TokenResult<()> {
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut session = frozen.session(crate::signed_trace()?)?;
    let mut events = String::new();
    let mut tasks = String::new();
    'run: for code in order(cfg.seed) {
        tasks.push(char::from_digit(code as u32, 16).unwrap());
        let noun = code % 8;
        let prompted = code >= 8;
        for pos in 0..4 {
            let id = match pos {
                0 => noun,
                1 if prompted => 16 + (cfg.seed as usize + noun) % 4,
                _ => winner(&session.observe()?.logits),
            };
            events.push(char::from_digit(id as u32, 36).unwrap());
            if id == WIDTH {
                break 'run;
            }
            if arm == "no-write" {
                session.advance_without_trace_writes(id)?;
            } else {
                session.advance_token(id)?;
            }
        }
    }
    println!(
        "{}\t{}\t{arm}\t{tasks}\t{events}\t{}\t{}",
        cfg.seed,
        cfg.shift,
        session.ticks(),
        trainer::contacts(&model)
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm, opts @ ..] = args else {
        return Err("expected stories SEED SHIFT ARM [save FILE]".into());
    };
    let cfg = config(s, d)?;
    let save = match opts {
        [] if (16072..=16091).contains(&cfg.seed) => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid transfer run".into()),
    };
    let trained = train(cfg, arm)?;
    if let Some(file) = save {
        return crate::words::save(file.as_ref(), &trained.model(None)?, &vocabulary());
    }
    println!("seed\tshift\tarm\torder\tevents\tticks\tedges");
    play(cfg, trained.model(None)?, arm)?;
    if arm == "full" {
        play(cfg, trained.model(None)?, "no-write")?;
        play(cfg, trained.model(Some(Polarity::Excitatory))?, "block-e")?;
        play(cfg, trained.model(Some(Polarity::Inhibitory))?, "block-i")?;
        for i in 0..4 {
            let (g, _) = permute(&trained, i)?;
            play(cfg, trained.with_graph(g)?, &format!("permuted-{i}"))?;
        }
    }
    Ok(())
}

#[test]
fn the_only_prompted_pairs_are_held_out() -> TokenResult<()> {
    let cfg = config("16072", "3")?;
    let training = sentences(cfg, false);
    let mut counts = [0; 16];
    for code in order(cfg.seed) {
        counts[code] += 1;
        if code >= 8 {
            let animal = code % 8;
            let prefix = [animal, 16 + (cfg.seed as usize + animal) % 4];
            assert!(!training.iter().any(|r| r.starts_with(&prefix)));
            assert_eq!(
                sentences(cfg, true)
                    .iter()
                    .filter(|r| r.starts_with(&prefix))
                    .count(),
                1
            );
        }
    }
    assert_eq!(counts, [16; 16]);
    Ok(())
}

#[test]
fn group_size_one_equals_full_restarts_and_twenty_four_keeps_all() -> TokenResult<()> {
    let cfg = config("16072", "0")?;
    let mut net = learning(cfg, N - 2 * WIDTH, 1.)?;
    net.writing = crate::signed_trace()?;
    let mut record = |mode| -> TokenResult<_> {
        net.history = mode;
        let w = net.collect(0)?;
        assert!(
            w.contacts
                .iter()
                .flatten()
                .all(|e| e.evidence().samples() == 72)
        );
        Ok(w.contacts)
    };
    let group = |n| History::Window(std::num::NonZeroUsize::new(n).unwrap());
    let reset = record(History::Reset)?;
    let all = record(History::Full)?;
    let four = record(group(4))?;
    assert_eq!(record(group(1))?, reset);
    assert_eq!(record(group(24))?, all);
    assert_ne!(four, reset);
    assert_ne!(four, all);
    Ok(())
}
