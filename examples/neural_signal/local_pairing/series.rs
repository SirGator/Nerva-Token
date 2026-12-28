//! No restart between tasks. Interventions are evaluated on independent
//! models with the same learned graph and the same sequence of prompts.
use super::*;
#[cfg(feature = "cuda")]
#[path = "bounds.rs"]
pub(super) mod bounds;
#[path = "delay.rs"]
pub(super) mod delay;
#[cfg(feature = "cuda")]
#[path = "drift.rs"]
pub(super) mod drift;
#[path = "traces.rs"]
pub(super) mod traces;
use nerva_token::EventStream;

const ORDER: [usize; 16] = [0, 0, 1, 0, 2, 0, 3, 1, 1, 2, 1, 3, 2, 2, 3, 3];
const T: u32 = 4;
const PROFILE: &str = "17/1/17/4/1";

fn advance(
    stream: &mut EventStream<'_>,
    id: Option<usize>,
    ticks: u32,
    clear: bool,
    mut meter: Option<&mut traces::Meter>,
) -> TokenResult<()> {
    for _ in 0..ticks {
        if let Some(m) = meter.as_deref_mut() {
            stream.tick_observed(id, |i, _, _, change| m.add(i, change))?;
        } else {
            stream.tick(id)?;
        }
        if clear {
            stream.clear_synaptic_trace();
        }
    }
    Ok(())
}

pub(super) fn observe(
    cfg: Config,
    mut model: NeuralTokenModel,
    arm: &str,
    gap: u32,
    clear: bool,
    rounds: usize,
) -> TokenResult<()> {
    let mut stream = model.activity_stream(&[1.], trace()?)?;
    Run {
        cfg,
        arm,
        gap,
        clear,
        reset_after_cue: false,
        rounds,
    }
    .play(&mut stream, None)
}

struct Run<'a> {
    cfg: Config,
    arm: &'a str,
    gap: u32,
    clear: bool,
    reset_after_cue: bool,
    rounds: usize,
}
impl Run<'_> {
    fn play(
        self,
        stream: &mut EventStream<'_>,
        mut meter: Option<&mut traces::Meter>,
    ) -> TokenResult<()> {
        let Self {
            cfg,
            arm,
            gap,
            clear,
            reset_after_cue,
            rounds,
        } = self;
        let inputs = cases(cfg.shift);
        for (n, i) in ORDER
            .into_iter()
            .cycle()
            .take(rounds * ORDER.len())
            .enumerate()
        {
            let [a, b, y, _] = inputs[i][..] else {
                unreachable!()
            };
            advance(stream, Some(a), T, clear, meter.as_deref_mut())?;
            if reset_after_cue {
                stream.reset_activity_keep_trace()?;
            }
            advance(stream, None, gap, clear, meter.as_deref_mut())?;
            advance(stream, Some(b), T, clear, meter.as_deref_mut())?;
            let logits = stream.observe()?.logits;
            let color = winner(&logits);
            // The conditional score for the target punctuation mark must follow
            // the intended color. Return to the live trajectory for generation.
            let mut conditional = String::new();
            if color != y {
                let at_choice = stream.point()?;
                advance(stream, Some(y), T, clear, None)?;
                conditional = values(&stream.observe()?.logits);
                stream.restore_point(&at_choice)?;
            }
            let mut end = WIDTH;
            let mut after = String::new();
            if color != WIDTH {
                advance(stream, Some(color), T, clear, meter.as_deref_mut())?;
                let z = stream.observe()?.logits;
                end = winner(&z);
                after = values(&z);
                if end != WIDTH {
                    advance(stream, Some(end), T, clear, meter.as_deref_mut())?;
                }
            }
            let extra = meter
                .as_deref_mut()
                .map_or_else(String::new, |m| m.row(n + 1, stream));
            println!(
                "{}\t{}\t{arm}\t{gap}\t{}\t{n}\t{i}\t{color}\t{end}\t{}\t{}\t{after}\t{conditional}{extra}",
                cfg.seed,
                cfg.shift,
                u8::from(clear),
                stream.ticks(),
                values(&logits)
            );
            if color == WIDTH || end == WIDTH {
                break;
            }
        }
        Ok(())
    }
}

fn block_core(net: &Development, arm: &str) -> TokenResult<NeuralTokenModel> {
    let mut g = net.graph.clone();
    let pre = g
        .synapses()
        .filter(|s| s.id().get() < FIRST)
        .filter(|s| {
            let id = s.pre().get() as usize;
            match arm {
                "feedback" => (WIDTH..2 * WIDTH).contains(&id),
                "core-e" => {
                    id >= 2 * WIDTH && g.neuron(s.pre()).unwrap().polarity() == Polarity::Excitatory
                }
                "core-i" => {
                    id >= 2 * WIDTH && g.neuron(s.pre()).unwrap().polarity() == Polarity::Inhibitory
                }
                _ => unreachable!(),
            }
        })
        .map(Synapse::id)
        .collect::<Vec<_>>();
    assert!(!pre.is_empty());
    for id in pre {
        g.synapse_mut(id).unwrap().set_enabled(false);
    }
    net.with_graph(g)
}

const COLUMNS: &str =
    "seed\tshift\tarm\tgap\tclear\tindex\tcase\tcolor\tstop\tticks\tlogits\tafter\tconditional";
pub(super) fn header() {
    println!("{COLUMNS}");
}

pub(super) fn train(seed: u64, shift: usize) -> TokenResult<Development> {
    let mut local = stability::Profile::parse(PROFILE)?.build(seed, shift)?;
    for n in 0..1024 {
        local.scheduled_epoch(n, 32)?;
    }
    Ok(local)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let (seed, d, save) = match args {
        [s, d] => (s, d, None),
        [cmd, s, d, path] if cmd == "save" => (s, d, Some(path)),
        _ => return Err("expected series SEED SHIFT or series save SEED SHIFT PATH".into()),
    };
    let (seed, d) = (seed.parse::<u64>()?, d.parse::<usize>()?);
    if !(15888..=15907).contains(&seed) {
        return Err("invalid series seed".into());
    }
    if let Some(path) = save {
        let local = train(seed, d)?;
        return crate::words::save(
            path.as_ref(),
            &local.model(None)?,
            &SYMBOLS.map(str::to_string),
        );
    }
    let (mut local, other) = coupled(seed, d)?;
    header();
    for gap in [0, 1, 2, 4, 8, 16] {
        for clear in [false, true] {
            observe(local.cfg, local.model(None)?, "local", gap, clear, 16)?;
        }
    }
    let test = |arm: &str, model| observe(local.cfg, model, arm, 0, false, 16);
    test("random", other.model(None)?)?;
    test("block-e", local.model(Some(Polarity::Excitatory))?)?;
    test("block-i", local.model(Some(Polarity::Inhibitory))?)?;
    for arm in ["core-e", "core-i", "feedback"] {
        test(arm, block_core(&local, arm)?)?;
    }
    for i in 0..4 {
        let (g, _) = transfer::permute(&local, i)?;
        test(&format!("permuted-{i}"), local.with_graph(g)?)?;
    }
    local.offsets.fill(0.);
    test("zeroed", local.model(None)?)
}

#[test]
fn series_contains_all_successors_and_branching_does_not_change_choices() -> TokenResult<()> {
    use std::collections::BTreeSet;
    let seen: BTreeSet<_> = ORDER.iter().zip(ORDER.iter().cycle().skip(1)).collect();
    assert_eq!(seen.len(), 16);
    let net = stability::Profile::parse(PROFILE)?.build(15888, 1)?;
    let mut model = net.model(None)?;
    let mut s = model.activity_stream(&[1.], trace()?)?;
    advance(&mut s, Some(0), T, false, None)?;
    let p = s.point()?;
    advance(&mut s, Some(1), T, false, None)?;
    let x = s.execution().outputs().to_vec();
    let w = s.execution().synaptic_trace().to_vec();
    s.restore_point(&p)?;
    advance(&mut s, Some(2), T, false, None)?;
    s.restore_point(&p)?;
    advance(&mut s, Some(1), T, false, None)?;
    assert_eq!(s.execution().outputs(), x);
    assert_eq!(s.execution().synaptic_trace(), w);
    assert_eq!(s.ticks(), u64::from(T) * 2);
    Ok(())
}

fn coupled(seed: u64, d: usize) -> TokenResult<(Development, Development)> {
    let mut local = stability::Profile::parse(PROFILE)?.build(seed, d)?;
    let mut other = stability::Profile::parse(PROFILE)?.build(seed, d)?;
    for n in 0..1024 {
        let birth = local.scheduled_epoch(n, 32)?;
        assert_eq!(other.epoch(0, Some(&birth))?, birth);
    }
    Ok((local, other))
}

pub(super) fn export(args: &[String]) -> TokenResult<()> {
    let [s, d, folder] = args else {
        return Err("expected export-stream SEED SHIFT NEW_DIRECTORY".into());
    };
    let (seed, d) = (s.parse::<u64>()?, d.parse::<usize>()?);
    if !(15934..=15953).contains(&seed) || d > 1 {
        return Err("invalid stream graph".into());
    }
    let folder = std::path::Path::new(folder);
    std::fs::create_dir(folder)?;
    let (local, other) = coupled(seed, d)?;
    let vocab = SYMBOLS.map(str::to_string);
    let save = |label: &str, model: NeuralTokenModel| -> TokenResult<()> {
        let path = folder.join(format!("{label}.nvt"));
        crate::words::save(&path, &model, &vocab)?;
        // Verify even the disabled contacts and their polarities survive packing.
        let (stored, words) = nerva_token::NeuralTokenCheckpoint::read_with_vocabulary(
            std::io::BufReader::new(std::fs::File::open(&path)?),
        )?;
        let restored = NeuralTokenInference::from_checkpoint(&stored)?;
        assert_eq!(vocab.as_slice(), words);
        let graph = model.execution().network();
        let other = restored.execution().network();
        assert_eq!(graph.synapse_count(), other.synapse_count());
        for s in graph.synapses() {
            let t = other
                .synapse(s.id())
                .ok_or("lost contact in frozen export")?;
            assert_eq!(
                (s.pre(), s.post(), s.weight(), s.is_enabled()),
                (t.pre(), t.post(), t.weight(), t.is_enabled())
            );
            assert_eq!(
                graph.neuron(s.pre()).unwrap().polarity(),
                other.neuron(t.pre()).unwrap().polarity()
            );
        }
        Ok(())
    };
    save("local", local.model(None)?)?;
    save("random", other.model(None)?)?;
    save("block-e", local.model(Some(Polarity::Excitatory))?)?;
    save("block-i", local.model(Some(Polarity::Inhibitory))?)?;
    for arm in ["core-e", "core-i", "feedback"] {
        save(arm, block_core(&local, arm)?)?;
    }
    for i in 0..4 {
        let (g, _) = transfer::permute(&local, i)?;
        save(&format!("permuted-{i}"), local.with_graph(g)?)?;
    }
    Ok(())
}
