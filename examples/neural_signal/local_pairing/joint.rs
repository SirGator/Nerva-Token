//! Local structure acquisition followed by ordinary next-token training on
//! the same graph. Evaluation always uses an independent frozen checkpoint.
use super::*;
#[path = "credit.rs"]
mod credit;
#[path = "starts.rs"]
mod starts;
use nerva::training::{PhaseBudgets, PhaseScheduler, TrainingPhase, TransitionConfig};

const STAGES: [usize; 3] = [64, 192, 256];

#[derive(Clone, Copy)]
struct Plan {
    profile: Profile,
    rate: f32,
    history: Exposure,
    first: u32,
}

impl Plan {
    fn parse(name: &str) -> TokenResult<Self> {
        let parts = name.split('/').collect::<Vec<_>>();
        if let [
            "starts",
            group @ ("1" | "2" | "4"),
            first @ ("1" | "2" | "4"),
        ] = parts[..]
        {
            return Ok(Self {
                history: Exposure::Fixed(group.parse()?),
                first: first.parse()?,
                ..Self::parse("steep/4/4")?
            });
        }
        let [kind, rate @ ("1" | "4"), history @ ("4" | "mix2")] = parts[..] else {
            return Err("expected PROFILE/RATE/GROUP".into());
        };
        let profile = match kind {
            "uniform" => Profile::parse("mix2/3/3/3/3/0/0")?,
            "steep" => Profile::parse("mix2/3/1/17/1/1/1")?,
            _ => return Err("unknown joint profile".into()),
        };
        Ok(Self {
            profile,
            rate: rate.parse::<f32>()? / 1000.,
            history: Exposure::parse(history)?,
            first: 1,
        })
    }

    fn local(self, cfg: Config, random: bool) -> TokenResult<(Development, SplitMix64)> {
        let mut net = self.profile.initial(cfg)?;
        let mut rng = SplitMix64::new(920000 + cfg.seed);
        let mut other = random.then(|| self.profile.initial(cfg)).transpose()?;
        let mut second = rng.clone();
        for n in 0..STAGES[0] {
            let signs = local_epoch(&mut net, &mut rng, n)?;
            if let Some(q) = &mut other {
                q.history = net.history;
                q.shuffle_rows(&mut second);
                assert_eq!(q.epoch(0, Some(&signs))?, signs);
            }
        }
        Ok((other.unwrap_or(net), rng))
    }
}

fn local_epoch(
    net: &mut Development,
    rng: &mut SplitMix64,
    n: usize,
) -> TokenResult<Vec<Option<Polarity>>> {
    net.history =
        History::Window(std::num::NonZeroUsize::new(Exposure::Mixed(2).width(n)).unwrap());
    net.shuffle_rows(rng);
    net.scheduled_epoch(n, 4)
}

struct Batch {
    words: Vec<Vec<usize>>,
    weights: Vec<Vec<u32>>,
}

fn batch(rows: &[Vec<usize>], span: usize, first: u32) -> Batch {
    let words: Vec<_> = rows.chunks(span).map(|g| g.concat()).collect();
    // A sentence boundary is an externally supplied next prompt, not
    // a scored transition. The final period still reaches the next word.
    let weights = words
        .iter()
        .map(|x| {
            (1..x.len())
                .map(|i| if i == 1 { first } else { u32::from(i % 4 != 0) })
                .collect()
        })
        .collect();
    Batch { words, weights }
}

fn init(net: &Development, rate: f32, reset: bool) -> TokenResult<NeuralTokenModel> {
    let mut graph = net.graph.clone();
    if reset {
        for edge in graph.synapses_mut().filter(|e| e.id().get() >= FIRST) {
            edge.set_weight(Weight::ZERO)?;
        }
    }
    let mut model = net.build(graph, rate)?;
    if reset {
        model.initialize_cell_biases(Default::default())?;
    }
    model.enable_trainable_cell_biases()?;
    model.set_trainable_cell_memory(|_| 0.3)?;
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    Ok(model)
}

fn advance(model: &mut NeuralTokenModel, cfg: Config, target: TrainingPhase) -> TokenResult<()> {
    let loss = model
        .evaluate_activity_language(crate::signed_trace()?, &sentences(cfg, false))?
        .loss;
    let transition = model
        .observe_training_quality(-loss, PhaseBudgets::default())?
        .ok_or("no phase change")?;
    assert_eq!(transition.to, target);
    Ok(())
}

fn train(
    model: &mut NeuralTokenModel,
    rows: &[Vec<usize>],
    span: usize,
    first: u32,
) -> TokenResult<()> {
    let b = batch(rows, span, first);
    let r = model.train_activity_language_weighted(crate::signed_trace()?, &b.words, &b.weights)?;
    assert_eq!(r.tokens, 96 - b.words.len());
    assert!(r.loss.is_finite());
    Ok(())
}

fn probe(model: &NeuralTokenModel, label: &str) -> TokenResult<NeuralTokenInference> {
    let state = model.inference_checkpoint()?;
    match label {
        "block-e" | "block-i" => {
            let polarity = if label == "block-e" {
                Polarity::Excitatory
            } else {
                Polarity::Inhibitory
            };
            let g = model.execution().network();
            let ids: Vec<_> = g
                .synapses()
                .filter(|e| {
                    e.id().get() >= FIRST && g.neuron(e.pre()).unwrap().polarity() == polarity
                })
                .map(|e| e.id())
                .collect();
            NeuralTokenInference::from_checkpoint_blocking(&state, &ids)
        }
        _ => NeuralTokenInference::from_checkpoint(&state),
    }
}

fn checkpoint(
    cfg: Config,
    model: &NeuralTokenModel,
    label: &str,
    held: bool,
    stage: usize,
    probabilities: bool,
) -> TokenResult<()> {
    let mut frozen = probe(model, label)?;
    let mut losses = [0f64; 3];
    let report = frozen.evaluate_activity_language_observed(
        crate::signed_trace()?,
        &sentences(cfg, false),
        |pos, target, step| {
            let high = step
                .logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mass: f64 = step.logits.iter().map(|&v| f64::from(v - high).exp()).sum();
            losses[pos - 1] += mass.ln() + f64::from(high - step.logits[target]);
        },
    )?;
    assert_eq!(report.tokens, 72);
    assert!((losses.iter().sum::<f64>() / 72. - f64::from(report.loss)).abs() < 1e-4);
    let line = measure_frozen(cfg, &mut frozen, label, held, 0)?;
    let [a, b, c] = losses.map(|x| x / 24.);
    let detail = if !probabilities {
        String::new()
    } else if held && stage == 256 {
        format!(
            "\t{}",
            starts::distributions(cfg, &mut frozen, label != "no-write")?
        )
    } else {
        "\t-".to_owned()
    };
    println!("{line}\t{stage}\t{a}\t{b}\t{c}{detail}");
    Ok(())
}

fn execute(
    cfg: Config,
    name: &str,
    arm: &str,
    held: bool,
    save: Option<&String>,
) -> TokenResult<()> {
    let plan = Plan::parse(name)?;
    let probabilities = name.starts_with("starts/");
    let (mut net, mut rng) = plan.local(cfg, arm == "random")?;
    let pure = arm == "local";
    let label = if arm == "joint" { name } else { arm };
    let mut model = init(&net, plan.rate, arm == "structure")?;
    if save.is_none() {
        let column = if probabilities { "\tcold_logits" } else { "" };
        println!("{}\tepochs\tmodal_nll\tverb_nll\tend_nll{column}", fields());
        checkpoint(cfg, &model, label, held, 64, probabilities)?;
    }
    for (stage, phase) in [
        (1, TrainingPhase::Consolidation),
        (2, TrainingPhase::FineTuning),
    ] {
        if !pure {
            advance(&mut model, cfg, phase)?;
        }
        for n in STAGES[stage - 1]..STAGES[stage] {
            if pure {
                local_epoch(&mut net, &mut rng, n)?;
            } else {
                net.shuffle_rows(&mut rng);
                train(&mut model, &net.rows, plan.history.width(n), plan.first)?;
            }
        }
        if pure {
            model = net.model(None)?;
        }
        if save.is_none() {
            checkpoint(cfg, &model, label, held, STAGES[stage], probabilities)?;
        }
    }
    if let Some(file) = save {
        return crate::words::save(file.as_ref(), &model, &vocabulary());
    }
    if held && arm == "joint" {
        for control in ["no-write", "block-e", "block-i"] {
            checkpoint(cfg, &model, control, true, 256, probabilities)?;
        }
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [command, rest @ ..] = args
        && command == "credit"
    {
        return credit::run(rest);
    }
    let [s, d, profile, arm, opts @ ..] = args else {
        return Err("expected joint SEED SHIFT PROFILE/RATE/GROUP ARM [save FILE]".into());
    };
    let cfg = config(s, d)?;
    let (screen, test) = if profile.starts_with("starts/") {
        (16364..=16369, 16370..=16389)
    } else {
        (16338..=16343, 16344..=16363)
    };
    let held = test.contains(&cfg.seed);
    if !matches!(arm.as_str(), "joint" | "structure" | "random" | "local") {
        return Err("unknown joint arm".into());
    }
    let file = match opts {
        [] if held || screen.contains(&cfg.seed) && arm == "joint" => None,
        [flag, file] if flag == "save" => Some(file),
        _ => return Err("invalid joint split or mode".into()),
    };
    execute(cfg, profile, arm, held, file)
}

#[test]
fn grouping_preserves_the_three_targets_and_phase_advance() -> TokenResult<()> {
    let cfg = config("15071", "3")?;
    let rows = sentences(cfg, false);
    for span in [1, 4, 24] {
        let b = batch(&rows, span, 1);
        assert_eq!(b.words.concat(), rows.concat());
        let targets: Vec<_> = b
            .words
            .iter()
            .zip(&b.weights)
            .flat_map(|(x, w)| {
                x.windows(2)
                    .zip(w)
                    .filter(|(_, a)| **a > 0)
                    .map(|(p, _)| p.to_vec())
            })
            .collect();
        let wanted: Vec<_> = rows
            .iter()
            .flat_map(|r| r.windows(2).map(<[usize]>::to_vec))
            .collect();
        assert_eq!(targets, wanted);
    }
    let plan = Plan::parse("uniform/4/mix2")?;
    let mut net = plan.profile.initial(cfg)?;
    net.epoch(0, None)?;
    let mut m = init(&net, plan.rate, false)?;
    assert_eq!(m.trainable_cell_biases(), N);
    assert_eq!(m.input_ids(), net.input);
    assert_eq!(m.output_ids(), net.output);
    advance(&mut m, cfg, TrainingPhase::Consolidation)?;
    train(&mut m, &rows, 4, 1)?;
    advance(&mut m, cfg, TrainingPhase::FineTuning)?;
    train(&mut m, &rows, 24, 1)?;
    assert_eq!(
        m.execution().network().synapse_count(),
        net.graph.synapse_count()
    );
    Ok(())
}
