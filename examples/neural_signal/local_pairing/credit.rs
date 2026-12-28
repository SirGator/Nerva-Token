//! Measure how much of the joint model's progress comes from initial sources,
//! learned parameters and the mapping of inhibitory contacts.
use super::*;

const CHECKS: [usize; 10] = [64, 80, 96, 128, 160, 192, 224, 256, 384, 512];

fn record(cfg: Config, model: &NeuralTokenModel, epoch: usize, label: &str) -> TokenResult<()> {
    let mut frozen = probe(model, label)?;
    let logits = starts::distributions(cfg, &mut frozen, true)?;
    let contacts = trainer::graph_contacts(frozen.execution().network());
    println!(
        "{}\t{}\t{label}\t{epoch}\t{contacts}\t{logits}",
        cfg.seed, cfg.shift
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, arm] = args else {
        return Err("expected credit SEED SHIFT ARM".into());
    };
    let cfg = config(s, d)?;
    let label = arm.as_str();
    if !(16390..=16409).contains(&cfg.seed)
        || !matches!(
            label,
            "joint" | "structure" | "random" | "random-reset" | "permuted"
        )
    {
        return Err("unexpected attribution split or arm".into());
    }
    let plan = Plan::parse("starts/2/1")?;
    let (mut net, mut rng) = plan.local(cfg, matches!(label, "random" | "random-reset"))?;
    if label == "permuted" {
        // After the last local epoch only the row order is needed from net.
        net.graph = permute(&net, 0)?.0;
    }
    let mut model = init(
        &net,
        plan.rate,
        matches!(label, "structure" | "random-reset"),
    )?;
    println!("seed\tshift\tarm\tepochs\tedges\tcold_logits");
    for n in 64..=512 {
        if CHECKS.contains(&n) {
            record(cfg, &model, n, label)?;
            if label == "joint" {
                record(cfg, &model, n, "block-i")?;
            }
        }
        match n {
            64 => advance(&mut model, cfg, TrainingPhase::Consolidation)?,
            192 => advance(&mut model, cfg, TrainingPhase::FineTuning)?,
            512 => break,
            _ => {}
        }
        net.shuffle_rows(&mut rng);
        train(&mut model, &net.rows, plan.history.width(n), plan.first)?;
    }
    Ok(())
}

#[test]
fn copied_probes_preserve_the_graph_and_scheduled_training() -> TokenResult<()> {
    let cfg = config("16364", "3")?;
    let plan = Plan::parse("starts/2/1")?;
    let mut net = plan.profile.initial(cfg)?;
    for _ in 0..4 {
        net.epoch(0, None)?;
    }
    let mut observed = init(&net, plan.rate, false)?;
    let mut reference = init(&net, plan.rate, false)?;
    let mut blocked = probe(&observed, "block-i")?;
    let _ = starts::distributions(cfg, &mut blocked, true)?;
    for m in [&mut observed, &mut reference] {
        advance(m, cfg, TrainingPhase::Consolidation)?;
        train(m, &net.rows, 2, 1)?;
    }
    assert_eq!(trainer::contacts(&observed), trainer::contacts(&reference));
    let measure =
        |model: &NeuralTokenModel| starts::distributions(cfg, &mut probe(model, "joint")?, true);
    assert_eq!(measure(&observed)?, measure(&reference)?);
    Ok(())
}
