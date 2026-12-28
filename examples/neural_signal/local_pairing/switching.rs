//! Two successive cues are both necessary. The two dictionaries reverse
//! every decision while leaving the four prefixes and all marginals intact.
use super::*;
#[path = "carriers.rs"]
mod carriers;
#[path = "continuity.rs"]
mod continuity;
#[path = "maturation.rs"]
mod maturation;
#[path = "mixing.rs"]
mod mixing;
#[path = "release.rs"]
mod release;
#[path = "series.rs"]
mod series;
#[path = "stability.rs"]
mod stability;

const SYMBOLS: [&str; 5] = ["weiß", "schwarz", "gleich", "anders", "."];
const WIDTH: usize = SYMBOLS.len();
const END: usize = 4;
const HEADER: &str = "seed\tshift\tarm\tcolor\toperation\ttarget\tchoice\tstop\te\ti\tlive_e\tlive_i\tcycle\tlogits\tfinal";

fn cases(shift: usize) -> Vec<Vec<usize>> {
    (0..4)
        .map(|key| {
            let (color, op) = (key / 2, key % 2);
            vec![color, 2 + op, color ^ op ^ shift, END]
        })
        .collect()
}

fn learning(cfg: Config) -> TokenResult<Development> {
    let mut net = Development::with_pool(cfg, WIDTH, cases(cfg.shift), N - 2 * WIDTH)?;
    net.scale = Some(0.5);
    Ok(net)
}

fn header() {
    println!("{HEADER}");
}

fn values(xs: &[f32]) -> String {
    assert_eq!(xs.len(), WIDTH);
    assert!(xs.iter().all(|v| v.is_finite()));
    xs.iter().map(f32::to_string).collect::<Vec<_>>().join(",")
}

fn evaluate(
    cfg: Config,
    arm: &str,
    model: NeuralTokenModel,
    cycle: &[NeuronId],
) -> TokenResult<()> {
    let ids = cycle
        .iter()
        .map(|n| n.get().to_string())
        .collect::<Vec<_>>()
        .join(",");
    evaluate_record(cfg, arm, model, &ids)
}

fn evaluate_record(cfg: Config, arm: &str, model: NeuralTokenModel, ids: &str) -> TokenResult<()> {
    let graph = model.execution().network();
    let mut counts = [0usize; 4];
    for syn in graph.synapses().filter(|s| s.id().get() >= FIRST) {
        let sign = usize::from(graph.neuron(syn.pre()).unwrap().polarity() == Polarity::Inhibitory);
        counts[sign] += 1;
        counts[sign + 2] += usize::from(syn.is_enabled() && syn.weight() != Weight::ZERO);
    }
    let topology = counts
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("\t");
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut session = frozen.session(trace()?)?;
    for row in cases(cfg.shift) {
        // One independent prompt per trial. Never correct a wrong free choice.
        // Measure the desired continuation on a different trajectory if needed.
        let advance = |sess: &mut NeuralTokenSession<'_>, i| {
            if arm == "no-write" {
                sess.advance_without_trace_writes(i)
            } else {
                sess.advance_token(i)
            }
        };
        let prefix = |sess: &mut NeuralTokenSession<'_>| -> TokenResult<()> {
            sess.reset_sequence()?;
            advance(sess, row[0])?;
            advance(sess, row[1])
        };
        prefix(&mut session)?;
        let logits = session.observe()?.logits;
        let choice = winner(&logits);
        let stop = if choice == WIDTH {
            WIDTH
        } else {
            advance(&mut session, choice)?;
            winner(&session.observe()?.logits)
        };
        if choice != row[2] {
            prefix(&mut session)?;
            advance(&mut session, row[2])?;
        }
        let conditional = session.observe()?.logits;
        println!(
            "{}\t{}\t{arm}\t{}\t{}\t{}\t{choice}\t{stop}\t{topology}\t{ids}\t{}\t{}",
            cfg.seed,
            cfg.shift,
            row[0],
            row[1],
            row[2],
            values(&logits),
            values(&conditional)
        );
    }
    Ok(())
}

fn controls(mut local: Development, random: Development) -> TokenResult<()> {
    let cfg = local.cfg;
    for (arm, block) in [
        ("local", None),
        ("no-write", None),
        ("block-e", Some(Polarity::Excitatory)),
        ("block-i", Some(Polarity::Inhibitory)),
    ] {
        evaluate(cfg, arm, local.model(block)?, &[])?;
    }
    evaluate(cfg, "random", random.model(None)?, &[])?;
    for i in 0..4 {
        let (graph, cycle) = transfer::permute(&local, i)?;
        evaluate(
            cfg,
            &format!("permuted-{i}"),
            local.with_graph(graph)?,
            &cycle,
        )?;
    }
    local.offsets.fill(0.);
    evaluate(cfg, "zeroed", local.model(None)?, &[])
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [cmd, tail @ ..] = args {
        match cmd.as_str() {
            "carriers" => return carriers::run(tail),
            "mixing" => return mixing::run(tail),
            "release" => return release::run(tail),
            "maturation" => return maturation::run(tail),
            #[cfg(feature = "cuda")]
            "bounds" => return series::bounds::run(tail),
            #[cfg(feature = "cuda")]
            "drift" => return series::drift::run(tail),
            "traces" => return series::traces::run(tail),
            "export-stream" => return series::export(tail),
            "series" => return series::run(tail),
            "delay" => return series::delay::run(tail),
            "context" => return series::delay::context::run(tail),
            "complementary" => return series::delay::complementary::run(tail),
            "stability" => return stability::run(tail),
            "continuity" => return continuity::run(tail),
            _ => {}
        }
    }
    let [seed, d] = args else {
        return Err("expected switch SEED SHIFT".into());
    };
    let cfg = Config {
        seed: seed.parse()?,
        shift: d.parse()?,
        gain: 3,
        rate: 0.003,
    };
    if cfg.shift > 1 || !(15746..=15765).contains(&cfg.seed) {
        return Err("invalid switch seed or mapping".into());
    }
    let mut local = learning(cfg)?;
    let mut random = learning(cfg)?;
    header();
    for n in 0..256 {
        let birth = local.scheduled_epoch(n, 4)?;
        assert_eq!(random.epoch(0, Some(&birth))?, birth);
    }
    controls(local, random)
}

#[test]
fn response_requires_both_cues_and_preserves_every_marginal() -> TokenResult<()> {
    for shift in 0..2 {
        let trials = cases(shift);
        let other = cases(1 - shift);
        for (i, p) in trials.iter().enumerate() {
            assert_eq!(p[..2], other[i][..2]);
            assert_ne!(p[2], other[i][2]);
            assert_eq!(p[3], END);
            for j in 0..2 {
                let mut options: Vec<_> = trials
                    .iter()
                    .filter(|q| q[j] == p[j])
                    .map(|q| q[2])
                    .collect();
                options.sort();
                assert_eq!(options, [0, 1]);
            }
        }
        let net = learning(Config {
            seed: 15746,
            shift,
            gain: 3,
            rate: 0.003,
        })?;
        for &id in &net.output {
            assert!(net.graph.incoming_synapse_ids(id).is_empty());
        }
    }
    Ok(())
}
