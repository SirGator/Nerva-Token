//! Unseen combinations and counterfactual inhibitory source permutations.
use super::*;

const WIDTH: usize = 21;
const STOP: usize = 20;
const MODALS: [&str; 4] = ["können", "sollen", "wollen", "dürfen"];

fn sentences(cfg: Config, unseen: bool) -> Vec<Vec<usize>> {
    (0..8)
        .flat_map(|i| {
            (0..4)
                .filter(move |&m| ((cfg.seed as usize + i) % 4 == m) == unseen)
                .map(move |m| vec![i, 16 + m, 8 + (i + cfg.shift) % 8, STOP])
        })
        .collect()
}

fn learning(cfg: Config) -> TokenResult<Development> {
    let mut trained = Development::from_examples(cfg, WIDTH, sentences(cfg, false))?;
    trained.scale = Some(0.1);
    Ok(trained)
}

/// One cycle through the complete set of inhibitory cell IDs. Apply
/// this bijection only to the new contacts, preserving the post, ID,
/// weight and the within-source grouping of all those contacts.
fn permute(net: &Development, index: u64) -> TokenResult<(Network, Vec<NeuronId>)> {
    let mut graph = net.graph.clone();
    let mut inhibitory: Vec<_> = graph
        .neuron_ids()
        .filter(|&id| graph.neuron(id).unwrap().polarity() == Polarity::Inhibitory)
        .collect();
    let mut rng = SplitMix64::new(net.cfg.seed ^ 0x9ea484cc39b2fe37 ^ (index << 32));
    for n in (1..inhibitory.len()).rev() {
        let j = (rng.next_u64() % (n as u64 + 1)) as usize;
        inhibitory.swap(n, j);
    }
    let mut map: Vec<_> = graph.neuron_ids().collect();
    assert!(inhibitory.len() > 1);
    for (n, id) in inhibitory.iter().enumerate() {
        map[id.get() as usize] = inhibitory[(n + 1) % inhibitory.len()];
    }
    for p in net
        .pools
        .iter()
        .flatten()
        .filter(|p| p.sign == Polarity::Inhibitory)
    {
        if let Some(id) = p.edge {
            let old = graph.remove_synapse(id)?;
            let source = map[old.pre().get() as usize];
            assert_ne!(source, old.pre());
            graph.add_synapse(Synapse::new(
                id,
                source,
                old.post(),
                old.weight(),
                old.delay_us(),
                old.is_plastic(),
            )?)?;
        }
    }
    graph.validate_indices()?;
    Ok((graph, inhibitory))
}

fn evaluate(
    net: &Development,
    arm: &str,
    model: NeuralTokenModel,
    mapping: &[NeuronId],
) -> TokenResult<()> {
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut session = frozen.session(trace()?)?;
    let labels = mapping
        .iter()
        .map(|id| id.get().to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut active = [0u32; 2];
    let mut counts = [0u32; 2];
    for syn in model
        .execution()
        .network()
        .synapses()
        .filter(|s| s.id().get() >= FIRST)
    {
        let k =
            usize::from(net.graph.neuron(syn.pre()).unwrap().polarity() == Polarity::Inhibitory);
        counts[k] += 1;
        active[k] += u32::from(syn.is_enabled() && syn.weight() != Weight::ZERO);
    }
    for unseen in [false, true] {
        for row in sentences(net.cfg, unseen) {
            session.reset_sequence()?;
            let mut step = |i| -> TokenResult<Vec<f32>> {
                if arm == "no-write" {
                    session.advance_without_trace_writes(i)?;
                } else {
                    session.advance_token(i)?;
                }
                Ok(session.observe()?.logits)
            };
            let _ = step(row[0])?;
            let logits = step(row[1])?;
            let verb = winner(&logits);
            let stop = if verb < WIDTH {
                winner(&step(verb)?)
            } else {
                WIDTH
            };
            let raw = logits
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let fields = counts
                .into_iter()
                .chain(active)
                .map(|k| k.to_string())
                .collect::<Vec<_>>()
                .join("\t");
            println!(
                "{}\t{}\t{arm}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{verb}\t{stop}\t{fields}\t{labels}\t{raw}",
                net.cfg.seed,
                net.cfg.shift,
                usize::from(unseen),
                row[0],
                row[1],
                row[2],
                WORDS[row[0]],
                MODALS[row[1] - 16],
                WORDS[row[2]]
            );
        }
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [seed, shift] = args else {
        return Err("expected transfer SEED SHIFT".into());
    };
    let cfg = Config {
        seed: seed.parse()?,
        gain: 3,
        rate: 0.003,
        shift: shift.parse()?,
    };
    if !matches!(cfg.shift, 0 | 3) {
        return Err("invalid transfer dictionary".into());
    }
    let mut local = learning(cfg)?;
    let mut random = learning(cfg)?;
    for _ in 0..256 {
        let signs = local.epoch(0, None)?;
        assert_eq!(random.epoch(0, Some(&signs))?, signs);
    }
    println!(
        "seed\tshift\tarm\tunseen\trow\tmodal\ttarget\tnoun\taux\tword\tverb\tstop\te\ti\tlive_e\tlive_i\tcycle\tlogits"
    );
    for (arm, block) in [
        ("local", None),
        ("no-write", None),
        ("block-e", Some(Polarity::Excitatory)),
        ("block-i", Some(Polarity::Inhibitory)),
    ] {
        evaluate(&local, arm, local.model(block)?, &[])?;
    }
    evaluate(&random, "random", random.model(None)?, &[])?;
    for index in 0..4 {
        let (graph, cycle) = permute(&local, index)?;
        evaluate(
            &local,
            &format!("permuted-{index}"),
            local.with_graph(graph)?,
            &cycle,
        )?;
    }
    local.offsets.fill(0.);
    evaluate(&local, "zeroed", local.model(None)?, &[])
}

#[test]
fn transfer_split_and_intervention_are_specific() -> TokenResult<()> {
    let cfg = Config {
        seed: 15651,
        shift: 0,
        gain: 3,
        rate: 0.003,
    };
    let train = sentences(cfg, false);
    let held = sentences(cfg, true);
    assert_eq!((train.len(), held.len()), (24, 8));
    for row in held {
        assert!(!train.contains(&row));
        assert_eq!(train.iter().filter(|r| r[0] == row[0]).count(), 3);
        assert_eq!(train.iter().filter(|r| r[1] == row[1]).count(), 6);
    }
    let mut net = learning(cfg)?;
    for _ in 0..4 {
        net.epoch(0, None)?;
    }
    let (other, cycle) = permute(&net, 0)?;
    assert_eq!(cycle.len(), (N - 2 * WIDTH) / 5);
    assert_eq!(other.synapse_count(), net.graph.synapse_count());
    let mut changed = 0;
    for s in net.graph.synapses() {
        let t = other.synapse(s.id()).unwrap();
        assert_eq!(s.weight(), t.weight());
        assert_eq!(s.post(), t.post());
        let signed = s.id().get() >= FIRST && cycle.contains(&s.pre());
        assert_eq!(s.pre() != t.pre(), signed);
        changed += usize::from(signed);
    }
    assert!(changed > 0);
    Ok(())
}
