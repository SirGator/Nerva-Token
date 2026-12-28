//! Change only the time between two opportunities to form a contact.
use super::*;

pub(super) fn topology(net: &Development) -> String {
    net.pools
        .iter()
        .map(|pool| {
            let mut edges = pool
                .iter()
                .filter_map(|p| {
                    p.edge.map(|id| {
                        let syn = net.graph.synapse(id).unwrap();
                        assert_eq!(p.source, syn.pre());
                        (id, format!("{}:{}", p.source.get(), syn.weight().get()))
                    })
                })
                .collect::<Vec<_>>();
            edges.sort_by_key(|e| e.0);
            edges
                .into_iter()
                .map(|(_, e)| e)
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join("|")
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, interval] = args else {
        return Err("expected maturation SEED SHIFT INTERVAL".into());
    };
    let (seed, shift, interval) = (
        s.parse::<u64>()?,
        d.parse::<usize>()?,
        interval.parse::<usize>()?,
    );
    if !(15822..=15841).contains(&seed) || ![4, 16, 32, 48].contains(&interval) {
        return Err("invalid maturation run".into());
    }
    let build = || release::build(seed, shift, "u/0.5/0.5/0.003");
    let mut local = build()?;
    let mut random = (interval == 32).then(build).transpose()?;
    println!("{}", HEADER.replace("cycle", "detail"));
    for n in 0..1024 {
        let birth = local.scheduled_epoch(n, interval)?;
        if let Some(other) = &mut random {
            assert_eq!(other.epoch(0, Some(&birth))?, birth);
        }
        if [256, 512, 1024].contains(&(n + 1)) {
            evaluate_record(
                local.cfg,
                &format!("{interval}/{}", n + 1),
                local.model(None)?,
                &topology(&local),
            )?;
        }
    }
    if let Some(other) = random {
        controls(local, other)?;
    }
    Ok(())
}
