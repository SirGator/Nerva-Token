//! Passive diagnostics. This replays independent prefixes at frozen epochs
//! and checks which inner cells were actually eligible for both color cells.
use super::*;

fn list(values: impl IntoIterator<Item = f32>) -> String {
    values
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn observe(net: &Development, epoch: usize) -> TokenResult<()> {
    let stats = net.collect(0)?;
    let mut model = net.model(None)?;
    let mut stream = model.activity_stream(&[1.], trace()?)?;
    let mut sources = vec![];
    let mut outputs = vec![];
    for trial in cases(net.cfg.shift) {
        stream.reset_sequence()?;
        for &token in &trial[..2] {
            for _ in 0..TICKS {
                stream.tick(Some(token))?;
            }
        }
        let x = stream.execution().state().previous_outputs();
        sources.push(x.to_vec());
        outputs.push(stream.observe()?.logits);
    }
    let log0 = list(outputs.iter().map(|v| v[0]));
    let log1 = list(outputs.iter().map(|v| v[1]));
    let mut details = vec![vec![(0_f64, None); N]; 2];
    for (j, table) in details.iter_mut().enumerate() {
        for (src, window) in net.pools[j].iter().zip(&stats.contacts[j]) {
            let g = net.rule.score(src.sign, window.evidence()).unwrap();
            let w = src
                .edge
                .map(|id| net.graph.synapse(id).unwrap().weight().get());
            table[src.source.get() as usize] = (g, w);
        }
    }
    for i in 2 * WIDTH..N {
        let x = list(sources.iter().map(|v| v[i]));
        let weight = |j: usize| details[j][i].1.unwrap_or(-1.);
        println!(
            "{}\t{}\t{epoch}\t{i}\t{x}\t{}\t{}\t{}\t{}\t{}\t{}\t{log0}\t{log1}",
            net.cfg.seed,
            net.cfg.shift,
            details[0][i].0,
            details[1][i].0,
            weight(0),
            weight(1),
            net.offsets[0],
            net.offsets[1]
        );
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d] = args else {
        return Err("expected carriers SEED SHIFT".into());
    };
    let cfg = Config {
        seed: s.parse()?,
        shift: d.parse()?,
        gain: 3,
        rate: 0.003,
    };
    if cfg.shift > 1 || !(15746..=15765).contains(&cfg.seed) {
        return Err("invalid replay".into());
    }
    println!("seed\tshift\tepoch\tsource\tx\tscore0\tscore1\tw0\tw1\tb0\tb1\tlog0\tlog1");
    let mut local = learning(cfg)?;
    observe(&local, 0)?;
    for epoch in 1..=256 {
        local.scheduled_epoch(epoch - 1, 4)?;
        if matches!(epoch, 16 | 64 | 256) {
            observe(&local, epoch)?;
        }
    }
    Ok(())
}
