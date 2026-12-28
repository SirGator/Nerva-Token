//! Factorial responses to all combinations from rest. Keep evaluation
//! branches and extra diagnostic ticks outside the deployed graph.
use super::*;

fn model(cfg: Config, arm: &str) -> TokenResult<Development> {
    let v = arm
        .split('/')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let [ticks @ (3 | 4), r @ (30 | 60), h @ (30 | 50)] = v[..] else {
        return Err("unplanned duration or persistence".into());
    };
    let profile = Profile::parse("mix2/3/1/17/1/1/1")?;
    let (net, _) = develop(cfg.seed, profile.schedule, false, || {
        let mut net = profile.initial(cfg)?;
        net.ticks = ticks;
        if (r, h) != (30, 30) {
            net.memory = Some([r as f32 / 100., h as f32 / 100.]);
        }
        Ok(net)
    })?;
    Ok(net)
}

fn panel(mut model: NeuralTokenModel) -> TokenResult<Vec<Vec<f32>>> {
    let ticks = model.ticks_per_token();
    let mut stream = model.activity_stream(&[1.], crate::signed_trace()?)?;
    let mut response = Vec::with_capacity(8 * 4 * 7);
    for noun in 0..8 {
        for modal in 16..20 {
            stream.reset_sequence()?;
            for _ in 0..ticks {
                stream.tick(Some(noun))?;
            }
            response.push(stream.observe()?.logits);
            for _ in 0..6 {
                stream.tick(Some(modal))?;
                response.push(stream.observe()?.logits);
            }
            assert_eq!(stream.ticks(), u64::from(ticks) + 6);
        }
    }
    Ok(response)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [seed, d, arm] = args else {
        return Err("expected contrast SEED SHIFT TICKS/RECEPTOR/INNER".into());
    };
    let cfg = config(seed, d)?;
    if !(16272..=16291).contains(&cfg.seed) {
        return Err("unplanned contrast seed".into());
    }
    let net = model(cfg, arm)?;
    let table = panel(net.model(None)?)?
        .iter()
        .map(|r| values(r))
        .collect::<Vec<_>>()
        .join(";");
    println!("{}\tresponses", fields());
    println!(
        "{}\t{table}",
        measurements(cfg, net.model(None)?, arm, true, 0)?
    );
    Ok(())
}

#[test]
fn diagnostic_ticks_match_the_frozen_token_session() -> TokenResult<()> {
    let mut net = Profile::parse("mix2/3/1/17/1/1/1")?.initial(config("16272", "3")?)?;
    net.memory = Some([0.6, 0.5]);
    for t in [3, 4] {
        net.ticks = t;
        net.scheduled_epoch(0, 4)?;
        let data = panel(net.model(None)?)?;
        let mut inference =
            NeuralTokenInference::from_checkpoint(&net.model(None)?.inference_checkpoint()?)?;
        let mut session = inference.session(crate::signed_trace()?)?;
        assert_eq!(data.len(), 224);
        for n in 0..8 {
            for c in 0..4 {
                session.reset_sequence()?;
                let start = (n * 4 + c) * 7;
                assert_eq!(session.push_token(n)?.logits, data[start]);
                assert_eq!(session.push_token(16 + c)?.logits, data[start + t as usize]);
            }
        }
    }
    Ok(())
}
