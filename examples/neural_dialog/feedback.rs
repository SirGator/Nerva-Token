//! How soon can an emitted token affect the next decision? Both branches
//! start at the very same answer point. Only their next drive differs.
use super::*;

fn winner(scores: &[f32]) -> TokenResult<usize> {
    if scores.iter().any(|a| !a.is_finite()) {
        return Err("non-finite output".into());
    }
    Ok(scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or("missing output cells")?
        .0)
}

fn compare(
    out: &mut impl Write,
    t: u64,
    i: usize,
    j: usize,
    a: &[f32],
    b: &[f32],
) -> TokenResult<()> {
    let (u, v) = (winner(a)?, winner(b)?);
    let mut changed = 0usize;
    let (mut sum, mut max) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let diff = (f64::from(x) - f64::from(y)).abs();
        changed += usize::from(diff != 0.0);
        sum += diff * diff;
        max = max.max(diff);
    }
    let rms = (sum / a.len() as f64).sqrt();
    writeln!(
        out,
        "{t}\t{changed}\t{rms}\t{max}\t{u}\t{v}\t{}\t{}\t{}\t{}",
        a[i], a[j], b[i], b[j]
    )?;
    Ok(())
}

pub(super) fn run(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let period = model.ticks_per_token();
    let n = model.input_ids().len();
    let mut lane = model.tick_stream(trace)?;
    for line in src.lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        let &[raw, i, j, wait, extra, ref tail @ ..] = fields.as_slice() else {
            return Err(
                "expected hex prompt, two port indices, initial wait and extra ticks".into(),
            );
        };
        let input_wait = match tail {
            [] => 0,
            [value] => value.parse::<u32>()?,
            _ => return Err("only one optional input gap is allowed".into()),
        };
        if input_wait == u32::MAX {
            return Err("invalid input gap".into());
        }
        let text = from_hex(raw)?;
        let (i, j) = (i.parse::<usize>()?, j.parse::<usize>()?);
        if i >= n || j >= n || i == j || text.is_empty() {
            return Err("expected a prefix and two different valid ports".into());
        }
        let (wait, extra) = (wait.parse::<u32>()?, extra.parse::<u32>()?);
        let prompt = match format {
            Format::Dialog(t) => t.prompt(&text)?,
            Format::Plain(t) => t.encode(&text)?,
        };
        lane.reset_sequence()?;
        for (index, id) in prompt.into_iter().enumerate() {
            if index > 0 {
                for _ in 0..input_wait {
                    lane.tick(None)?;
                }
            }
            for _ in 0..period {
                lane.tick(Some(id))?;
            }
        }
        for _ in 0..wait {
            lane.tick(None)?;
        }
        let z = lane.observe()?.logits;
        compare(&mut out, 0, i, j, &z, &z)?;
        // Keep only one other point, even when extending the observation
        // window. Alternate branches so that each starts where it stopped.
        let mut other = lane.point()?;
        for t in 1..=u64::from(period) + u64::from(extra) {
            let pulse = |id| (t <= u64::from(period)).then_some(id);
            let odd = t % 2 == 1;
            lane.tick(pulse(if odd { i } else { j }))?;
            let a = lane.observe()?.logits;
            let current = lane.point()?;
            lane.restore_point(&other)?;
            other = current;
            lane.tick(pulse(if odd { j } else { i }))?;
            let b = lane.observe()?.logits;
            let (left, right) = if odd { (&a, &b) } else { (&b, &a) };
            compare(&mut out, t, i, j, left, right)?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::{NeuralTokenConfig, NeuralTokenModel, RegionalContacts};
    #[test]
    fn regional_latency_matches_explicit_branch_replay() -> TokenResult<()> {
        let (g, x, y) = NeuralTokenModel::regional_graph(
            32,
            8,
            RegionalContacts {
                input_to_core: 64,
                core_to_core: 64,
                core_to_output: 64,
                output_to_core: 8,
            },
            87,
        )?;
        let m =
            NeuralTokenModel::from_network_with_period(g, x, y, NeuralTokenConfig::default(), 2)?;
        let mut f = NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?;
        let v = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        for bad in [
            "41\t0\t0\t0\t2",
            "41\t0\t8\t0\t2",
            "41\t1\t0\t0",
            "\t1\t2\t0\t0",
            "41\t1\t2\t0\t-1",
            "41\t1\t2\t0\t1\t-1",
            "41\t1\t2\t0\t1\t1\t1",
        ] {
            assert!(run(&v, &mut f, rule()?, bad.as_bytes(), Vec::new()).is_err());
        }
        let mut out = vec![];
        run(
            &v,
            &mut f,
            rule()?,
            &b"4344\t0\t1\t1\t4\t2\n4344\t1\t0\t1\t4\t2\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|line| {
                line.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 14);
        let mut s = f.session(rule()?)?;
        for (k, r) in rows[..7].iter().enumerate() {
            assert_eq!(r.len(), 10);
            assert_eq!(r[0], k as f64);
            assert_eq!(r[..4], rows[k + 7][..4]);
            assert_eq!(r[4], rows[k + 7][5]);
            assert_eq!(r[5], rows[k + 7][4]);
            assert_eq!(r[1] == 0., k < 3);
            assert_eq!(r[3] == 0., k < 3);
            for (p, id) in [0, 1].into_iter().enumerate() {
                s.reset_sequence()?;
                s.advance_token(2)?;
                s.tick_without_input()?;
                s.tick_without_input()?;
                s.advance_token(3)?;
                s.tick_without_input()?;
                if k == 1 {
                    continue;
                }
                if k >= 2 {
                    s.advance_token(id)?;
                }
                for _ in 2..k {
                    s.tick_without_input()?;
                }
                let logits = s.observe()?.logits;
                assert_eq!(winner(&logits)?, r[4 + p] as usize);
                assert_eq!(logits[0], r[6 + 2 * p] as f32);
                assert_eq!(logits[1], r[7 + 2 * p] as f32);
            }
        }
        Ok(())
    }
}
