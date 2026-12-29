//! Compare two equal-length input streams on one frozen graph. Retain one
//! snapshot for measurement, never feed it into a prediction.
use super::*;
use std::collections::HashSet;

#[derive(Default, Copy, Clone)]
struct Distance {
    count: usize,
    sum_sq: f64,
}

impl Distance {
    fn add(&mut self, a: f32, b: f32) -> TokenResult<()> {
        if !a.is_finite() || !b.is_finite() {
            return Err("non-finite activity in trajectory".into());
        }
        self.count += 1;
        self.sum_sq += (f64::from(a) - f64::from(b)).powi(2);
        Ok(())
    }

    fn rms(self) -> f64 {
        (self.sum_sq / self.count.max(1) as f64).sqrt()
    }
}

pub(super) fn run(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
) -> TokenResult<()> {
    let Format::Plain(vocab) = format else {
        return Err("expected plain graph".into());
    };
    compare(
        vocab,
        model,
        trace,
        io::stdin().lock(),
        io::BufWriter::new(io::stdout().lock()),
    )
}

pub(super) fn port_groups(model: &NeuralTokenInference) -> TokenResult<Vec<usize>> {
    let inputs: HashSet<_> = model.input_ids().iter().copied().collect();
    let outputs: HashSet<_> = model.output_ids().iter().copied().collect();
    if !inputs.is_disjoint(&outputs) {
        return Err("the diagnostic requires disjoint input and output ports".into());
    }
    // Use stable port identities even after structural development.
    let groups: Vec<_> = model
        .execution()
        .neuron_ids()
        .iter()
        .map(|id| {
            if inputs.contains(id) {
                0
            } else if outputs.contains(id) {
                2
            } else {
                1
            }
        })
        .collect();
    Ok(groups)
}

fn compare(
    vocab: &Tokenizer,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let groups = port_groups(model)?;
    let period = model.ticks_per_token();
    let mut lane = model.tick_stream(trace)?;
    let (mut cells, mut traces) = (Vec::new(), Vec::new());
    for line in src.lines() {
        let line = line?;
        let mut fields = line.split('\t');
        let (Some(a), Some(b), Some(pause), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err("expected two hex streams and a final wait in ticks".into());
        };
        let pause = pause.parse::<u32>()?;
        let (left, right) = (vocab.encode(&from_hex(a)?)?, vocab.encode(&from_hex(b)?)?);
        if left.is_empty() || left.len() != right.len() {
            return Err("streams must have equal, positive token counts".into());
        }
        for (i, tokens) in [left, right].into_iter().enumerate() {
            lane.reset_sequence()?;
            for token in tokens {
                for _ in 0..period {
                    lane.tick(Some(token))?;
                }
            }
            for _ in 0..pause {
                lane.tick(None)?;
            }
            let graph = lane.execution();
            if i == 0 {
                cells.clear();
                cells.extend_from_slice(graph.outputs());
                traces.clear();
                traces.extend_from_slice(graph.synaptic_trace());
            } else {
                if cells.len() != groups.len()
                    || graph.outputs().len() != cells.len()
                    || traces.len() != graph.synaptic_trace().len()
                {
                    return Err("state dimensions changed on a frozen graph".into());
                }
                let mut rms = [Distance::default(); 4];
                for ((&kind, &x), &y) in groups.iter().zip(&cells).zip(graph.outputs()) {
                    rms[kind].add(x, y)?;
                }
                for (&x, &y) in traces.iter().zip(graph.synaptic_trace()) {
                    rms[3].add(x, y)?;
                }
                write!(out, "{}", lane.ticks())?;
                for d in rms {
                    write!(out, "\t{}\t{}", d.count, d.rms())?;
                }
                writeln!(out)?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_are_symmetric_and_each_pair_restarts() -> TokenResult<()> {
        let vocab = Tokenizer::from_text("ABCDEF12");
        let m = nerva_token::NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?;
        let mut out = vec![];
        compare(
            &vocab,
            &mut f,
            rule()?,
            &b"4142\t4241\t1\n4142\t4142\t1\n4241\t4142\t1\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|s| {
                s.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], rows[2]);
        assert_eq!(rows[0][0], 9.);
        assert_eq!([rows[0][1], rows[0][3], rows[0][5]], [8., 48., 8.]);
        assert!(rows[0][4] > 0.);
        for n in [2, 4, 6, 8] {
            assert_eq!(rows[1][n], 0.);
        }
        for bad in [
            "\t\t1",
            "41\t4142\t1",
            "41\t42",
            "41\t42\t-1",
            "41\t42\t0\t0",
        ] {
            assert!(compare(&vocab, &mut f, rule()?, bad.as_bytes(), io::sink()).is_err());
        }
        Ok(())
    }

    #[test]
    fn scale_is_per_component() -> TokenResult<()> {
        let mut d = Distance::default();
        d.add(3., 0.)?;
        d.add(1., 5.)?;
        assert_eq!(d.rms(), (25f64 / 2.).sqrt());
        assert!(d.add(f32::NAN, 0.).is_err());
        Ok(())
    }
}
