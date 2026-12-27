//! Counterfactual interaction between assignment and query in a frozen graph.
use super::{Split, TokenResult, VERBS, data, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenSession};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Intervention {
    Keep,
    ClearTraces,
    ClearCells,
    ClearBoth,
}

fn response(
    session: &mut NeuralTokenSession<'_>,
    row: &[usize],
    mode: Intervention,
    period: u32,
) -> TokenResult<Vec<f32>> {
    session.reset_sequence()?;
    let (scene, query) = row[..VERBS[0]].split_at(VERBS[0] - 3);
    for &token in scene {
        session.advance_token(token)?;
    }
    if matches!(mode, Intervention::ClearCells | Intervention::ClearBoth) {
        session.reset_activity_keep_trace()?;
    }
    if matches!(mode, Intervention::ClearTraces | Intervention::ClearBoth) {
        session.clear_synaptic_trace()?;
    }
    for &token in query {
        session.advance_token(token)?;
    }
    assert_eq!(session.ticks(), VERBS[0] as u64 * period as u64);
    let z = session.observe()?.logits;
    if z.iter().any(|v| !v.is_finite()) {
        return Err("non-finite intervention response".into());
    }
    Ok(z)
}

fn centered_rms(x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(x.len(), y.len());
    let diff = x.iter().zip(y).map(|(&a, &b)| f64::from(a) - f64::from(b));
    let n = x.len() as f64;
    let mean = diff.clone().sum::<f64>() / n;
    (diff.map(|d| (d - mean).powi(2)).sum::<f64>() / n).sqrt()
}

fn best(z: &[f32]) -> usize {
    z.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

pub fn run(file: &Path) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(file)?))?;
    if vocab != data::vocabulary() {
        return Err("unexpected port order in binding archive".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let period = model.ticks_per_token();
    let mut session = model.session(trace()?)?;
    let valid = data::rows(&vocab, Split::Validation, false);
    use Intervention::*;
    println!(
        "period\tintervention\trow\ta\tb\ty0t\ty0b\ty1t\ty1b\td0t\td0b\td1t\td1b\trms0\trms1\tassign_t\tassign_b"
    );
    for (name, mode) in [
        ("keep", Keep),
        ("clear-traces", ClearTraces),
        ("clear-cells", ClearCells),
        ("clear-both", ClearBoth),
    ] {
        for (i, t) in valid.iter().enumerate().filter(|(i, _)| i & 4 == 0) {
            let b = &valid[i ^ 4];
            assert_eq!(vocab[t[20]], "Tor");
            assert_eq!(vocab[b[20]], "Bach");
            assert_eq!(t[..20], b[..20]);
            let [a, c] = VERBS.map(|at| t[at]);
            assert_eq!([c, a], VERBS.map(|at| b[at]));
            let mut rows = [t.clone(), b.clone(), t.clone(), b.clone()];
            // Change only the two place words. Target tokens never enter
            // the simulation, including on the two modified rows.
            for row in &mut rows[2..] {
                row.swap(2, 8);
            }
            let mut outputs = Vec::new();
            for row in &rows {
                outputs.push(response(&mut session, row, mode, period)?);
            }
            if mode == ClearBoth {
                assert_eq!(outputs[0], outputs[2]);
                assert_eq!(outputs[1], outputs[3]);
            }
            print!("{period}\t{name}\t{i}\t{}\t{}", vocab[a], vocab[c]);
            for z in &outputs {
                print!("\t{}", vocab[best(z)]);
            }
            for z in &outputs {
                print!("\t{}", f64::from(z[a]) - f64::from(z[c]));
            }
            for (j, k) in [(0, 1), (2, 3), (0, 2), (1, 3)] {
                print!("\t{}", centered_rms(&outputs[j], &outputs[k]));
            }
            println!();
        }
    }
    Ok(())
}

#[test]
fn response_is_invariant_to_a_pure_logit_offset() {
    assert_eq!(centered_rms(&[-2., 0., 1.], &[1., 3., 4.]), 0.);
    assert_eq!(centered_rms(&[5., 1.], &[0., 0.]), 2.);
}
