//! Exchange only the edge traces before a common query on paired trajectories.
use super::{File, Path, Split, TokenResult, data, scenes, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenSession};
use std::io::BufReader;

fn logits(
    sessions: &mut [NeuralTokenSession<'_>; 2],
    rows: [&[usize]; 2],
    exchange: bool,
) -> TokenResult<[Vec<f32>; 2]> {
    let at = super::super::verb_indices(rows[0].len())[0];
    let start = at - 3;
    assert_eq!(&rows[0][start..at], &rows[1][start..at]);
    for (model, row) in sessions.iter_mut().zip(rows) {
        model.reset_sequence()?;
        for &token in &row[..start] {
            model.advance_token(token)?;
        }
    }
    let [a, b] = sessions;
    if exchange {
        let before = [a.observe()?, b.observe()?];
        let time = (a.ticks(), b.ticks());
        a.exchange_synaptic_traces(b)?;
        assert_eq!((a.ticks(), b.ticks()), time);
        assert_eq!([a.observe()?, b.observe()?], before);
    }
    for &token in &rows[0][start..at] {
        a.advance_token(token)?;
        b.advance_token(token)?;
    }
    let z = [a.observe()?.logits, b.observe()?.logits];
    if !z.iter().flatten().all(|x| x.is_finite()) {
        return Err("non-finite intervention response".into());
    }
    Ok(z)
}

pub(super) fn run(path: &Path) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(path)?))?;
    if vocab != data::vocabulary() {
        return Err("unexpected assignment vocabulary".into());
    }
    let mut a = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut b = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let rule = trace()?;
    let mut sessions = [a.session(rule)?, b.session(rule)?];
    let rows = scenes(&vocab, 12, Split::Validation, None);
    let at = super::super::verb_indices(rows[0].len())[0];
    assert_eq!((rows.len(), at), (96, 16));
    println!("change\ti\tj\tfirst\tother\taa\tab\tba\tbb\td_aa\td_ab\td_ba\td_bb");
    for (change, mask, positions) in [
        ("animals", 1, &[5, 11][..]),
        ("places", 5, &[2, 8][..]),
        ("order", 4, &[2, 5, 8, 11][..]),
    ] {
        for (i, x) in rows.iter().enumerate() {
            let j = i ^ mask;
            if i > j {
                continue;
            }
            let y = &rows[j];
            let diff = (0..at).filter(|&k| x[k] != y[k]).collect::<Vec<_>>();
            assert_eq!(diff, positions);
            let first = x[at];
            let other = rows[i ^ 2][at];
            assert_ne!(first, other);
            assert_eq!(y[at], if mask == 4 { first } else { other });
            let [aa, bb] = logits(&mut sessions, [x, y], false)?;
            let [ab, ba] = logits(&mut sessions, [x, y], true)?;
            let outputs = [&aa, &ab, &ba, &bb];
            print!("{change}\t{i}\t{j}\t{}\t{}", vocab[first], vocab[other]);
            for z in outputs {
                let top = (0..z.len()).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap();
                print!("\t{}", vocab[top]);
            }
            for z in outputs {
                print!("\t{}", f64::from(z[first]) - f64::from(z[other]));
            }
            println!();
        }
    }
    Ok(())
}
