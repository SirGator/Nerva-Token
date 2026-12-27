//! Exchange only the edge traces before a common query on paired trajectories.
use super::{File, Path, Split, TokenResult, data, scenes, trace};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenSession};
use std::io::BufReader;

fn logits(
    sessions: &mut [NeuralTokenSession<'_>; 2],
    rows: [&[usize]; 2],
    exchange: bool,
    start: usize,
    at: usize,
) -> TokenResult<[Vec<f32>; 2]> {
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
            let [aa, bb] = logits(&mut sessions, [x, y], false, at - 3, at)?;
            let [ab, ba] = logits(&mut sessions, [x, y], true, at - 3, at)?;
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

/// Only the animal whose verb comes second may differ. The other animal,
/// first queried location and all preceding answer tokens are identical.
fn contrasts(rows: &[Vec<usize>]) -> Vec<(usize, usize, usize)> {
    let mut matched = vec![false; rows.len()];
    let mut pairs = Vec::new();
    for (i, x) in rows.iter().enumerate() {
        let [first, second] = super::super::verb_indices(x.len());
        let index = if x[2] == x[first - 2] { 11 } else { 5 };
        let mut partners = rows.iter().enumerate().filter(|(_, y)| {
            x[index] != y[index]
                && x[second] != y[second]
                && x[..index] == y[..index]
                && x[index + 1..second] == y[index + 1..second]
        });
        let (j, _) = partners.next().expect("unmatched assignment");
        assert!(partners.next().is_none());
        if i < j {
            assert!(!matched[i] && !matched[j]);
            matched[i] = true;
            matched[j] = true;
            pairs.push((i, j, index + 1));
        }
    }
    assert!(matched.iter().all(|&x| x));
    pairs
}

pub(super) fn second(path: &Path) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(path)?))?;
    if vocab != data::vocabulary() {
        return Err("unexpected assignment vocabulary".into());
    }
    let rows = scenes(&vocab, 12, Split::Validation, None);
    let at = super::super::verb_indices(rows[0].len())[1];
    assert_eq!((at, rows.len()), (22, 96));
    let mut a = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut b = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut c = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut d = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let rule = trace()?;
    let off = super::ActivityTrace { scale: 0., ..rule };
    let mut sessions = [a.session(rule)?, b.session(rule)?];
    let mut silent = [c.session(off)?, d.session(off)?];
    let top = |z: &[f32]| (0..z.len()).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap();
    println!(
        "i\tj\tword\tafter\tfirst\tother\taa\tab\tba\tbb\toff_a\toff_b\td_aa\td_ab\td_ba\td_bb"
    );
    for (i, j, word) in contrasts(&rows) {
        let pair = [rows[i].as_slice(), rows[j].as_slice()];
        let (first, other) = (pair[0][at], pair[1][at]);
        let [aa, bb] = logits(&mut sessions, pair, false, at, at)?;
        let [off_a, off_b] = logits(&mut silent, pair, false, at, at)?;
        for after in [word, 13, 16, 17, 19, 21, 22] {
            let [ab, ba] = logits(&mut sessions, pair, true, after, at)?;
            if after == at {
                assert_eq!((&aa, &bb), (&ab, &ba));
            }
            print!(
                "{i}\t{j}\t{word}\t{after}\t{}\t{}",
                vocab[first], vocab[other]
            );
            for z in [&aa, &ab, &ba, &bb, &off_a, &off_b] {
                print!("\t{}", vocab[top(z)]);
            }
            for z in [&aa, &ab, &ba, &bb] {
                print!("\t{}", f64::from(z[first]) - f64::from(z[other]));
            }
            println!();
        }
    }
    Ok(())
}

#[test]
fn second_answers_are_paired_by_changing_just_the_relevant_animal() {
    let v = data::vocabulary();
    let rows = scenes(&v, 12, Split::Validation, None);
    let controls = contrasts(&rows);
    assert_eq!(controls.len(), 48);
    assert_eq!(controls.iter().filter(|x| x.2 == 6).count(), 24);
    for (a, b, word) in controls {
        let differences = (0..26)
            .filter(|&i| rows[a][i] != rows[b][i])
            .collect::<Vec<_>>();
        assert_eq!(differences, [word - 1, 22]);
        assert_eq!(rows[a][word - 4], rows[a][20]);
        assert_eq!(rows[b][word - 4], rows[b][20]);
    }
}
