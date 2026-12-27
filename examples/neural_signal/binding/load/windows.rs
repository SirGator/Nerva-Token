//! Timed ablation on frozen validation histories. Each bit allows the normal
//! local release rule to update traces. All histories still read them.
use super::super::EOS;
use super::{File, Path, Split, TokenResult, data, scenes, trace, words};
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference, NeuralTokenSession};
use std::io::BufReader;

fn step(session: &mut NeuralTokenSession<'_>, token: usize, active: bool) -> TokenResult<()> {
    if active {
        session.advance_token(token)
    } else {
        session.advance_without_trace_writes(token)
    }
}

fn first(logits: &[f32]) -> usize {
    assert!(logits.iter().all(|x| x.is_finite()));
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

pub(super) fn run(path: &Path) -> TokenResult<()> {
    let (checkpoint, vocab) =
        NeuralTokenCheckpoint::read_with_vocabulary(BufReader::new(File::open(path)?))?;
    if vocab != data::vocabulary() {
        return Err("unexpected assignment vocabulary".into());
    }
    let mut graph = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut session = graph.session(trace()?)?;
    let rows = scenes(&vocab, 12, Split::Validation, None);
    assert_eq!(rows.len(), 96);
    println!("mask\trow\tcorrect_logit\tother_logit\tcontinuation");
    for (i, row) in rows.iter().enumerate() {
        let at = super::super::verb_indices(row.len())[0];
        assert_eq!((at, row.len()), (16, 26));
        for prefix in 0..8 {
            let mut observed = None;
            for mask in [prefix, prefix | 8] {
                session.reset_sequence()?;
                for (bit, part) in [(1, &row[..7]), (2, &row[7..13]), (4, &row[13..at])] {
                    for &id in part {
                        step(&mut session, id, mask & bit != 0)?;
                    }
                }
                assert_eq!(session.ticks(), 48);
                let logits = session.observe()?.logits;
                if let Some(ref previous) = observed {
                    assert_eq!(&logits, previous);
                }
                let mut out = Vec::new();
                for _ in at..row.len() {
                    let id = first(&session.observe()?.logits);
                    step(&mut session, id, mask & 8 != 0)?;
                    out.push(id);
                    if id == EOS {
                        break;
                    }
                }
                assert_eq!(session.ticks(), 3 * (at + out.len()) as u64);
                println!(
                    "{mask}\t{i}\t{}\t{}\t{}",
                    logits[row[at]],
                    logits[rows[i ^ 2][at]],
                    words::text(&vocab, &out)
                );
                observed = Some(logits);
            }
        }
    }
    Ok(())
}
