//! Same text after a single crossover between two real, equally long prefixes.
//! All temporary checkpoints are private to the diagnostic. In particular,
//! subsequent propagation and local writing use unmodified model code.
use super::{
    BufReader, Library, NeuralTokenCheckpoint, NeuralTokenInference, Path, Score, TokenResult,
    VOCAB, probabilities, trace,
};
use nerva_token::NeuralTokenSession;

const AT: [usize; 3] = [12, 17, 22];
const KEEP: [usize; 8] = [0, 1, 2, 3, 4, 6, 9, 11];
const ARMS: [&str; 4] = ["O", "T", "R", "A"];

// For the same suffix and target, which lane to observe, and whether to
// exchange its traces before continuing. XOR means only one component moves.
fn crossing(arm: usize, target: usize) -> (usize, bool) {
    let foreign_state = arm & 2 != 0;
    let foreign_trace = arm & 1 != 0;
    (
        target ^ usize::from(foreign_state),
        foreign_state != foreign_trace,
    )
}

fn check_equal(x: &[f32], y: &[f32]) {
    assert_eq!(x.len(), VOCAB);
    assert!(
        x.iter()
            .map(|z| z.to_bits())
            .eq(y.iter().map(|z| z.to_bits()))
    );
}

type Scores = [[[Score; 4]; KEEP.len()]; AT.len()];

fn pair(
    sessions: &mut [NeuralTokenSession<'_>; 2],
    rows: [&[usize]; 2],
    scores: &mut Scores,
) -> TokenResult<()> {
    // Independent check without branching or exchanging buffers.
    let mut native: [[Vec<f32>; 2]; AT.len()] = Default::default();
    for (d, session) in sessions.iter_mut().enumerate() {
        session.reset_sequence()?;
        for (t, &id) in rows[d][..AT[2]].iter().enumerate() {
            session.advance_token(id)?;
            if let Some(i) = AT.iter().position(|&at| at == t + 1) {
                native[i][d] = session.observe()?.logits;
            }
        }
        session.reset_sequence()?;
    }
    let [a, b] = sessions;
    for cut in 1..=AT[2] {
        a.advance_token(rows[0][cut - 1])?;
        b.advance_token(rows[1][cut - 1])?;
        let mut probes = AT
            .iter()
            .enumerate()
            .filter_map(|(i, &at)| {
                let k = at.checked_sub(cut)?;
                Some((i, KEEP.iter().position(|&n| n == k)?, at))
            })
            .peekable();
        if probes.peek().is_none() {
            continue;
        }
        let (p, q) = (a.point()?, b.point()?);
        for arm in 0..ARMS.len() {
            let (origin, swap) = crossing(arm, 0);
            if swap {
                let before = (a.ticks(), b.ticks());
                a.exchange_synaptic_traces(b)?;
                assert_eq!(before, (a.ticks(), b.ticks()));
            }
            let mut cursor = cut;
            for (i, j, at) in probes.clone() {
                // Both directions use the same physical time. Each lane
                // gets the suffix and the target of its assigned trajectory.
                for t in cursor..at {
                    a.advance_token(rows[origin][t])?;
                    b.advance_token(rows[origin ^ 1][t])?;
                }
                cursor = at;
                let logits = [a.observe()?.logits, b.observe()?.logits];
                for d in 0..2 {
                    let lane = crossing(arm, d).0;
                    let z = &logits[lane];
                    if arm == 0 || cut == at {
                        check_equal(z, &native[i][lane]);
                    }
                    scores[i][j][arm].add(
                        &probabilities(&native[i][d]),
                        &probabilities(z),
                        rows[d][at],
                    );
                }
            }
            a.restore_point(&p)?;
            b.restore_point(&q)?;
        }
    }
    Ok(())
}

pub(in super::super) fn run(dir: &Path, file: &str) -> TokenResult<()> {
    let data = Library::load(dir, false)?;
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(std::fs::File::open(file)?))?;
    if tokenizer != data.tokenizer {
        return Err("unexpected validation tokenizer".into());
    }
    let mut a = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut b = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let mut sessions = [a.session(trace()?)?, b.session(trace()?)?];
    println!("book\tat\tkeep\tarm\tscored\tnll\thits\tchanged\tkl");
    for (book, rows) in &data.valid {
        assert_eq!(rows.len(), 256);
        let mut scores = Scores::default();
        for r in 0..128 {
            pair(&mut sessions, [&rows[r], &rows[r + 128]], &mut scores)?;
        }
        for (at, group) in AT.into_iter().zip(scores) {
            for (keep, data) in KEEP.into_iter().zip(group) {
                for (arm, s) in ARMS.into_iter().zip(data) {
                    assert_eq!(s.n, rows.len());
                    let n = s.n as f64;
                    assert!(s.nll.is_finite() && s.kl.is_finite());
                    println!(
                        "{book}\t{at}\t{keep}\t{arm}\t{}\t{:.10}\t{}\t{}\t{:.10}",
                        s.n,
                        s.nll / n,
                        s.hits,
                        s.changed,
                        s.kl / n
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn each_component_is_intervened_on_in_both_directions() {
    for d in 0..2 {
        let cases = ARMS.map(|name| crossing(ARMS.iter().position(|&s| s == name).unwrap(), d));
        let trajectories = cases.map(|(lane, swap)| (lane, lane ^ usize::from(swap)));
        let other = 1 - d;
        assert_eq!(
            trajectories,
            [(d, d), (d, other), (other, d), (other, other)]
        );
    }
}
