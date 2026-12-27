//! Frequency baselines shared by the direct language trials.
use super::{Corpus, VOCAB};

pub const HEADER: &str = "data\tarm\ttrain_targets\tscored\tnll\thits\ttypes\tmode\tcount";

pub fn histogram(counts: &[usize; VOCAB]) -> String {
    let (id, count) = counts.iter().enumerate().max_by_key(|(_, n)| *n).unwrap();
    let distinct = counts.iter().filter(|&&n| n > 0).count();
    format!("{distinct}\t{id}\t{count}")
}

/// Descriptive frequency controls. Each within-block training target occurs once.
pub fn frequencies(data: &Corpus, label: &str) {
    let mut before = [0usize; VOCAB];
    let mut after = [0usize; VOCAB];
    let mut transitions = vec![[0usize; VOCAB]; VOCAB];
    for row in &data.train {
        for p in row.windows(2) {
            before[p[0]] += 1;
            after[p[1]] += 1;
            transitions[p[0]][p[1]] += 1;
        }
    }
    let n = after.iter().sum::<usize>();
    let unigram = after.map(|c| (c + 1) as f64 / (n + VOCAB) as f64);
    for arm in ["unigram", "bigram"] {
        let mut nll = 0.;
        let mut hits = 0;
        let mut counts = [0usize; VOCAB];
        for row in &data.test {
            for pair in row.windows(2) {
                let x = pair[0];
                let p = |y: usize| {
                    if arm == "unigram" {
                        unigram[y]
                    } else {
                        (transitions[x][y] as f64 + 10. * unigram[y]) / (before[x] as f64 + 10.)
                    }
                };
                let winner = (0..VOCAB).max_by(|&a, &b| p(a).total_cmp(&p(b))).unwrap();
                counts[winner] += 1;
                hits += usize::from(winner == pair[1]);
                nll -= p(pair[1]).ln();
            }
        }
        let scored = counts.iter().sum::<usize>();
        println!(
            "{label}\t{arm}\t{n}\t{scored}\t{:.9}\t{hits}\t{}",
            nll / scored as f64,
            histogram(&counts)
        );
    }
}
