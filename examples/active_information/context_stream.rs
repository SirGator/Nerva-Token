//! E-41. Stream native four-token prefixes and pre-update NeuralTokenModel
//! predictions. The E-41 adapter reads raw token IDs, never a suffix feature.
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SplitMix64, SynapticWriteGate, TokenResult,
    Tokenizer,
};
use std::collections::BTreeSet;

const WIDTH: usize = 11;
const PAIRS: [([&str; 2], &str); 4] = [
    (["aaabcd", "aaacbd"], "ad"),
    (["ccabcc", "ccbacc"], "cb"),
    (["dabdaa", "dbadaa"], "ac"),
    (["abdcdd", "badcdd"], "bd"),
];

struct Example {
    pair: usize,
    side: usize,
    prefix: Vec<usize>,
    label: usize,
}

fn block(
    tokenizer: &Tokenizer,
    filler: &str,
    reversed: bool,
    hidden: bool,
) -> TokenResult<Vec<Example>> {
    let mut rows = vec![];
    for (pair, (tails, labels)) in PAIRS.iter().enumerate() {
        let ids = tokenizer.encode(labels)?;
        for (side, tail) in tails.iter().enumerate() {
            let prefix = tokenizer.encode(&format!("{filler}{tail}"))?;
            for flip in 0..=usize::from(hidden) {
                rows.push(Example {
                    pair,
                    side,
                    prefix: prefix.clone(),
                    label: ids[side ^ usize::from(reversed) ^ flip],
                });
            }
        }
    }
    Ok(rows)
}

fn next_filler(rng: &mut SplitMix64, used: &mut BTreeSet<String>) -> String {
    loop {
        let text: String = (0..5)
            .map(|_| char::from(b'a' + (rng.next_u64() % 4) as u8))
            .collect();
        if used.insert(text.clone()) {
            return text;
        }
    }
}

fn choice(m: &mut NeuralTokenModel, rule: ActivityTrace, prefix: &[usize]) -> TokenResult<u8> {
    let mut session = m.session(rule)?;
    session.reset_sequence()?;
    for &token in prefix {
        session.advance_token(token)?;
    }
    let logits = session.observe()?.logits;
    assert!(logits.iter().all(|l| l.is_finite()));
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut winners = logits.iter().enumerate().filter(|(_, l)| **l == best);
    let first = winners.next().unwrap().0;
    Ok(if winners.next().is_none() {
        1 << first
    } else {
        0
    })
}

fn main() -> TokenResult<()> {
    let tokenizer = Tokenizer::from_text("abcd");
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut weights = vec![vec![0u32; WIDTH]];
    weights[0][WIDTH - 1] = 1;
    println!("seed\tphase\tblock\tpair\tside\tprefix\tlabel\tdirect");
    for seed in [401, 409, 419] {
        let mut rng = SplitMix64::new(41_000 + seed);
        let mut used = BTreeSet::new();
        let mut model = NeuralTokenModel::from_size(
            128,
            tokenizer.vocab_size(),
            4,
            NeuralTokenConfig {
                seed,
                ..Default::default()
            },
        )?;
        for (name, count, train, reverse) in [
            ("learn", 48, true, false),
            ("test", 32, false, false),
            ("reverse", 48, true, true),
            ("retest", 32, false, true),
            ("hidden", 32, false, true),
        ] {
            for id in 0..count {
                let filler = next_filler(&mut rng, &mut used);
                let mut rows = block(&tokenizer, &filler, reverse, name == "hidden")?;
                for i in (1..rows.len()).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    rows.swap(i, j);
                }
                for row in rows {
                    let mask = choice(&mut model, rule, &row.prefix)?;
                    let raw: String = row
                        .prefix
                        .iter()
                        .map(|&i| char::from(b'0' + i as u8))
                        .collect();
                    println!(
                        "{seed}\t{name}\t{id}\t{}\t{}\t{raw}\t{}\t{mask}",
                        row.pair, row.side, row.label
                    );
                    if train {
                        let mut sequence = row.prefix;
                        sequence.push(row.label);
                        model.train_activity_language_weighted(rule, &[sequence], &weights)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_order_distinguishes_the_paired_prefixes() -> TokenResult<()> {
        let tokenizer = Tokenizer::from_text("abcd");
        let examples = block(&tokenizer, "dcbaa", false, false)?;
        let flipped = block(&tokenizer, "dcbaa", true, false)?;
        let mut counts = [0; 4];
        for (r, s) in examples.iter().zip(flipped) {
            assert_eq!(r.prefix.len(), WIDTH);
            assert_eq!(r.prefix, s.prefix);
            assert_ne!(r.label, s.label);
            counts[r.label] += 1;
        }
        assert_eq!(counts, [2; 4]);
        for pair in examples.chunks_exact(2) {
            let (mut a, mut b) = (pair[0].prefix.clone(), pair[1].prefix.clone());
            assert_eq!(
                a.iter()
                    .rev()
                    .zip(b.iter().rev())
                    .take_while(|(x, y)| x == y)
                    .count(),
                pair[0].pair + 1
            );
            a.sort();
            b.sort();
            assert_eq!(a, b);
        }
        Ok(())
    }
}
