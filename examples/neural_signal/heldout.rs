//! Additional targets for a one-time comparison across training volumes.
use super::{ANIMAL, Corpus, VOCAB, corpus, prose};
use nerva_token::{SplitMix64, TokenResult};
use std::collections::BTreeSet;
use std::path::Path;

pub fn stories(volume: usize) -> Corpus {
    let mut data = corpus::build(2048, 64, 4096);
    let known: BTreeSet<_> = data
        .train
        .iter()
        .chain(&data.validation)
        .chain(&data.test[..320])
        .map(|r| &r[..=ANIMAL])
        .collect();
    let mut candidates: Vec<_> = data.test[320..]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|pair| pair.iter().all(|r| !known.contains(&r[..=ANIMAL])))
        .collect();
    // Only the input prefix and animal counts enter this selection. Keep the
    // original counterfactual pair, including its middle sentence and ending.
    let mut rng = SplitMix64::new(13600);
    let mut selected = Vec::new();
    for _ in 0..1024 {
        let mut counts = [0; VOCAB];
        let mut seen = BTreeSet::new();
        selected.clear();
        for i in (1..candidates.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            candidates.swap(i, j);
        }
        for pair in &candidates {
            if pair
                .iter()
                .any(|r| counts[r[ANIMAL]] >= 16 || seen.contains(&r[..=ANIMAL]))
            {
                continue;
            }
            for row in pair.iter() {
                counts[row[ANIMAL]] += 1;
                seen.insert(&row[..=ANIMAL]);
                selected.push(row.clone());
            }
        }
        if selected.len() == 128 {
            break;
        }
    }
    assert_eq!(selected.len(), 128);
    data.train.truncate(volume);
    data.test = selected;
    data
}

pub fn books(dir: &Path, volume: usize) -> TokenResult<Corpus> {
    let mut data = prose::with_counts(dir, volume, 64, 320)?;
    data.test.drain(..64);
    Ok(data)
}

#[test]
fn fresh_story_prompts_are_balanced_distinct_and_held_out_for_every_volume() {
    let data = stories(2048);
    let old = corpus::build(2048, 64, 320);
    let mut seen: BTreeSet<_> = old
        .train
        .iter()
        .chain(&old.validation)
        .chain(&old.test)
        .map(|row| &row[..=ANIMAL])
        .collect();
    let mut counts = [0; VOCAB];
    for pair in data.test.chunks_exact(2) {
        for row in pair {
            assert!(seen.insert(&row[..=ANIMAL]));
            counts[row[ANIMAL]] += 1;
        }
        assert_eq!(
            (0..super::LEN)
                .filter(|&j| pair[0][j] != pair[1][j])
                .collect::<Vec<_>>(),
            [ANIMAL, super::VERB]
        );
    }
    assert_eq!(counts.iter().filter(|&&c| c == 16).count(), 8);
    for n in [256, 1024] {
        let other = stories(n);
        assert_eq!(other.train, data.train[..n]);
        assert_eq!(other.test, data.test);
        assert_eq!(other.validation, data.validation);
    }
}
