//! Two independent animal/location assignments with a held-out unordered pair.
use super::super::corpus::{BOS, EOS, MIDDLE};
use nerva_token::SplitMix64;
use std::collections::BTreeSet;

const ANIMALS: [(&str, &str); 12] = [
    ("Hund", "bellt"),
    ("Kater", "miaut"),
    ("Hahn", "kräht"),
    ("Frosch", "quakt"),
    ("Rabe", "krächzt"),
    ("Spatz", "tschilpt"),
    ("Wolf", "heult"),
    ("Esel", "schreit"),
    ("Specht", "klopft"),
    ("Löwe", "brüllt"),
    ("Bär", "brummt"),
    ("Uhu", "ruft"),
];
const STANCE: [&str; 4] = ["steht", "wartet", "ruht", "lauscht"];
const PLACES: [&str; 2] = ["Tor", "Bach"];
pub const VERBS: [usize; 2] = [22, 28];
pub const LEN: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

pub(super) fn split(i: usize, j: usize) -> Split {
    match (i.min(j), i.max(j)) {
        (0, 1) | (2, 3) | (4, 5) => Split::Validation,
        (0, 3) | (1, 5) | (2, 4) => Split::Test,
        _ => Split::Train,
    }
}

pub fn shuffle<T>(rng: &mut SplitMix64, items: &mut [T]) {
    for k in (1..items.len()).rev() {
        let j = (rng.next_u64() % (k as u64 + 1)) as usize;
        items.swap(k, j);
    }
}

pub fn vocabulary() -> Vec<String> {
    let words: BTreeSet<_> = MIDDLE
        .into_iter()
        .flat_map(str::split_whitespace)
        .chain(["Am", "ein", ".", "Vom", "her", "es"])
        .chain(PLACES)
        .chain(STANCE)
        .chain(ANIMALS.into_iter().flat_map(|(a, b)| [a, b]))
        .collect();
    ["<s>", "</s>"]
        .into_iter()
        .chain(words)
        .map(str::to_owned)
        .collect()
}

pub(super) fn story(
    vocab: &[String],
    pair: [usize; 2],
    input: usize,
    query: usize,
    middle: usize,
    offset: usize,
) -> Vec<usize> {
    let mut ids = vec![BOS];
    let mut push = |word: &str| {
        ids.push(
            2 + vocab[2..]
                .binary_search_by(|s| s.as_str().cmp(word))
                .unwrap(),
        )
    };
    let verbs = [STANCE[middle % 4], STANCE[(middle / 4 + offset) % 4]];
    for site in [input, 1 - input] {
        for word in [
            "Am",
            PLACES[site],
            verbs[site],
            "ein",
            ANIMALS[pair[site]].0,
            ".",
        ] {
            push(word);
        }
    }
    for word in MIDDLE[middle].split_whitespace() {
        push(word);
    }
    for site in [query, 1 - query] {
        for word in ["Vom", PLACES[site], "her", ANIMALS[pair[site]].1, "es", "."] {
            push(word);
        }
    }
    ids.push(EOS);
    assert_eq!(ids.len(), LEN);
    ids
}

/// Within each 16-row unit, XOR the row index with 1 or 2 to vary a
/// single animal, 4 to reverse the query, 8 to reverse the input order.
pub fn rows(vocab: &[String], part: Split, familiar: bool) -> Vec<Vec<usize>> {
    table(vocab, part, familiar, false)
}

pub fn crossed(vocab: &[String]) -> Vec<Vec<usize>> {
    table(vocab, Split::Train, false, true)
}

fn table(vocab: &[String], part: Split, familiar: bool, all_frames: bool) -> Vec<Vec<usize>> {
    let mut groups = if familiar {
        assert!(part != Split::Train);
        // Same number of distinct pairs and same animal marginals as held out.
        vec![(0, 2), (2, 5), (5, 3), (3, 1), (1, 4), (4, 0)]
    } else {
        (0..6)
            .flat_map(|i| (0..6).map(move |j| (i, j)))
            .filter(|&(i, j)| split(i, j) == part)
            .collect()
    };
    shuffle(&mut SplitMix64::new(14700), &mut groups);
    let mut result = Vec::new();
    for (rank, (a, b)) in groups.into_iter().enumerate() {
        let (first, count, offset) = match part {
            Split::Train if all_frames => (0, 16, 0),
            Split::Train => (4 * (rank % 4), 4, 0),
            Split::Validation => (0, 2, 1),
            Split::Test => (2, 4, 2),
        };
        for middle in first..first + count {
            for code in 0..16 {
                let animals = [2 * a + (code >> 1 & 1), 2 * b + (code & 1)];
                result.push(story(
                    vocab,
                    animals,
                    code >> 3,
                    code >> 2 & 1,
                    middle,
                    offset,
                ));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn pairs(rows: &[Vec<usize>]) -> BTreeSet<(usize, usize)> {
        rows.iter().map(|r| (r[5], r[11])).collect()
    }

    fn frames(rows: &[Vec<usize>]) -> BTreeSet<Vec<usize>> {
        rows.iter()
            .map(|r| {
                let mut k = r[..19].to_vec();
                k[5] = 0;
                k[11] = 0;
                k
            })
            .collect()
    }

    #[test]
    fn disjoint_animal_combinations_unseen_frames_and_matched_marginals() {
        let v = vocabulary();
        let train = rows(&v, Split::Train, false);
        assert_eq!(train.len(), 1536);
        assert_eq!(
            train.iter().flatten().collect::<BTreeSet<_>>().len(),
            v.len()
        );
        let validation = rows(&v, Split::Validation, false);
        let test = rows(&v, Split::Test, false);
        assert_eq!((validation.len(), test.len()), (192, 384));
        assert_eq!(pairs(&train).len(), 96);
        assert!(pairs(&validation).is_disjoint(&pairs(&test)));
        assert!(frames(&validation).is_disjoint(&frames(&test)));
        for (split, held) in [(Split::Validation, validation), (Split::Test, test)] {
            let familiar = rows(&v, split, true);
            assert_eq!(familiar.len(), held.len());
            assert_eq!(frames(&familiar), frames(&held));
            assert!(pairs(&familiar).is_subset(&pairs(&train)));
            assert_eq!(pairs(&held).len(), 24);
            assert!(pairs(&train).is_disjoint(&pairs(&held)));
            assert!(frames(&train).is_disjoint(&frames(&held)));
            for block in [&train, &familiar, &held] {
                assert_eq!(block.iter().collect::<BTreeSet<_>>().len(), block.len());
                for at in [5, 11, 22, 28] {
                    let mut counts = BTreeMap::new();
                    for r in block {
                        *counts.entry(r[at]).or_insert(0) += 1;
                    }
                    assert_eq!(counts.len(), 12);
                    assert!(counts.values().all(|&n| n == block.len() / 12));
                }
            }
        }
    }

    #[test]
    fn each_counterfactual_changes_one_cue_and_only_its_correct_verb() {
        let v = vocabulary();
        for part in [Split::Train, Split::Validation, Split::Test] {
            let set = rows(&v, part, false);
            for (i, r) in set.iter().enumerate() {
                let reversed = &set[i ^ 4];
                assert_eq!(r[..19], reversed[..19]);
                assert_eq!(r[19..25], reversed[25..31]);
                assert_eq!(r[25..31], reversed[19..25]);
                assert_eq!(r[13..], set[i ^ 8][13..]);
                for bit in [1, 2] {
                    let changed: Vec<_> = (0..LEN).filter(|&p| r[p] != set[i ^ bit][p]).collect();
                    assert_eq!(changed.len(), 2);
                    assert!([5, 11].contains(&changed[0]) && VERBS.contains(&changed[1]));
                    assert_eq!(v[r[changed[0] - 3]], v[r[changed[1] - 2]]);
                    assert!(
                        ANIMALS.contains(&(v[r[changed[0]]].as_str(), v[r[changed[1]]].as_str()))
                    );
                }
            }
        }
    }
}
