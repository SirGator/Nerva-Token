//! H94. Original German word sequences, disjoint by opening and intervening sentence.
use nerva_token::SplitMix64;
use std::collections::BTreeSet;

pub const BOS: usize = 0;
pub const EOS: usize = 1;
pub const LEN: usize = 23;

const NAMES: [&str; 8] = ["Anna", "Emil", "Mia", "Ben", "Ida", "Jan", "Lena", "Leon"];
const OPEN: [&str; 8] = [
    "Heute besucht NAME den Hof .",
    "Morgens betritt NAME den Tierpark .",
    "Neugierig schaut NAME nach draußen .",
    "Am Waldrand steht NAME allein .",
    "NAME läuft durch den Garten .",
    "NAME sitzt auf der Mauer .",
    "Am Gatter wartet NAME geduldig .",
    "Leise öffnet NAME das Tor .",
];
const CUE: [&str; 4] = [
    "Dort wartet ein TIER .",
    "Hier lauscht ein TIER .",
    "Daneben steht ein TIER .",
    "Draußen ruht ein TIER .",
];
pub(crate) const MIDDLE: [&str; 16] = [
    "Auf dem Weg raschelt Laub .",
    "Über dem Tal liegt Nebel .",
    "Die Sonne scheint durch Wolken .",
    "Ein Blatt fällt ins Gras .",
    "Der Wind bewegt die Zweige .",
    "Hinter dem Tor glänzt Wasser .",
    "Auf einmal wird es still .",
    "Es riecht nach frischem Heu .",
    "Nur die Blätter rascheln leise .",
    "Der Himmel färbt sich rot .",
    "Eine Glocke läutet am Hang .",
    "In der Ferne rollt Donner .",
    "Wie ruhig es hier ist !",
    "Langsam zieht ein Gewitter auf .",
    "Ein Zweig knackt im Gebüsch .",
    "Von draußen dringt Musik herein .",
];
pub(crate) const LAST: [&str; 4] = ["Plötzlich", "Jetzt", "Dann", "Sofort"];
const ANIMALS: [(&str, &str); 8] = [
    ("Hund", "bellt"),
    ("Kater", "miaut"),
    ("Hahn", "kräht"),
    ("Frosch", "quakt"),
    ("Rabe", "krächzt"),
    ("Spatz", "tschilpt"),
    ("Wolf", "heult"),
    ("Esel", "schreit"),
];

pub struct Corpus {
    pub vocab: Vec<String>,
    pub train: Vec<Vec<usize>>,
    pub validation: Vec<Vec<usize>>,
    pub test: Vec<Vec<usize>>,
}

fn shuffle<T>(rng: &mut SplitMix64, items: &mut [T]) {
    for k in (1..items.len()).rev() {
        let i = (rng.next_u64() % (k as u64 + 1)) as usize;
        items.swap(i, k);
    }
}

fn vocabulary() -> Vec<String> {
    let words: BTreeSet<_> = OPEN
        .into_iter()
        .chain(CUE)
        .chain(MIDDLE)
        .flat_map(str::split_whitespace)
        .filter(|&w| w != "NAME" && w != "TIER")
        .chain(NAMES)
        .chain(LAST)
        .chain(["er"])
        .chain(ANIMALS.into_iter().flat_map(|(a, v)| [a, v]))
        .collect();
    ["<s>", "</s>"]
        .into_iter()
        .chain(words)
        .map(String::from)
        .collect()
}

fn split(vocab: &[String], part: usize, count: usize) -> Vec<Vec<usize>> {
    let mut rng = SplitMix64::new(9400 + part as u64);
    let mut frames = Vec::new();
    for (i, start) in OPEN.iter().enumerate() {
        for (j, name) in NAMES.iter().enumerate() {
            for (k, middle) in MIDDLE.iter().enumerate() {
                let owner = (i + 3 * j + k) % 8;
                // All cues, endings and animals for this combination stay together.
                if owner.min(2) != part {
                    continue;
                }
                for cue in CUE {
                    for last in LAST {
                        frames.push((start, name, cue, middle, last));
                    }
                }
            }
        }
    }
    assert!(
        count <= 2 * frames.len(),
        "requested more than two variants per frame"
    );
    shuffle(&mut rng, &mut frames);
    let mut rows = Vec::with_capacity(count);
    let mut animals = ANIMALS;
    for (frame, (start, name, cue, middle, last)) in frames.into_iter().enumerate() {
        if frame % 4 == 0 {
            shuffle(&mut rng, &mut animals);
        }
        let offset = 2 * (frame % 4);
        for &(animal, verb) in &animals[offset..offset + 2] {
            if rows.len() == count {
                return rows;
            }
            let mut ids = vec![BOS];
            for w in start
                .split_whitespace()
                .chain(cue.split_whitespace())
                .chain(middle.split_whitespace())
                .chain([last, verb, "er", "."])
            {
                let word = match w {
                    "NAME" => *name,
                    "TIER" => animal,
                    other => other,
                };
                ids.push(
                    2 + vocab[2..]
                        .binary_search_by(|s| s.as_str().cmp(word))
                        .unwrap(),
                );
            }
            ids.push(EOS);
            assert_eq!(ids.len(), LEN);
            rows.push(ids);
        }
    }
    rows
}

/// Counts are sequences. Increasing one count preserves its prefix and other splits.
pub fn build(train: usize, validation: usize, test: usize) -> Corpus {
    let vocab = vocabulary();
    Corpus {
        train: split(&vocab, 2, train),
        validation: split(&vocab, 1, validation),
        test: split(&vocab, 0, test),
        vocab,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_hold_out_opening_middle_combinations_and_preserve_prefixes() {
        let c = build(256, 64, 64);
        assert_eq!(c.vocab.len(), 135);
        assert_eq!(
            c.train.iter().flatten().collect::<BTreeSet<_>>().len(),
            c.vocab.len()
        );
        let keys = |data: &[Vec<usize>]| {
            data.iter()
                .map(|r| (r[1..7].to_vec(), r[12..18].to_vec()))
                .collect::<BTreeSet<_>>()
        };
        let (train, validation, test) = (keys(&c.train), keys(&c.validation), keys(&c.test));
        assert!(train.is_disjoint(&validation) && train.is_disjoint(&test));
        assert!(validation.is_disjoint(&test));
        let short = build(127, 11, 5);
        assert_eq!(short.vocab, c.vocab);
        assert_eq!(short.train, c.train[..127]);
        assert_eq!(short.validation, c.validation[..11]);
        assert_eq!(short.test, c.test[..5]);
    }

    #[test]
    fn balanced_pairs_change_only_the_animal_and_the_later_verb() {
        let c = build(256, 64, 64);
        for rows in [&c.train, &c.validation, &c.test] {
            assert_eq!(rows.iter().collect::<BTreeSet<_>>().len(), rows.len());
            for group in rows.chunks_exact(8) {
                let mut animals = BTreeSet::new();
                for r in group {
                    assert_eq!((r.len(), r[0], r[LEN - 1]), (23, BOS, EOS));
                    assert!(
                        r[1..LEN - 1]
                            .iter()
                            .all(|&id| id > EOS && id < c.vocab.len())
                    );
                    assert!(ANIMALS.contains(&(c.vocab[r[10]].as_str(), c.vocab[r[19]].as_str())));
                    animals.insert(r[10]);
                }
                assert_eq!(animals.len(), 8);
                for pair in group.chunks_exact(2) {
                    let changed: Vec<_> = (0..LEN).filter(|&i| pair[0][i] != pair[1][i]).collect();
                    assert_eq!(changed, [10, 19]);
                }
            }
        }
    }
}
