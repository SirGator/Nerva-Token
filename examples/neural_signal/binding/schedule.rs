//! Reorder training rows only. Neither roles nor batch labels enter the graph.
use super::{BATCH, EPOCHS, LEN, Split, SplitMix64, TokenResult, UPDATES, data};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Schedule {
    Random,
    Quartet,
    Crossed,
    Orders,
    Input,
    Query,
    Fixed,
    Short,
}

type Examples = Vec<Vec<usize>>;
type Batch = [usize; BATCH];

pub(super) fn shorten(rows: &mut [Vec<usize>]) {
    for row in rows {
        assert_eq!(row.len(), LEN);
        row.drain(13..19);
    }
}

impl Schedule {
    pub(super) fn parse(value: &str) -> TokenResult<Self> {
        Ok(match value {
            "random" => Self::Random,
            "quartet" => Self::Quartet,
            "crossed" => Self::Crossed,
            "orders" => Self::Orders,
            "input" => Self::Input,
            "query" => Self::Query,
            "fixed" => Self::Fixed,
            "short" => Self::Short,
            _ => return Err("unknown batch order".into()),
        })
    }

    pub(super) fn build(self, vocabulary: &[String]) -> (Examples, Vec<Batch>) {
        let mut rng = SplitMix64::new(14700);
        let mut rows = match self {
            Self::Random | Self::Quartet => data::rows(vocabulary, Split::Train, false),
            _ => data::crossed(vocabulary),
        };
        if self == Self::Short {
            shorten(&mut rows);
        }
        let mut batches = Vec::new();
        for _ in 0..(UPDATES * EPOCHS * BATCH / rows.len()) {
            match self {
                Self::Quartet | Self::Orders => {
                    let mut groups: Vec<_> = (0..rows.len() / 4).collect();
                    data::shuffle(&mut rng, &mut groups);
                    for i in groups {
                        batches.push(std::array::from_fn(|j| {
                            if self == Self::Orders {
                                i / 4 * 16 + i % 4 + j * 4
                            } else {
                                i * 4 + j
                            }
                        }));
                    }
                }
                _ => {
                    // Clear exactly the corresponding order bits, retaining
                    // the very same animal/frame sequence across controls.
                    let mask = match self {
                        Self::Input => 8,
                        Self::Query => 4,
                        Self::Fixed => 12,
                        _ => 0,
                    };
                    let mut all: Vec<_> = (0..rows.len()).map(|i| i & !mask).collect();
                    data::shuffle(&mut rng, &mut all);
                    batches.extend(all.chunks_exact(BATCH).map(|g| Batch::try_from(g).unwrap()));
                }
            }
        }
        assert_eq!(batches.len(), UPDATES * EPOCHS);
        (rows, batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn crossing_changes_only_training_frames_and_preserves_every_marginal() {
        use Schedule::*;
        let v = data::vocabulary();
        let held: BTreeSet<_> = [Split::Validation, Split::Test]
            .into_iter()
            .flat_map(|s| data::rows(&v, s, false))
            .map(|r| (r[5], r[11]))
            .collect();
        let (all, reference) = Crossed.build(&v);
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 6144);
        for (scheme, repeats) in [
            (Random, 4),
            (Quartet, 4),
            (Crossed, 1),
            (Orders, 1),
            (Input, 2),
            (Query, 2),
            (Fixed, 4),
            (Short, 1),
        ] {
            let (rows, batches) = scheme.build(&v);
            let mut visits = BTreeMap::new();
            let mut places = BTreeMap::new();
            for (batch, matched) in batches.iter().zip(&reference) {
                for (&i, &k) in batch.iter().zip(matched) {
                    let row = &rows[i];
                    assert!(!held.contains(&(row[5], row[11])));
                    *visits.entry(row).or_insert(0) += 1;
                    let first = usize::from(v[row[2]] != "Tor");
                    let query = usize::from(v[row[row.len() - 12]] != "Tor");
                    let animal = |s| row[if s == first { 5 } else { 11 }];
                    *places.entry((animal(0), animal(1))).or_insert(0) += 1;
                    if matches!(scheme, Input | Query | Fixed | Short) {
                        assert_eq!(i & !12, k & !12);
                        assert_eq!(
                            first,
                            if matches!(scheme, Input | Fixed) {
                                0
                            } else {
                                k >> 3 & 1
                            }
                        );
                        assert_eq!(
                            query,
                            if matches!(scheme, Query | Fixed) {
                                0
                            } else {
                                k >> 2 & 1
                            }
                        );
                    }
                }
                if scheme == Orders {
                    assert_eq!(*batch, [0, 4, 8, 12].map(|mask| batch[0] ^ mask));
                }
            }
            assert!(visits.values().all(|&x| x == repeats));
            assert_eq!(places.len(), 96);
            assert!(places.values().all(|&x| x == 64));
        }
    }
}
