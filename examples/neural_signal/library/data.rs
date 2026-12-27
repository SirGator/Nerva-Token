//! Multi-book split and presentation order. All conditions address a single
//! table, so the shuffles cannot change the contents of the sampled blocks.
use super::super::{LEN, prose};
use nerva_token::{SplitMix64, TokenResult, Tokenizer};
use std::collections::BTreeSet;
use std::path::Path;

pub const TRAIN: [u32; 8] = [11, 16, 1342, 1661, 514, 74, 84, 2600];
pub const VALID: [u32; 3] = [12, 45, 36];
pub const TEST: [u32; 4] = [46, 76, 345, 98];
pub const PASSES_TEST: [u32; 4] = [174, 2701, 1400, 1184];
const PER_BOOK: usize = 2048;
pub const ROWS: usize = TRAIN.len() * PER_BOOK;
const SHORT: usize = PER_BOOK / TRAIN.len();

type Rows = Vec<Vec<usize>>;
pub type Books = Vec<(u32, Rows)>;

pub struct Library {
    pub tokenizer: Tokenizer,
    pub train: Rows,
    pub valid: Books,
    pub test: Books,
}

impl Library {
    pub fn load(dir: &Path, test: bool) -> TokenResult<Self> {
        Self::with_held_books(dir, if test { &TEST } else { &[] })
    }

    pub fn with_held_books(dir: &Path, books: &[u32]) -> TokenResult<Self> {
        let (first, tokenizer) = prose::training_source(dir)?;
        let mut seen = BTreeSet::new();
        let mut read = |id, count, training| -> TokenResult<Rows> {
            let text = if id == TRAIN[0] {
                first.clone()
            } else {
                prose::source(dir, id)?
            };
            // Encode enough of the same normalized source to obtain the
            // requested prefix. Allow for merges across the slicing boundary.
            let ids = tokenizer.encode(&text)?;
            let mut rows = Vec::with_capacity(count);
            for row in ids.chunks_exact(LEN) {
                if !seen.insert(tokenizer.decode(row)?) {
                    if training {
                        continue;
                    }
                    return Err(format!("duplicate evaluation block in pg{id}").into());
                }
                rows.push(row.to_vec());
                if rows.len() == count {
                    return Ok(rows);
                }
            }
            Err(format!("insufficient distinct blocks in pg{id}").into())
        };
        let mut train = Vec::with_capacity(ROWS);
        for id in TRAIN {
            train.extend(read(id, PER_BOOK, true)?);
        }
        let prefix: Vec<_> = train[..SHORT].iter().flatten().copied().collect();
        if !tokenizer.decode(&prefix)?.starts_with(&first[..prose::FIT]) {
            return Err("training-only tokenizer prefix missing from a strategy".into());
        }
        let mut valid = vec![];
        for id in VALID {
            valid.push((id, read(id, 256, false)?));
        }
        let mut held = vec![];
        for &id in books {
            held.push((id, read(id, 512, false)?));
        }
        Ok(Self {
            tokenizer,
            train,
            valid,
            test: held,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arm {
    Single,
    Diverse,
    Full,
    Interleaved,
    Blocked,
}

impl Arm {
    pub fn parse(name: &str) -> TokenResult<Self> {
        Ok(match name {
            "single" => Self::Single,
            "diverse" => Self::Diverse,
            "full" => Self::Full,
            "interleaved" => Self::Interleaved,
            "blocked" => Self::Blocked,
            _ => return Err("unknown library strategy".into()),
        })
    }

    pub fn unique(self) -> Vec<usize> {
        match self {
            Self::Single => (0..PER_BOOK).collect(),
            Self::Diverse => (0..ROWS).filter(|i| i % PER_BOOK < SHORT).collect(),
            _ => (0..ROWS).collect(),
        }
    }

    pub fn order(self) -> Vec<usize> {
        self.order_with_seed(94100)
    }

    pub fn order_with_seed(self, seed: u64) -> Vec<usize> {
        let mut rng = SplitMix64::new(seed);
        let mut shuffle = |v: &mut [usize]| {
            for i in (1..v.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
        };
        let mut ids = self.unique();
        if matches!(self, Self::Blocked | Self::Interleaved) {
            for book in ids.chunks_exact_mut(PER_BOOK) {
                shuffle(book);
            }
            if self == Self::Blocked {
                return ids;
            }
            let mut out = Vec::with_capacity(ROWS);
            for at in 0..PER_BOOK {
                let mut group =
                    std::array::from_fn::<_, { TRAIN.len() }, _>(|j| ids[j * PER_BOOK + at]);
                shuffle(&mut group);
                out.extend(group);
            }
            return out;
        }
        let mut out = Vec::with_capacity(ROWS);
        for _ in 0..ROWS / ids.len() {
            shuffle(&mut ids);
            out.extend_from_slice(&ids);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arms_keep_budget_and_local_shuffle() {
        for arm in [
            Arm::Single,
            Arm::Diverse,
            Arm::Full,
            Arm::Interleaved,
            Arm::Blocked,
        ] {
            let unique = arm.unique();
            let order = arm.order();
            assert_eq!(order.len(), ROWS);
            assert_eq!(arm.order(), order);
            let mut counts = vec![0; ROWS];
            for index in order {
                counts[index] += 1;
            }
            for &i in &unique {
                assert_eq!(counts[i], ROWS / unique.len());
            }
            assert_eq!(counts.iter().filter(|&&c| c > 0).count(), unique.len());
        }
        let alternating = Arm::Interleaved.order();
        for group in alternating.chunks_exact(TRAIN.len()) {
            assert_eq!(
                group
                    .iter()
                    .map(|i| i / PER_BOOK)
                    .collect::<BTreeSet<_>>()
                    .len(),
                TRAIN.len()
            );
        }
        for (i, section) in Arm::Blocked.order().chunks_exact(PER_BOOK).enumerate() {
            assert!(
                alternating
                    .iter()
                    .filter(|&&x| x / PER_BOOK == i)
                    .eq(section)
            );
        }
    }

    #[test]
    fn repeated_passes_change_the_permutation_but_keep_the_entire_pool() {
        let arm = Arm::Interleaved;
        assert_eq!(arm.order_with_seed(94100), arm.order());
        let pool = arm.unique();
        for epoch in 1..12 {
            let mut ids = arm.order_with_seed(94100 + epoch);
            assert_ne!(ids, arm.order_with_seed(94099 + epoch));
            for group in ids.chunks_exact(TRAIN.len()) {
                let sources = group.iter().map(|i| i / PER_BOOK).collect::<BTreeSet<_>>();
                assert_eq!(sources.len(), TRAIN.len());
            }
            ids.sort_unstable();
            assert_eq!(ids, pool);
        }
    }

    #[test]
    #[ignore = "requires the local Gutenberg training and validation sources"]
    fn library_prefixes_equal_the_original_trial() -> TokenResult<()> {
        let path = std::env::var("NERVA_LIBRARY_DIR")?;
        let dir = Path::new(&path);
        let library = Library::load(dir, false)?;
        let old = prose::with_counts(dir, 2048, 256, 0)?;
        assert_eq!(&library.train[..2048], old.train);
        assert_eq!(library.valid[0].1, old.validation);
        assert_eq!(library.train.len(), ROWS);
        assert!(library.test.is_empty());
        Ok(())
    }
}
