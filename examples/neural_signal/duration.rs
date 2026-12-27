//! Phase and evaluation times for the fixed training-text comparison.
use super::{Corpus, TokenResult, prose};
use std::path::Path;

pub const MEASUREMENTS: [usize; 7] = [256, 512, 1024, 1536, 2048, 3072, 4096];

#[derive(Clone, Copy)]
pub struct Schedule {
    pub development: usize,
    pub total: usize,
}

impl Schedule {
    pub const ORIGINAL: Self = Self {
        development: 256,
        total: 1024,
    };

    pub fn new(phase: usize, total: usize) -> TokenResult<Self> {
        if !matches!(phase, 256 | 1024)
            || !MEASUREMENTS.contains(&total)
            || total < 1024
            || total <= 2 * phase
        {
            return Err("unsupported duration or missing fine-tuning phase".into());
        }
        Ok(Self {
            development: phase,
            total,
        })
    }

    pub fn transition(self, n: usize) -> bool {
        n == self.development || n == 2 * self.development
    }
}

pub fn books(dir: &Path, test: bool) -> TokenResult<Corpus> {
    let mut corpus = prose::with_counts(dir, 2048, 256, if test { 1856 } else { 0 })?;
    if test {
        corpus.test.drain(..1344);
    }
    Ok(corpus)
}

#[test]
fn required_transitions_before_final_measurement() {
    for d in [256, 1024] {
        for n in MEASUREMENTS {
            let config = Schedule::new(d, n);
            if n < 1024 || n <= 2 * d {
                assert!(config.is_err());
            } else {
                let schedule = config.unwrap();
                let transitions: Vec<_> = MEASUREMENTS
                    .into_iter()
                    .filter(|&t| t < n && schedule.transition(t))
                    .collect();
                assert_eq!(transitions, [d, d * 2]);
            }
        }
    }
    assert!(Schedule::new(768, 4096).is_err());
    assert!(Schedule::new(usize::MAX, usize::MAX).is_err());
}

#[test]
#[ignore = "requires NERVA_PROSE_DIR with the three pinned source books"]
fn validation_expands_without_changing_training_or_seen_blocks() -> TokenResult<()> {
    let path = std::env::var("NERVA_PROSE_DIR")?;
    let old = prose::with_counts(path.as_ref(), 2048, 64, 1344)?;
    let selection = books(path.as_ref(), false)?;
    assert_eq!(old.train, selection.train);
    assert_eq!(old.validation, selection.validation[..64]);
    assert!(selection.test.is_empty());
    let check = books(path.as_ref(), true)?;
    assert_eq!(selection.validation, check.validation);
    assert_eq!(selection.train, check.train);
    assert_eq!(check.test.len(), 512);
    assert!(check.test.iter().all(|block| !old.test.contains(block)));
    Ok(())
}
