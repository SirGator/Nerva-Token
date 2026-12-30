//! Training-only example schedules. A range selects complete independent
//! sequences before the existing shuffling and length bucketing step.
use super::*;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub(super) struct Lessons {
    len: usize,
    full_batches: usize,
    schedule: Vec<Vec<Range<usize>>>,
    ends: Vec<usize>,
    pub steps: usize,
}

impl Lessons {
    pub fn new(path: Option<&Path>, len: usize, recipe: Recipe) -> TokenResult<Self> {
        let file = path.map(File::open).transpose()?;
        Self::parse(file.map(BufReader::new), len, recipe.batch, recipe.epochs)
    }

    fn parse(
        reader: Option<impl BufRead>,
        len: usize,
        batch: usize,
        epochs: usize,
    ) -> TokenResult<Self> {
        if len == 0 || batch == 0 || epochs == 0 {
            return Err("training requires examples, a batch size and epochs".into());
        }
        let full_batches = len.div_ceil(batch);
        let mut schedule = Vec::new();
        let mut ends = Vec::new();
        let mut steps = 0usize;
        if let Some(reader) = reader {
            let mut used = vec![false; len];
            for line in reader.lines() {
                let mut epoch = Vec::new();
                let mut count = 0usize;
                for pair in line?.split_whitespace() {
                    let (a, b) = pair
                        .split_once("..")
                        .ok_or("expected zero-based START..END ranges")?;
                    let span = a.parse::<usize>()?..b.parse::<usize>()?;
                    if span.is_empty() || span.end > len {
                        return Err("empty or out-of-range lesson".into());
                    }
                    used[span.clone()].fill(true);
                    count = count
                        .checked_add(span.len())
                        .ok_or("too many lesson examples")?;
                    epoch.push(span);
                }
                if count == 0 || schedule.len() >= epochs {
                    return Err("expected one nonempty lesson per epoch".into());
                }
                steps = steps
                    .checked_add(count.div_ceil(batch))
                    .ok_or("too many updates")?;
                ends.push(steps);
                schedule.push(epoch);
            }
            if schedule.len() != epochs || !used.into_iter().all(|v| v) {
                return Err("lesson plan must cover every training pair and epoch".into());
            }
        } else {
            steps = full_batches.checked_mul(epochs).ok_or("too many updates")?;
        }
        Ok(Self {
            len,
            full_batches,
            schedule,
            ends,
            steps,
        })
    }

    /// Every range begins and ends between pairs, even when whole
    /// blocks are reordered or repeated in a later lesson.
    pub fn preserves_pairs(&self) -> bool {
        self.len.is_multiple_of(2)
            && self
                .schedule
                .iter()
                .flatten()
                .all(|span| span.start.is_multiple_of(2) && span.end.is_multiple_of(2))
    }

    /// A lesson can concatenate several ranges. Only the resulting
    /// order and total count determine the boundaries between groups.
    pub fn complete_turns(&self, count: usize) -> bool {
        if self.schedule.is_empty() {
            self.len.is_multiple_of(count)
        } else {
            self.schedule.iter().all(|epoch| {
                epoch
                    .iter()
                    .map(Range::len)
                    .sum::<usize>()
                    .is_multiple_of(count)
            })
        }
    }

    pub fn epoch_len(&self, epoch: usize) -> usize {
        if self.schedule.is_empty() {
            self.len
        } else {
            self.schedule[epoch - 1].iter().map(Range::len).sum()
        }
    }

    pub fn steps_at(&self, epoch: usize) -> usize {
        if self.schedule.is_empty() {
            self.full_batches * epoch
        } else if epoch == 0 {
            0
        } else {
            self.ends[epoch - 1]
        }
    }

    pub fn indices(&self, epoch: usize) -> TokenResult<Vec<usize>> {
        if self.schedule.is_empty() {
            return Ok((0..self.len).collect());
        }
        let mut ids = Vec::new();
        for r in &self.schedule[epoch - 1] {
            ids.try_reserve(r.len())?;
            ids.extend(r.clone());
        }
        Ok(ids)
    }

    pub fn bind(&self, inputs: [u8; 32]) -> [u8; 32] {
        if self.schedule.is_empty() {
            return inputs;
        }
        let mut sha = Sha256::new();
        sha.update(b"dialogue-lessons-v1");
        sha.update(inputs);
        for epoch in &self.schedule {
            sha.update((epoch.len() as u64).to_le_bytes());
            for span in epoch {
                sha.update((span.start as u64).to_le_bytes());
                sha.update((span.end as u64).to_le_bytes());
            }
        }
        sha.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn varying_epoch_sizes_keep_their_own_final_batch() -> TokenResult<()> {
        let plan = Lessons::parse(Some("0..1 0..1\n1..5 4..5\n0..5\n".as_bytes()), 5, 2, 3)?;
        assert_eq!([1, 2, 3].map(|i| plan.epoch_len(i)), [2, 5, 5]);
        assert_eq!(plan.indices(1)?, [0, 0]);
        assert_eq!(plan.indices(2)?, [1, 2, 3, 4, 4]);
        assert_eq!(plan.indices(3)?, [0, 1, 2, 3, 4]);
        assert_eq!(
            (0..4).map(|k| plan.steps_at(k)).collect::<Vec<_>>(),
            [0, 1, 4, 7]
        );
        assert_eq!(plan.steps, 7);
        let old = Lessons::parse(None::<&[u8]>, 5, 2, 3)?;
        assert_eq!((old.steps, old.steps_at(2)), (9, 6));
        assert_eq!(old.bind([1; 32]), [1; 32]);
        assert_ne!(plan.bind([1; 32]), old.bind([1; 32]));
        Ok(())
    }

    #[test]
    fn missing_data_and_invalid_ranges_fail_before_training() {
        for s in [
            "0..5",
            "0..5\n\n",
            "1..4\n1..4",
            "0..5\n0..6",
            "0..5\n1..1",
            "0..5\n3..2",
            "0..5\n0..5\n1..2",
            "0..5\n1",
            "0..5\n4..",
            "0..5\n-1..1",
        ] {
            assert!(
                Lessons::parse(Some(s.as_bytes()), 5, 2, 2).is_err(),
                "{s:?}"
            );
        }
        assert!(Lessons::parse(None::<&[u8]>, 2, 1, usize::MAX).is_err());
    }
}
