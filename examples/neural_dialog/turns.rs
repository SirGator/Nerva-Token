//! Pack successive examples into one ordinary trajectory. We never
//! introduce a separator token, a restart, or a target for the next prompt.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Turns {
    pub count: usize,
    pub between: u32,
}

/// One count per optimizer update. A count of one keeps separate examples.
/// Index by the absolute update number, including when resuming mid-cycle.
#[derive(Debug)]
pub(super) struct Cycle {
    pub counts: Vec<usize>,
    pub between: u32,
}

impl Cycle {
    pub fn parse(raw: &str, between: u32) -> TokenResult<Self> {
        let counts = raw
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()?;
        if counts.contains(&0) || counts.iter().all(|&n| n == 1) || between == u32::MAX {
            return Err("expected positive group sizes including at least one multi-turn batch and a valid pause".into());
        }
        Ok(Self { counts, between })
    }

    pub fn at(&self, completed: usize) -> Option<Turns> {
        let count = self.counts[completed % self.counts.len()];
        (count > 1).then_some(Turns {
            count,
            between: self.between,
        })
    }

    pub fn validate(
        &self,
        batch: usize,
        lessons: &lessons::Lessons,
        contrast: bool,
    ) -> TokenResult<()> {
        for &n in &self.counts {
            // A contrast compares two whole adjacent trajectories. Never
            // split the pair at an update or a (possibly shorter) epoch end.
            let block = if contrast {
                n.checked_mul(2)
                    .ok_or("pair of trajectories is too large")?
            } else {
                n
            };
            if !batch.is_multiple_of(block) || !lessons.complete_turns(block) {
                return Err(
                    "batch and lesson lengths must contain whole groups, paired for response contrast"
                        .into(),
                );
            }
        }
        Ok(())
    }
}
impl Turns {
    pub fn join(
        self,
        seq: &mut Vec<Vec<usize>>,
        weights: &mut Vec<Vec<u32>>,
        gaps: Option<&mut Vec<Vec<usize>>>,
    ) -> TokenResult<()> {
        if self.count < 2
            || seq.is_empty()
            || !seq.len().is_multiple_of(self.count)
            || weights.len() != seq.len()
            || gaps.as_ref().is_some_and(|g| g.len() != seq.len())
            || (self.between != 0 && gaps.is_none())
            || seq
                .iter()
                .zip(weights.iter())
                .enumerate()
                .any(|(i, (tokens, w))| {
                    w.is_empty()
                        || tokens.len() != w.len() + 1
                        || gaps.as_ref().is_some_and(|g| g[i].len() != w.len())
                })
        {
            return Err("invalid turn alignment".into());
        }
        // The extra transition presents the *last* answer token of
        // the earlier example before the next stimulus. Silence, if
        // requested, follows that token, not the next prompt.
        combine(seq, self.count, None);
        combine(weights, self.count, Some(0));
        if let Some(g) = gaps {
            combine(g, self.count, Some(self.between as usize));
        }
        Ok(())
    }
}

fn combine<T: Copy>(rows: &mut Vec<Vec<T>>, count: usize, link: Option<T>) {
    let mut groups = Vec::with_capacity(rows.len() / count);
    for chunk in rows.chunks_exact_mut(count) {
        let (head, rest) = chunk.split_first_mut().unwrap();
        let mut row = std::mem::take(head);
        for tail in rest {
            if let Some(value) = link {
                row.push(value);
            }
            row.append(tail);
        }
        groups.push(row);
    }
    *rows = groups;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cycle_keeps_single_examples_and_repeats_counts_in_order() -> TokenResult<()> {
        for raw in ["", "1", "1,1", "0,2", "2,", "2,zero", ",2"] {
            assert!(Cycle::parse(raw, 0).is_err());
        }
        assert!(Cycle::parse("1,2", u32::MAX).is_err());
        let seq = Cycle::parse("1,4,4,2", 7)?;
        for (i, n) in [1, 4, 4, 2, 1, 4, 4, 2, 1].into_iter().enumerate() {
            assert_eq!(
                seq.at(i).map(|t| (t.count, t.between)),
                (n > 1).then_some((n, 7))
            );
        }
        Ok(())
    }

    #[test]
    fn join_preserves_each_answer_clock_and_does_not_teach_the_next_prompt() -> TokenResult<()> {
        let mut seq = vec![vec![0, 1, 2, 3], vec![4, 5, 6], vec![8, 9], vec![5, 7, 9]];
        let mut weights = vec![vec![0, 1, 1], vec![0, 2], vec![1], vec![1, 1]];
        let mut gaps = pauses::schedule(&weights, 3, 7, None, 9, 1)?;
        Turns {
            count: 2,
            between: 5,
        }
        .join(&mut seq, &mut weights, Some(&mut gaps))?;
        assert_eq!(seq, [vec![0, 1, 2, 3, 4, 5, 6], vec![8, 9, 5, 7, 9]]);
        assert_eq!(weights, [vec![0, 1, 1, 0, 0, 2], vec![1, 0, 1, 1]]);
        assert_eq!(gaps, [vec![0, 3, 7, 5, 0, 3], vec![3, 5, 3, 7]]);
        Ok(())
    }

    #[test]
    fn no_clock_and_incomplete_batches() -> TokenResult<()> {
        let mut seq = vec![vec![0, 1]; 3];
        let mut weights = vec![vec![1]; 3];
        let mut gaps = vec![vec![0]; 2];
        for (count, between) in [(0, 0), (1, 0), (2, 0), (3, 1)] {
            assert!(
                Turns { count, between }
                    .join(&mut seq, &mut weights, None)
                    .is_err()
            );
        }
        let triple = Turns {
            count: 3,
            between: 0,
        };
        assert!(
            triple
                .join(&mut seq, &mut weights, Some(&mut gaps))
                .is_err()
        );
        triple.join(&mut seq, &mut weights, None)?;
        assert_eq!(seq, [vec![0, 1, 0, 1, 0, 1]]);
        assert_eq!(weights, [vec![1, 0, 1, 0, 1]]);
        Ok(())
    }
}
