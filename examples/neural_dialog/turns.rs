//! Pack successive examples into one ordinary trajectory. We never
//! introduce a separator token, a restart, or a target for the next prompt.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Turns {
    pub count: usize,
    pub between: u32,
}

impl Turns {
    pub fn validate(
        self,
        batch: usize,
        lessons: &lessons::Lessons,
        contrast: bool,
    ) -> TokenResult<()> {
        if self.count < 2
            || !batch.is_multiple_of(self.count)
            || !lessons.complete_turns(self.count)
            || self.between == u32::MAX
        {
            return Err("require at least two turns, complete groups in every batch and a valid inter-turn pause".into());
        }
        if contrast {
            return Err(
                "response contrast pairs separate examples and cannot join them into turns".into(),
            );
        }
        Ok(())
    }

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
