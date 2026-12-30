//! Training-only comparison schedules. Keep each trajectory, its pauses
//! and all evidence for structural plasticity in the original row order.

use super::*;
use sha2::{Digest, Sha256};

#[derive(Debug)]
pub(super) struct Order {
    // Exclusive update ends within a cycle. Never expand long runs.
    entries: Vec<(usize, Vec<usize>)>,
    period: usize,
}

impl Order {
    pub fn parse(raw: &str) -> TokenResult<Self> {
        let mut entries = Vec::new();
        let mut period = 0usize;
        for part in raw.split('/') {
            let (count, indices) = part.split_once('@').unwrap_or(("1", part));
            let count = count.parse::<std::num::NonZeroUsize>()?.get();
            let order = indices
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<_>, _>>()?;
            ResponseContrast::validate_order(&order)?;
            period = period.checked_add(count).ok_or("contrast cycle too long")?;
            entries.push((period, order));
        }
        Ok(Self { entries, period })
    }

    pub fn at(&self, completed: usize) -> &[usize] {
        let index = completed % self.period;
        let pos = self.entries.partition_point(|(end, _)| *end <= index);
        &self.entries[pos].1
    }

    /// Check the actual packed trajectories including short final batches.
    pub fn validate(
        &self,
        recipe: Recipe,
        lessons: &lessons::Lessons,
        cycle: Option<&turns::Cycle>,
    ) -> TokenResult<()> {
        for epoch in 1..=recipe.epochs {
            let size = lessons.epoch_len(epoch);
            let start = lessons.steps_at(epoch - 1);
            for (j, offset) in (0..size).step_by(recipe.batch).enumerate() {
                let step = start + j;
                let rows = (size - offset).min(recipe.batch);
                let turns = cycle.and_then(|c| c.at(step)).map_or(1, |t| t.count);
                let block = self
                    .at(step)
                    .len()
                    .checked_mul(turns)
                    .ok_or("comparison block too large")?;
                if !rows.is_multiple_of(block) {
                    return Err(
                        format!("incomplete comparison block at update {}", step + 1).into(),
                    );
                }
            }
        }
        Ok(())
    }

    pub fn bind(&self, inputs: [u8; 32]) -> [u8; 32] {
        let mut sha = Sha256::new();
        sha.update(b"dialog-response-order-v1");
        sha.update(inputs);
        for (end, order) in &self.entries {
            sha.update((*end as u64).to_le_bytes());
            sha.update((order.len() as u64).to_le_bytes());
            for &i in order {
                sha.update((i as u64).to_le_bytes());
            }
        }
        sha.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_use_the_completed_update_number() -> TokenResult<()> {
        let a = Order::parse("2@0,3,2,1/0,1")?;
        for step in [0, 1, 3, 4, 300_000_001] {
            assert_eq!(a.at(step), [0, 3, 2, 1]);
        }
        assert_eq!(a.at(2), [0, 1]);
        assert_eq!(a.at(8), [0, 1]);
        let id = a.bind([8; 32]);
        assert_ne!(id, Order::parse("2@0,1,2,3/0,1")?.bind([8; 32]));
        assert_ne!(id, Order::parse("0,3,2,1/0,1")?.bind([8; 32]));
        assert_ne!(id, a.bind([0; 32]));
        assert_eq!(id, Order::parse("2@0,3,2,1/1@0,1")?.bind([8; 32]));
        Ok(())
    }

    #[test]
    fn reject_invalid_comparison_orders() {
        for raw in [
            "", "1", "0,0", "0,2", "0,1/", "0@0,1", "2@1,2,0", "0,1,1,2", "1,0/1,-1",
        ] {
            assert!(Order::parse(raw).is_err(), "{raw}");
        }
        assert!(Order::parse(&format!("{}@0,1/0,1", usize::MAX)).is_err());
    }
}
