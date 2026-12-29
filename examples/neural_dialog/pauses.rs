//! Optional stimulus timing during training. No extra tokens, target labels
//! or inference state. The same clock applies to equal-length prompts in
//! a minibatch. Resume needs only the seed and the optimizer update number.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Placement {
    Even,
    Random,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pauses {
    pub placement: Placement,
    pub count: usize,
    pub start: usize,
}

impl Pauses {
    pub fn parse(kind: &str, count: &str, start: &str) -> TokenResult<Self> {
        let placement = match kind {
            "even" => Placement::Even,
            "random" => Placement::Random,
            _ => return Err("expected even or random stimulus timing".into()),
        };
        let count = count.parse()?;
        let start = start.parse()?;
        if count == 0 || start == 0 {
            return Err("pause budget and first update must be positive".into());
        }
        Ok(Self {
            placement,
            count,
            start,
        })
    }

    /// The caller passes only the spaces *between* prompt events.
    fn apply(self, slots: &mut [usize], seed: u64, update: usize) {
        let n = self.count.min(slots.len());
        if n == 0 || update < self.start {
            return;
        }
        match self.placement {
            Placement::Even => {
                for i in 0..n {
                    let pos =
                        ((2 * i as u128 + 1) * slots.len() as u128 / (2 * n as u128)) as usize;
                    slots[pos] = 1;
                }
            }
            Placement::Random => {
                slots[..n].fill(1);
                // No draws from the data-order, topology or background RNGs.
                let at = SplitMix64::new(update as u64).next_u64();
                let mut rng = SplitMix64::new(seed ^ at ^ 0xee5c047b2467d051);
                shuffle(&mut rng, slots);
            }
        }
    }
}

/// Keep the ordinary response delay after the final prompt event.
/// Subsequent transitions remain at the unmodified model period.
pub(super) fn schedule(
    weights: &[Vec<u32>],
    wait: u32,
    pauses: Option<Pauses>,
    seed: u64,
    step: usize,
) -> TokenResult<Vec<Vec<usize>>> {
    weights
        .iter()
        .map(|w| {
            let first = w
                .iter()
                .position(|&n| n != 0)
                .ok_or("missing response target")?;
            let mut row = vec![0; w.len()];
            row[first] = wait as usize;
            if let Some(p) = pauses {
                p.apply(&mut row[..first], seed, step);
            }
            Ok(row)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_budget_only_in_prompt_and_no_answer_information() -> TokenResult<()> {
        for kind in ["even", "random"] {
            for n in 1..=12 {
                let p = Pauses::parse(kind, &n.to_string(), "11")?;
                for k in 0..=17 {
                    let mut a = vec![0; k];
                    a.push(1);
                    let mut b = vec![0; k];
                    b.extend([2, 4, 0, 3]);
                    let weights = [a, b];
                    let make = |step| schedule(&weights, 3, Some(p), 17, step);
                    assert_eq!(make(10)?, schedule(&weights, 3, None, 17, 10)?);
                    let x = make(11)?;
                    assert_eq!(x, make(11)?);
                    assert_eq!(x[0], x[1][..=k]);
                    assert_eq!(x[1][k..], [3, 0, 0, 0]);
                    assert_eq!(x[0][..k].iter().sum::<usize>(), k.min(n));
                    assert!(x[0][..k].iter().all(|&v| v <= 1));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn one_gap_visits_every_boundary_without_changing_the_other_clocks() -> TokenResult<()> {
        for bad in [
            ("random", "0", "2"),
            ("random", "1", "0"),
            ("unknown", "1", "1"),
        ] {
            assert!(Pauses::parse(bad.0, bad.1, bad.2).is_err());
        }
        let mut counts = [0usize; 16];
        for step in 1..=2048 {
            let mut fixed = [0; 16];
            Pauses::parse("even", "2", "1")?.apply(&mut fixed, 513, step);
            assert_eq!(fixed.iter().sum::<usize>(), 2);
            assert_eq!((fixed[4], fixed[12]), (1, 1));
            let mut row = [0; 16];
            Pauses::parse("random", "1", "1")?.apply(&mut row, 513, step);
            counts[row.iter().position(|&k| k == 1).unwrap()] += 1;
        }
        assert!(counts.iter().all(|&n| n > 0));
        Ok(())
    }
}
