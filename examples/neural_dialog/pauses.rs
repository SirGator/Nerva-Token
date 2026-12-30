//! Optional stimulus timing during training. No extra tokens, target labels
//! or inference state. The same clock applies to equal-length prompts in
//! a minibatch. Resume needs only the seed and the optimizer update number.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Placement {
    Even(usize),
    Random(usize),
    /// A balanced block of updates. Zero is an unmodified prompt.
    /// Positive gaps count from the left, negative gaps from the right.
    Choose(Vec<isize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Pauses {
    pub placement: Placement,
    pub start: usize,
}

/// Choose once per batch in shuffled blocks with exact counts. No
/// mutable RNG state is shared with the optimizer or topology sampler.
fn balanced<T: Copy>(list: &[T], seed: u64, step: usize) -> T {
    let block = step / list.len();
    let mut order = list.to_vec();
    let key = SplitMix64::new(block as u64).next_u64();
    let mut rng = SplitMix64::new(seed ^ key);
    shuffle(&mut rng, &mut order);
    order[step % order.len()]
}

pub(super) struct Onset {
    pub delays: Vec<u32>,
    pub start: usize,
}

impl Onset {
    pub fn parse(delays: &str, start: &str) -> TokenResult<Self> {
        let delays = delays
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let start = start.parse()?;
        if start == 0 || delays.iter().all(|&d| d == 0) || delays.contains(&u32::MAX) {
            return Err("invalid quiet start or first update".into());
        }
        Ok(Self { delays, start })
    }

    pub fn ticks(&self, seed: u64, step: usize) -> usize {
        step.checked_sub(self.start).map_or(0, |k| {
            balanced(&self.delays, seed ^ 0xe2ed908b02309d12, k) as usize
        })
    }
}

impl Pauses {
    pub fn parse(kind: &str, count: &str, start: &str) -> TokenResult<Self> {
        let placement = match kind {
            "even" => Placement::Even(count.parse()?),
            "random" => Placement::Random(count.parse()?),
            "choose" => {
                Placement::Choose(count.split(',').map(str::parse).collect::<Result<_, _>>()?)
            }
            _ => return Err("expected even, random or choose stimulus timing".into()),
        };
        let start = start.parse()?;
        if start == 0
            || match &placement {
                Placement::Even(n) | Placement::Random(n) => *n == 0,
                Placement::Choose(v) => v.iter().all(|&x| x == 0),
            }
        {
            return Err("pause budget and first update must be positive".into());
        }
        Ok(Self { placement, start })
    }

    /// Randomize the order within each complete block while keeping
    /// its histogram exact. This depends on neither targets nor examples.
    fn chosen(&self, seed: u64, update: usize) -> Option<isize> {
        let Placement::Choose(list) = &self.placement else {
            return None;
        };
        let step = update.checked_sub(self.start)?;
        Some(balanced(list, seed ^ 0x0d43557347c892b1, step))
    }

    /// The caller passes only the spaces *between* prompt events.
    fn apply(
        &self,
        slots: &mut [usize],
        seed: u64,
        update: usize,
        choice: Option<isize>,
    ) -> TokenResult<()> {
        if update < self.start {
            return Ok(());
        }
        match &self.placement {
            Placement::Choose(list) => {
                if list.iter().any(|at| at.unsigned_abs() > slots.len()) {
                    return Err("position outside the gaps between prompt events".into());
                }
                let at = choice.ok_or("missing selected input gap")?;
                if at != 0 {
                    let i = if at < 0 {
                        slots.len() - at.unsigned_abs()
                    } else {
                        at as usize - 1
                    };
                    slots[i] = 1;
                }
            }
            Placement::Even(n) => {
                let n = (*n).min(slots.len());
                for i in 0..n {
                    let pos =
                        ((2 * i as u128 + 1) * slots.len() as u128 / (2 * n as u128)) as usize;
                    slots[pos] = 1;
                }
            }
            Placement::Random(n) => {
                let n = (*n).min(slots.len());
                slots[..n].fill(1);
                // No draws from the data-order, topology or background RNGs.
                let at = SplitMix64::new(update as u64).next_u64();
                let mut rng = SplitMix64::new(seed ^ at ^ 0xee5c047b2467d051);
                shuffle(&mut rng, slots);
            }
        }
        Ok(())
    }
}

/// Keep the ordinary response delay after the final prompt event.
/// The requested inter-output silence follows each supervised prefix
/// token, independent of its identity or the value of the next target.
pub(super) fn schedule(
    weights: &[Vec<u32>],
    wait: u32,
    output: u32,
    pauses: Option<&Pauses>,
    seed: u64,
    step: usize,
) -> TokenResult<Vec<Vec<usize>>> {
    let choice = pauses.and_then(|p| p.chosen(seed, step));
    weights
        .iter()
        .map(|w| {
            let first = w
                .iter()
                .position(|&n| n != 0)
                .ok_or("missing response target")?;
            let mut row = vec![0; w.len()];
            row[first] = wait as usize;
            row[first + 1..].fill(output as usize);
            if let Some(p) = pauses {
                p.apply(&mut row[..first], seed, step, choice)?;
            }
            Ok(row)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replayable_silent_start() -> TokenResult<()> {
        for bad in ["", "0", "0,0", "1,", "-1", "4294967295"] {
            assert!(Onset::parse(bad, "1").is_err());
        }
        assert!(Onset::parse("1", "0").is_err());
        let onset = Onset::parse("0,0,1,8", "3")?;
        assert_eq!(onset.ticks(12, 2), 0);
        for at in (3..48).step_by(4) {
            let mut steps = (at..at + 4).map(|k| onset.ticks(12, k)).collect::<Vec<_>>();
            assert_eq!(onset.ticks(12, at + 1), steps[1]);
            steps.sort();
            assert_eq!(steps, [0, 0, 1, 8]);
        }
        Ok(())
    }

    #[test]
    fn independent_response_and_feedback_delays() -> TokenResult<()> {
        let w = [
            vec![0, 0, 0, 1, 1, 1],
            vec![0, 0, 2, 0, 3],
            vec![1],
            vec![0, 1],
        ];
        let timed = schedule(&w, 3, 2, None, 7, 1)?;
        assert_eq!(
            timed,
            [
                vec![0, 0, 0, 3, 2, 2],
                vec![0, 0, 3, 2, 2],
                vec![3],
                vec![0, 3]
            ]
        );
        let gap = Pauses::parse("choose", "1", "1")?;
        assert_eq!(
            schedule(&w[..2], 0, 4, Some(&gap), 7, 1)?,
            [vec![1, 0, 0, 0, 4, 4], vec![1, 0, 0, 4, 4]]
        );
        Ok(())
    }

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
                    let make = |step| schedule(&weights, 3, 0, Some(&p), 17, step);
                    assert_eq!(make(10)?, schedule(&weights, 3, 0, None, 17, 10)?);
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
    fn exact_local_gaps_without_a_target_or_row_cue() -> TokenResult<()> {
        for bad in ["", "0", "0,0", "1,", "--1", "-0"] {
            assert!(Pauses::parse("choose", bad, "2").is_err());
        }
        let p = Pauses::parse("choose", "0,3,3,5", "5")?;
        let w = [vec![0, 0, 0, 0, 0, 1, 1], vec![0, 0, 0, 0, 0, 0, 1]];
        let make = |step| schedule(&w, 2, 0, Some(&p), 41, step);
        assert_eq!(make(4)?, schedule(&w, 2, 0, None, 41, 4)?);
        for block in 0..10 {
            let mut observed = vec![];
            for step in 5 + block * 4..9 + block * 4 {
                let v = make(step)?;
                assert_eq!(v, make(step)?);
                assert_eq!(v[0][..5], v[1][..5]);
                assert_eq!(v[0][5..], [2, 0]);
                assert_eq!(v[1][5..], [0, 2]);
                assert!(v[0][..5].iter().sum::<usize>() <= 1);
                observed.push(v[0][..5].iter().position(|&n| n == 1).map_or(0, |i| i + 1));
            }
            observed.sort();
            assert_eq!(observed, [0, 3, 3, 5]);
        }
        assert!(schedule(&[vec![0, 0, 0, 0, 1]], 2, 0, Some(&p), 41, 5).is_err());
        Ok(())
    }

    #[test]
    fn relative_input_gaps_stop_before_the_first_supervised_target() -> TokenResult<()> {
        let w = [vec![0, 0, 0, 1, 1], vec![0, 0, 0, 0, 0, 1]];
        let p = Pauses::parse("choose", "-1,-3,1,0", "2")?;
        let mut got = vec![];
        for step in 2..6 {
            let v = schedule(&w, 2, 4, Some(&p), 13, step)?;
            assert_eq!(v[0][3..], [2, 4]);
            assert_eq!(v[1][5..], [2]);
            let location = |row: &[usize]| row.iter().position(|&n| n == 1);
            got.push((location(&v[0]), location(&v[1])));
        }
        got.sort();
        assert_eq!(
            got,
            [
                (None, None),
                (Some(0), Some(0)),
                (Some(0), Some(2)),
                (Some(2), Some(4))
            ]
        );
        for bad in ["-4".to_string(), isize::MIN.to_string()] {
            let p = Pauses::parse("choose", &format!("0,{bad}"), "2")?;
            for step in 2..4 {
                assert!(schedule(&w, 0, 0, Some(&p), 13, step).is_err());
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
            Pauses::parse("even", "2", "1")?.apply(&mut fixed, 513, step, None)?;
            assert_eq!(fixed.iter().sum::<usize>(), 2);
            assert_eq!((fixed[4], fixed[12]), (1, 1));
            let mut row = [0; 16];
            Pauses::parse("random", "1", "1")?.apply(&mut row, 513, step, None)?;
            counts[row.iter().position(|&k| k == 1).unwrap()] += 1;
        }
        assert!(counts.iter().all(|&n| n > 0));
        Ok(())
    }
}
