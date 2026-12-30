//! Optional stimulus timing during training. No extra tokens, target labels
//! or inference state. Timing depends on seed, optimizer update and,
//! for within-batch variation, the number of examples and row index.
use super::*;

/// An optional duration in physical ticks, independent of the token period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gap {
    pub at: isize,
    pub ticks: u32,
}

impl Gap {
    fn parse(item: &str) -> TokenResult<Self> {
        let Some((at, ticks)) = item.split_once(':') else {
            return Ok(Self {
                at: item.parse()?,
                ticks: 1,
            });
        };
        let at = at.parse()?;
        let ticks = ticks.parse()?;
        if at == 0 || ticks == 0 || ticks == u32::MAX {
            return Err("a timed gap needs a nonzero position and a positive duration".into());
        }
        Ok(Self { at, ticks })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Placement {
    /// One fixed duration for each gap between two prompt events.
    Uniform(u32),
    Even(usize),
    Random(usize),
    /// A balanced block of updates. Zero is an unmodified prompt.
    /// Positive gaps count from the left, negative gaps from the right.
    Choose(Vec<Gap>),
    /// The same histogram per row across a block, spread across the
    /// batch on each update. No token, target or length enters the draw.
    Within(Vec<Gap>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Pauses {
    pub placement: Placement,
    pub start: usize,
}

/// Choose once per batch in shuffled blocks with exact counts. No
/// mutable RNG state is shared with the optimizer or topology sampler.
fn balanced<T: Copy>(list: &[T], seed: u64, step: usize) -> T {
    shuffled_block(list, seed, step / list.len())[step % list.len()]
}

fn shuffled_block<T: Copy>(list: &[T], seed: u64, block: usize) -> Vec<T> {
    let mut order = list.to_vec();
    let key = SplitMix64::new(block as u64).next_u64();
    let mut rng = SplitMix64::new(seed ^ key);
    shuffle(&mut rng, &mut order);
    order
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
            "uniform" => Placement::Uniform(count.parse()?),
            "even" => Placement::Even(count.parse()?),
            "random" => Placement::Random(count.parse()?),
            "choose" => {
                Placement::Choose(count.split(',').map(Gap::parse).collect::<Result<_, _>>()?)
            }
            "within" => {
                Placement::Within(count.split(',').map(Gap::parse).collect::<Result<_, _>>()?)
            }
            _ => {
                return Err(
                    "expected uniform, even, random, choose or within stimulus timing".into(),
                );
            }
        };
        let start = start.parse()?;
        if start == 0
            || match &placement {
                Placement::Uniform(n) => *n == 0 || *n == u32::MAX,
                Placement::Even(n) | Placement::Random(n) => *n == 0,
                Placement::Choose(v) | Placement::Within(v) => v.iter().all(|x| x.at == 0),
            }
        {
            return Err("pause budget and first update must be positive".into());
        }
        Ok(Self { placement, start })
    }

    /// Randomize the order within each complete block while keeping
    /// its histogram exact. For "within", assign a different phase to
    /// each row in a shuffled cycle. Keep the permutation fixed for the
    /// block, so every row visits every list index once at fixed batch size.
    fn chosen(&self, seed: u64, update: usize, batch: usize) -> Option<Vec<Gap>> {
        let step = update.checked_sub(self.start)?;
        let key = seed ^ 0x0d43557347c892b1;
        match &self.placement {
            Placement::Choose(list) => Some(vec![balanced(list, key, step); batch]),
            Placement::Within(list) => {
                let block = step / list.len();
                let order = shuffled_block(list, key, block);
                let mut offsets: Vec<_> = (0..batch).map(|i| i % list.len()).collect();
                let key = SplitMix64::new(block as u64).next_u64();
                let mut rng = SplitMix64::new(seed ^ key ^ 0x641b829da81d9c35);
                shuffle(&mut rng, &mut offsets);
                let phase = step % list.len();
                Some(
                    offsets
                        .into_iter()
                        .map(|j| order[(j + phase) % list.len()])
                        .collect(),
                )
            }
            _ => None,
        }
    }

    /// The caller passes only the spaces *between* prompt events.
    fn apply(
        &self,
        slots: &mut [usize],
        seed: u64,
        update: usize,
        choice: Option<Gap>,
    ) -> TokenResult<()> {
        if update < self.start {
            return Ok(());
        }
        match &self.placement {
            Placement::Choose(list) | Placement::Within(list) => {
                if list.iter().any(|gap| gap.at.unsigned_abs() > slots.len()) {
                    return Err("position outside the gaps between prompt events".into());
                }
                let Gap { at, ticks } = choice.ok_or("missing selected input gap")?;
                if at != 0 {
                    let i = if at < 0 {
                        slots.len() - at.unsigned_abs()
                    } else {
                        at as usize - 1
                    };
                    slots[i] = ticks as usize;
                }
            }
            Placement::Uniform(ticks) => slots.fill(*ticks as usize),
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
    let choices = pauses.and_then(|p| p.chosen(seed, step, weights.len()));
    weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let first = w
                .iter()
                .position(|&n| n != 0)
                .ok_or("missing response target")?;
            let mut row = vec![0; w.len()];
            row[first] = wait as usize;
            row[first + 1..].fill(output as usize);
            if let Some(p) = pauses {
                p.apply(
                    &mut row[..first],
                    seed,
                    step,
                    choices.as_ref().map(|v| v[i]),
                )?;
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
    fn uniform_timing_matches_inference_gaps_without_changing_answer_delays() -> TokenResult<()> {
        for invalid in ["", "0", "1,2", "-1", "4294967295"] {
            assert!(Pauses::parse("uniform", invalid, "1").is_err());
        }
        assert!(Pauses::parse("uniform", "2", "0").is_err());
        let w = [vec![0, 0, 0, 0, 1, 0, 1], vec![0, 9, 1], vec![1]];
        let p = Pauses::parse("uniform", "2", "8")?;
        assert_eq!(
            schedule(&w, 4, 3, Some(&p), 2, 7)?,
            schedule(&w, 4, 3, None, 2, 7)?
        );
        assert_eq!(
            schedule(&w, 4, 3, Some(&p), 2, 8)?,
            [vec![2, 2, 2, 2, 4, 3, 3], vec![2, 4, 3], vec![4]]
        );
        let one = Pauses::parse("uniform", "1", "1")?;
        let even = Pauses::parse("even", "4", "1")?;
        assert_eq!(
            schedule(&w, 4, 3, Some(&one), 2, 8)?,
            schedule(&w, 4, 3, Some(&even), 2, 8)?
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
    fn distinct_clocks_in_one_batch_balance_every_row() -> TokenResult<()> {
        for bad in ["", "0", "0,0", "0,,1", "a"] {
            assert!(Pauses::parse("within", bad, "2").is_err());
        }
        let p = Pauses::parse("within", "0,1,-1", "4")?;
        for size in [1, 2, 3, 7, 24, 32] {
            let w = vec![vec![0, 0, 0, 1, 1]; size];
            let mut varied = w.clone();
            for row in varied.iter_mut().step_by(2) {
                *row = vec![0, 0, 0, 0, 0, 3, 1, 2];
            }
            let run = |t| schedule(&w, 2, 4, Some(&p), 13, t);
            assert_eq!(run(3)?, schedule(&w, 2, 4, None, 13, 3)?);
            for start in (4..34).step_by(3) {
                let mut totals = vec![[0u32; 3]; size];
                for t in start..start + 3 {
                    let x = run(t)?;
                    assert_eq!(run(t)?, x);
                    let y = schedule(&varied, 2, 4, Some(&p), 13, t)?;
                    let mut counts = [0u32; 3];
                    for i in 0..size {
                        let j = if i % 2 == 0 { 5 } else { 3 };
                        assert_eq!(x[i][3..], [2, 4]);
                        assert_eq!(y[i][j], 2);
                        assert!(y[i][j + 1..].iter().all(|&s| s == 4));
                        assert_eq!(x[i][0], y[i][0]);
                        assert_eq!(x[i][2], y[i][j - 1]);
                        assert!(y[i][1..j - 1].iter().all(|&s| s == 0));
                        let pos = match x[i][..3] {
                            [0, 0, 0] => 0,
                            [1, 0, 0] => 1,
                            [0, 0, 1] => 2,
                            _ => panic!("invalid timing"),
                        };
                        counts[pos] += 1;
                        totals[i][pos] += 1;
                    }
                    assert!(*counts.iter().max().unwrap() - *counts.iter().min().unwrap() <= 1);
                }
                assert!(totals.iter().all(|&row| row == [1, 1, 1]));
            }
        }
        let repeated = Pauses::parse("within", "0,0,1,-2", "1")?;
        let w = vec![vec![0, 0, 0, 1]; 24];
        let first = repeated.chosen(87, 1, 24).unwrap();
        assert_eq!(first.iter().filter(|v| v.at == 0).count(), 12);
        assert_ne!(first, repeated.chosen(87, 5, 24).unwrap());
        assert_ne!(first, repeated.chosen(88, 1, 24).unwrap());
        let illegal = Pauses::parse("within", "0,-4", "1")?;
        assert!(schedule(&w, 2, 0, Some(&illegal), 42, 1).is_err());
        Ok(())
    }

    #[test]
    fn variable_silence_preserves_wait_and_has_no_content_cue() -> TokenResult<()> {
        for kind in ["within", "choose"] {
            for bad in ["0:2", "1:0", "-1:", ":3", "2:-1", "3:3:3", "1:4294967295"] {
                assert!(Pauses::parse(kind, bad, "1").is_err());
            }
            assert_eq!(
                Pauses::parse(kind, "1,-2,0", "4")?,
                Pauses::parse(kind, "1:1,-2:1,0", "4")?
            );
            let delay = Pauses::parse(kind, "2:4,0,-1:8", "3")?;
            let rows = [
                vec![0, 0, 0, 0, 1, 1],
                vec![0, 0, 0, 0, 0, 0, 2, 1],
                vec![0, 0, 0, 2, 1],
            ];
            let mut observed = [vec![], vec![], vec![]];
            for t in 3..6 {
                for (i, row) in schedule(&rows, 3, 5, Some(&delay), 101, t)?
                    .iter()
                    .enumerate()
                {
                    let k = row.len() - 2;
                    assert_eq!(&row[k..], &[3, 5]);
                    let total = row[..k].iter().sum::<usize>();
                    match total {
                        4 => assert_eq!(row[1], 4),
                        8 => assert_eq!(row[k - 1], 8),
                        0 => {}
                        _ => panic!("unexpected gap"),
                    }
                    observed[i].push(total);
                }
            }
            for mut durations in observed {
                durations.sort();
                assert_eq!(durations, [0, 4, 8]);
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
