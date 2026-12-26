//! H82 follow-up: perturb only the times of the filler inputs. The detector
//! receives no timestamps, no future input and no information about the task.
use super::*;

fn gaps(seed: u64) -> [usize; 64] {
    let mut random = SplitMix64::new(seed);
    let mut schedule = [4; 64];
    for pair in schedule[..62].chunks_exact_mut(2) {
        let first = if random.next_u64() & 1 == 0 { 3 } else { 5 };
        pair.copy_from_slice(&[first, 8 - first]);
    }
    schedule
}

#[derive(Default)]
struct Outcome {
    kept: usize,
    corrected: usize,
    spared: usize,
    all: usize,
    write: f64,
    ticks: u64,
}

impl Outcome {
    fn measure(
        &mut self,
        model: &mut TokenModel,
        cfg: Config,
        head: &Head,
        case: &Case,
        schedule: &[usize; 64],
    ) -> TokenResult<(bool, bool)> {
        let mut hits = [false; 4];
        let labels = case.targets();
        let p = &case.prefix;
        assert_eq!(p.len(), 72);
        for (i, hit) in hits.iter_mut().enumerate() {
            let mut lane = Lane::new(model, cfg)?;
            let Runner::Stream(stream) = &mut lane.runner else {
                return Err("requires event stream".into());
            };
            let update = [p[0], case.replacement];
            let query = [MARKER, p[(i % 2) * 2]];
            let suffix = if i >= 2 { &update[..] } else { &[] };
            for (j, &token) in p.iter().chain(suffix).chain(&query).enumerate() {
                let duration = if (8..72).contains(&j) {
                    schedule[j - 8]
                } else {
                    4
                };
                let mut amount = 0.;
                for tick in 0..duration {
                    stream.tick_observed((tick == 0).then_some(token), |_, old, _, delta| {
                        amount += realized(1., old, delta);
                    })?;
                }
                self.write += amount;
            }
            self.ticks += stream.ticks();
            *hit = head.predict(stream.execution().outputs()) == labels[i];
        }
        let complete = hits.iter().all(|&h| h);
        let spared = hits[1] && hits[3];
        self.kept += usize::from(hits[0] && hits[1]);
        self.corrected += usize::from(hits[2]);
        self.spared += usize::from(spared);
        self.all += usize::from(complete);
        Ok((complete, spared))
    }
}

fn validate_cell(cell: usize) -> TokenResult<timing::Condition> {
    let condition = timing::Condition::cell(cell)?;
    if condition.inhibition || condition.overlap {
        return Err("spacing control uses cells 0, 1, 8, 9 and 10 only".into());
    }
    Ok(condition)
}

pub(crate) fn run(seed: u64, cell: usize) -> TokenResult<()> {
    let condition = validate_cell(cell)?;
    let (mut model, data, gate) = setup(seed)?;
    let cfg = condition.calibrate(&mut model, gate, &matched_calibration(&data))?;
    let head = train(&mut model, cfg, &data)?;
    println!(
        "seed\tmode\tkind\ttrials\tticks\tkept\tcorrected\tspared\tall\twrite\tvar_kept\tvar_corrected\tvar_spared\tvar_all\tvar_write\tgained\tlost\tboth_spared"
    );
    for kind in ["Mixed", "Periodic"] {
        let (mut base, mut varied) = (Outcome::default(), Outcome::default());
        let (mut gained, mut lost, mut both_spared) = (0, 0, 0);
        let mut n = 0;
        for index in 0..2 {
            let filler = noise(10200 + index, kind == "Periodic");
            let schedule = gaps(11200 + index);
            for (i, payload) in data[66..].iter().enumerate() {
                for first in 0..4 {
                    let case = Case::new(payload, first, &filler, i + first + index as usize);
                    let (a, old) = base.measure(&mut model, cfg, &head, &case, &[4; 64])?;
                    let (b, new) = varied.measure(&mut model, cfg, &head, &case, &schedule)?;
                    gained += usize::from(!a && b);
                    lost += usize::from(a && !b);
                    both_spared += usize::from(old && new);
                    n += 1;
                }
            }
        }
        assert_eq!(base.ticks, varied.ticks);
        assert_eq!(base.ticks, n * 4 * (4 * 74 + 4));
        assert_eq!(base.all + gained, varied.all + lost);
        println!(
            "{seed}\t{:?}\t{kind}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{gained}\t{lost}\t{both_spared}",
            condition.mode,
            base.ticks,
            base.kept,
            base.corrected,
            base.spared,
            base.all,
            base.write,
            varied.kept,
            varied.corrected,
            varied.spared,
            varied.all,
            varied.write
        );
    }
    Ok(())
}

#[test]
fn perturbed_schedules_deliver_the_full_area_before_the_query() {
    assert_ne!(gaps(11200), gaps(11201));
    for seed in [11200, 11201] {
        let durations = gaps(seed);
        let mut stimulus = [0_usize; 256];
        let mut t = 0;
        for gap in durations {
            for x in &mut stimulus[t..t + 4] {
                *x += 1;
            }
            t += gap;
        }
        assert_eq!(t, 256);
        assert_eq!(stimulus.iter().sum::<usize>(), 256);
        assert_eq!(stimulus.iter().filter(|&&x| x == 0).count(), 31);
        assert_eq!(stimulus.iter().filter(|&&x| x == 2).count(), 31);
    }
}
