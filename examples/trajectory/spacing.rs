//! H82 follow-up: perturb only the times of the filler inputs. The detector
//! receives no timestamps, no future input and no information about the task.
use super::*;

pub(super) fn gaps(seed: u64) -> [usize; 64] {
    let mut random = SplitMix64::new(seed);
    let mut schedule = [4; 64];
    for pair in schedule[..62].as_chunks_mut::<2>().0 {
        let first = if random.next_u64() & 1 == 0 { 3 } else { 5 };
        *pair = [first, 8 - first];
    }
    schedule
}

#[derive(Default)]
pub(super) struct Outcome {
    kept: usize,
    corrected: usize,
    spared: usize,
    all: usize,
    pub(super) write: f64,
    pub(super) ticks: u64,
}

impl Outcome {
    pub(super) fn responses(
        &mut self,
        model: &mut TokenModel,
        cfg: Config,
        case: &Case,
        schedule: &[usize; 64],
    ) -> TokenResult<Vec<Vec<f32>>> {
        let mut rows = Vec::with_capacity(4);
        let p = &case.prefix;
        assert_eq!(p.len(), 72);
        for i in 0..4 {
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
            rows.push(stream.execution().outputs().to_vec());
        }
        Ok(rows)
    }

    pub(super) fn counts(&self) -> [usize; 4] {
        [self.kept, self.corrected, self.spared, self.all]
    }

    pub(super) fn score(&mut self, head: &Head, case: &Case, rows: &[Vec<f32>]) -> (bool, bool) {
        let labels = case.targets();
        let hits: [bool; 4] = std::array::from_fn(|i| head.predict(&rows[i]) == labels[i]);
        let complete = hits.iter().all(|&h| h);
        let spared = hits[1] && hits[3];
        self.kept += usize::from(hits[0] && hits[1]);
        self.corrected += usize::from(hits[2]);
        self.spared += usize::from(spared);
        self.all += usize::from(complete);
        (complete, spared)
    }
}

pub(super) fn training_rows(
    model: &mut TokenModel,
    cfg: Config,
    case: &Case,
    seed: u64,
) -> TokenResult<Vec<Vec<f32>>> {
    Outcome::default().responses(model, cfg, case, &gaps(seed))
}

#[derive(Default)]
struct Transfer {
    scores: Outcome,
    gained: usize,
    lost: usize,
}

impl Transfer {
    fn compare(&mut self, head: &Head, case: &Case, rows: &[Vec<f32>], original: bool) -> bool {
        let (hit, _) = self.scores.score(head, case, rows);
        self.gained += usize::from(hit && !original);
        self.lost += usize::from(!hit && original);
        hit
    }

    fn fields(&self, original: usize) -> String {
        let s = &self.scores;
        assert_eq!(original + self.gained, s.all + self.lost);
        format!(
            "\t{}\t{}\t{}\t{}\t{}\t{}",
            s.kept, s.corrected, s.spared, s.all, self.gained, self.lost
        )
    }
}

#[derive(Default)]
struct HeadComparison {
    regular: Transfer,
    varied: Transfer,
    recovered: usize,
}

fn validate_cell(cell: usize) -> TokenResult<timing::Condition> {
    let condition = timing::Condition::cell(cell)?;
    if condition.inhibition || condition.overlap {
        return Err("spacing control uses cells 0, 1, 8, 9 and 10 only".into());
    }
    Ok(condition)
}

pub(crate) fn run(seed: u64, cell: usize, readout: bool) -> TokenResult<()> {
    let condition = validate_cell(cell)?;
    let (mut model, data, gate) = setup(seed)?;
    let cfg = condition.calibrate(&mut model, gate, &matched_calibration(&data))?;
    let head = train(&mut model, cfg, &data)?;
    let adjusted = if readout {
        Some([
            train_schedule(&mut model, cfg, &data, Schedule::Formula)?,
            train_schedule(&mut model, cfg, &data, Schedule::Balanced)?,
        ])
    } else {
        None
    };
    let extra = if readout {
        let mut fields = String::new();
        for prefix in ["fit", "balanced"] {
            for time in ["", "var_"] {
                for metric in ["kept", "corrected", "spared", "all", "gained", "lost"] {
                    fields.push_str(&format!("\t{prefix}_{time}{metric}"));
                }
            }
        }
        fields + "\tfit_recovered\tbalanced_recovered"
    } else {
        String::new()
    };
    println!(
        "seed\tmode\tkind\ttrials\tticks\tkept\tcorrected\tspared\tall\twrite\tvar_kept\tvar_corrected\tvar_spared\tvar_all\tvar_write\tgained\tlost\tboth_spared{extra}"
    );
    for kind in ["Mixed", "Periodic"] {
        let (mut base, mut varied) = (Outcome::default(), Outcome::default());
        let mut comparisons = [HeadComparison::default(), HeadComparison::default()];
        let (mut gained, mut lost, mut both_spared) = (0, 0, 0);
        let mut n = 0;
        for index in 0..2 {
            let filler = noise(10200 + index, kind == "Periodic");
            let schedule = gaps(11200 + index);
            for (i, payload) in data[66..].iter().enumerate() {
                for first in 0..4 {
                    let case = Case::new(payload, first, &filler, i + first + index as usize);
                    let regular_rows = base.responses(&mut model, cfg, &case, &[4; 64])?;
                    let varied_rows = varied.responses(&mut model, cfg, &case, &schedule)?;
                    let (a, old) = base.score(&head, &case, &regular_rows);
                    let (b, new) = varied.score(&head, &case, &varied_rows);
                    if let Some(heads) = &adjusted {
                        for (other, scores) in heads.iter().zip(&mut comparisons) {
                            scores.regular.compare(other, &case, &regular_rows, a);
                            let hit = scores.varied.compare(other, &case, &varied_rows, b);
                            scores.recovered += usize::from(a && !b && hit);
                        }
                    }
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
        let mut extra = String::new();
        if readout {
            for scores in &comparisons {
                extra.push_str(&scores.regular.fields(base.all));
                extra.push_str(&scores.varied.fields(varied.all));
            }
            for scores in comparisons {
                assert!(scores.recovered <= lost.min(scores.varied.gained));
                extra.push_str(&format!("\t{}", scores.recovered));
            }
        }
        println!(
            "{seed}\t{:?}\t{kind}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{gained}\t{lost}\t{both_spared}{extra}",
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
fn balanced_readout_varies_one_sequence_per_kind_and_correction() {
    let mut total = [0; 2];
    for i in 0..54 {
        let mut kinds = [0; 2];
        let mut corrections = [0; 2];
        for first in 0..4 {
            let kind = (i + first) % 2;
            if Schedule::Balanced.varies(i, first) {
                kinds[kind] += 1;
                corrections[(i / 2 + first) % 2] += 1;
            }
            total[kind] += usize::from(Schedule::Formula.varies(i, first));
        }
        assert_eq!(kinds, [1, 1]);
        assert_eq!(corrections, [1, 1]);
    }
    assert_eq!(total, [54, 54]);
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
