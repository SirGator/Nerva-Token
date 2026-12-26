//! H84. No-input evolution and controlled branches from the same boundary.
use super::*;
use nerva::core::NeuronId;
#[path = "drive.rs"]
pub(crate) mod drive;

const TIMES: [usize; 5] = [4, 8, 16, 32, 64];
const KINDS: [&str; 2] = ["Mixed", "Periodic"];
// samples() records the before-value state first. Start is after the value.
const START: usize = 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Branch {
    Hold,
    Off,
    NoInhib,
    NoInhibOff,
    Isolated,
    Key,
    Other,
    Marker,
    Fast,
}

const BRANCHES: [Branch; 9] = [
    Branch::Hold,
    Branch::Off,
    Branch::NoInhib,
    Branch::NoInhibOff,
    Branch::Isolated,
    Branch::Key,
    Branch::Other,
    Branch::Marker,
    Branch::Fast,
];

fn checkpoints(
    stream: &mut EventStream<'_>,
    drives: &[Vec<(NeuronId, f32)>],
    key: usize,
    new: usize,
) -> TokenResult<Vec<Vec<f32>>> {
    present(stream, new)?;
    let graph = stream.execution();
    let mut views = vec![graph.outputs().to_vec()];
    let template = graph.continuous_template()?;
    let snapshot = graph.continuous_replay_point()?;
    // Rectangular pulses last exactly four ticks. The pending queue is empty.
    // These forks need no detector history since they perform no writes.
    for arm in BRANCHES {
        if arm == Branch::Fast {
            continue;
        }
        let mut lane = template.spawn_from_replay(&snapshot)?;
        lane.set_synaptic_trace_read(!matches!(arm, Branch::Off | Branch::NoInhibOff));
        let cue: &[_] = match arm {
            Branch::Key => &drives[key],
            Branch::Other => &drives[VALUES + (key - VALUES + 1) % 4],
            Branch::Marker => &drives[MARKER],
            _ => &[],
        };
        let (exc, inh) = match arm {
            Branch::Isolated => (0., 0.),
            Branch::NoInhib | Branch::NoInhibOff => (1., 0.),
            _ => (1., 1.),
        };
        for tick in 1..=*TIMES.last().unwrap() {
            let input = if tick <= 4 { cue } else { &[] };
            lane.tick_inference_with_channel_scales(input, exc, inh)?;
            if TIMES.contains(&tick) {
                views.push(lane.outputs().to_vec());
            }
        }
        assert!(
            lane.synaptic_trace()
                .iter()
                .map(|s| s.to_bits())
                .eq(graph.synaptic_trace().iter().map(|s| s.to_bits()))
        );
    }
    // The continuing stream alone retains the live local writer.
    let start = stream.ticks();
    for tick in 1..=*TIMES.last().unwrap() {
        stream.tick(None)?;
        if TIMES.contains(&tick) {
            views.push(stream.execution().outputs().to_vec());
        }
    }
    assert_eq!(stream.ticks() - start, *TIMES.last().unwrap() as u64);
    assert_eq!(views.len(), 1 + BRANCHES.len() * TIMES.len());
    Ok(views)
}

type Heads = (Head, Head);

fn common(data: &[Vec<Sample>], held_out: usize) -> TokenResult<Heads> {
    // No cue, mask, timestamp, or held-out context in the training rows.
    pooled(data, held_out, START, TIMES.len() + 1)
}

fn pooled(data: &[Vec<Sample>], held_out: usize, first: usize, width: usize) -> TokenResult<Heads> {
    let mut rows = Vec::new();
    let mut old = Vec::new();
    let mut new = Vec::new();
    for s in data.iter().flatten().filter(|s| s.fold != held_out) {
        for row in &s.views[first..first + width] {
            rows.push(row.clone());
            old.push(s.old);
            new.push(s.new);
        }
    }
    assert_eq!(rows.len(), 2 * 648 * width);
    Ok((Head::fit(&rows, &old)?, Head::fit(&rows, &new)?))
}

fn results(rows: &[Sample], view: usize, shared: &[Heads]) -> TokenResult<String> {
    assert_eq!(rows.len(), 972);
    assert_eq!(shared.len(), 3);
    let mut fixed = Accuracy::default();
    let mut fitted = Accuracy::default();
    for (fold, heads) in shared.iter().enumerate() {
        let local = fit_values(rows, view, fold)?;
        for s in rows.iter().filter(|s| s.fold == fold) {
            fixed.score(heads, s, view);
            fitted.score(&local, s, view);
        }
    }
    let (rms, spread) = distances(rows, view);
    Ok(format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{rms:e}\t{spread:e}",
        rows.len(),
        fixed.old,
        fixed.new,
        fixed.both,
        fitted.old,
        fitted.new,
        fitted.both
    ))
}

#[derive(Default)]
struct Accuracy {
    old: usize,
    new: usize,
    both: usize,
}

impl Accuracy {
    fn score(&mut self, heads: &Heads, s: &Sample, view: usize) {
        let x = &s.views[view];
        let old = heads.0.predict(x) == s.old;
        let new = heads.1.predict(x) == s.new;
        self.old += usize::from(old);
        self.new += usize::from(new);
        self.both += usize::from(old && new);
    }
}

// Rows within each context and rotation are ordered by old value, then new.
// Centering across the three old values holds all subsequent inputs fixed.
fn distances(data: &[Sample], view: usize) -> (f64, f64) {
    let (blocks, tail) = data.as_chunks::<9>();
    assert!(tail.is_empty());
    let width = data[0].views[view].len();
    let (mut sum, mut variation) = (0., 0.);
    for rows in blocks {
        for new in 0..3 {
            let group = [0, 1, 2].map(|old| {
                let s = &rows[3 * old + new];
                assert_eq!((s.fold, s.old, s.new), (rows[0].fold, old, new));
                &s.views[view]
            });
            for i in 0..width {
                let values = group.map(|v| f64::from(v[i]));
                let mean = values.iter().sum::<f64>() / 3.;
                for x in values {
                    sum += x * x;
                    variation += (x - mean).powi(2);
                }
            }
        }
    }
    let count = (data.len() * width) as f64;
    ((sum / count).sqrt(), (variation / count).sqrt())
}

fn describe(view: usize) -> (String, usize) {
    if view == START {
        return ("Start".into(), 0);
    }
    let index = view - START - 1;
    (
        format!("{:?}", BRANCHES[index / TIMES.len()]),
        TIMES[index % TIMES.len()],
    )
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let (mut model, _, gate) = setup(seed)?;
    let drives = (0..=MARKER)
        .map(|id| model.token_drive(id))
        .collect::<TokenResult<Vec<_>>>()?;
    let data = KINDS
        .into_iter()
        .map(|kind| {
            samples(&mut model, observation(gate), kind, |stream, key, new| {
                checkpoints(stream, &drives, key, new)
            })
        })
        .collect::<TokenResult<Vec<_>>>()?;
    let shared = (0..3)
        .map(|fold| common(&data, fold))
        .collect::<TokenResult<Vec<_>>>()?;
    println!(
        "seed\tkind\tarm\ttick\ttrials\told\tnew\tboth\tfit_old\tfit_new\tfit_both\trms\tspread"
    );
    for (kind, rows) in KINDS.into_iter().zip(&data) {
        for view in START..rows[0].views.len() {
            let (arm, tick) = describe(view);
            println!(
                "{seed}\t{kind}\t{arm}\t{tick}\t{}",
                results(rows, view, &shared)?
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_isolate_old_values_at_identical_suffixes() {
        let mut rows = Vec::new();
        for old in 0..3 {
            for new in 0..3 {
                rows.push(Sample {
                    old,
                    new,
                    fold: 0,
                    views: vec![vec![new as f32], vec![old as f32 - 1.]],
                });
            }
        }
        assert_eq!(distances(&rows, 0).1, 0.);
        let expected = (2_f64 / 3.).sqrt();
        assert_eq!(distances(&rows, 1), (expected, expected));
    }

    #[test]
    fn shared_head_training_range_contains_only_start_and_hold() {
        assert_eq!(describe(START), ("Start".into(), 0));
        for (i, tick) in TIMES.into_iter().enumerate() {
            assert_eq!(describe(START + 1 + i), ("Hold".into(), tick));
        }
        assert_eq!(BRANCHES.last(), Some(&Branch::Fast));
    }
}
