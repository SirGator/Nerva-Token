//! H70-F. Fit and score on disjoint sets of complete assignments, using
//! exactly the same pre-update fork and read operation as H70-E.
use super::*;
use revision::Answers;
use std::{collections::BTreeSet, rc::Rc};

pub(super) const TRAIN_NOISE: [u64; COPY_WIDTH] = [731, 733, 739, 743];
pub(super) const VALIDATION_NOISE: [u64; COPY_WIDTH] = [751, 757, 761, 769];
const SHORT: &[usize] = &[0, 16];
pub(super) const LONG: &[usize] = &[0, 16, 64];
const PRIOR: [f32; 4] = [-3.0, 12.0, 0.0, 8.0];

type Arm = (&'static str, SynapticWriteGate, Rc<Head>);
type Group = [Vec<usize>; COPY_WIDTH];

fn answers(group: &Group) -> Answers {
    std::array::from_fn(|i| group[i][FIRST_TARGET + 1])
}

fn changes(original: Answers, allowed: &BTreeSet<Answers>) -> impl Iterator<Item = (usize, usize)> {
    (0..COPY_WIDTH).flat_map(move |index| {
        (0..VALUES).filter_map(move |value| {
            let mut next = original;
            next[index] = value;
            (next != original && allowed.contains(&next)).then_some((index, value))
        })
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Before,
    Updated,
    Preserved,
}

impl Target {
    fn weight(self) -> usize {
        match self {
            Self::Before => 6,
            Self::Updated => 3,
            Self::Preserved => 1,
        }
    }
}

/// Labels and target kinds go only to the training/evaluation callback.
/// Each group contains the four queries of one prefix. Consecutive groups
/// for an assignment rotate the presentation order in ordered_queries.
fn examples(
    graph: &Graph,
    gate: SynapticWriteGate,
    rows: &[Vec<usize>],
    histories: &[Vec<usize>],
    delays: &[usize],
    mut observe: impl FnMut(usize, Target, &[f32], usize),
) -> TokenResult<()> {
    let (groups, []) = rows.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-F prefix".into());
    };
    if histories.is_empty() {
        return Err("missing filler histories".into());
    }
    let longest = delays.iter().copied().max().ok_or("missing delays")?;
    for history in histories {
        if history.is_empty() || history.len() < longest {
            return Err("empty or incomplete filler history".into());
        }
        if !history
            .iter()
            .all(|key| (VALUES..VALUES + COPY_WIDTH).contains(key))
        {
            return Err("filler histories must contain only keys".into());
        }
    }
    let allowed = groups.iter().map(answers).collect::<BTreeSet<_>>();
    for (number, group) in groups.iter().enumerate() {
        let original = answers(group);
        let noise = &histories[number % histories.len()];
        for (length, &delay) in delays.iter().enumerate() {
            let mut query = revision::branches(
                graph,
                Some(gate),
                &group[0][..2 * COPY_WIDTH],
                &noise[..delay],
            )?;
            for (response, target) in query(&[])?.iter().zip(original) {
                observe(length, Target::Before, response, target);
            }
            for (index, value) in changes(original, &allowed) {
                let responses = query(&[VALUES + index, value])?;
                for (i, response) in responses.iter().enumerate() {
                    if i == index {
                        observe(length, Target::Updated, response, value);
                    } else {
                        observe(length, Target::Preserved, response, original[i]);
                    }
                }
            }
        }
    }
    Ok(())
}

fn train_head(graph: &Graph, rows: &[Vec<usize>], gate: SynapticWriteGate) -> TokenResult<Head> {
    train_lengths(graph, rows, gate, SHORT)
}

pub(super) fn train_lengths(
    graph: &Graph,
    rows: &[Vec<usize>],
    gate: SynapticWriteGate,
    delays: &[usize],
) -> TokenResult<Head> {
    train_schedule(graph, rows, gate, delays, &TRAIN_NOISE)
}

pub(super) fn train_schedule(
    graph: &Graph,
    rows: &[Vec<usize>],
    gate: SynapticWriteGate,
    delays: &[usize],
    noise_seeds: &[u64],
) -> TokenResult<Head> {
    let histories: Vec<_> = noise_seeds
        .iter()
        .copied()
        .map(revision::key_noise)
        .collect();
    train_histories(graph, rows, gate, delays, &histories)
}

pub(super) fn train_histories(
    graph: &Graph,
    rows: &[Vec<usize>],
    gate: SynapticWriteGate,
    delays: &[usize],
    histories: &[Vec<usize>],
) -> TokenResult<Head> {
    let mut features = Vec::new();
    let mut targets = Vec::new();
    examples(
        graph,
        gate,
        rows,
        histories,
        delays,
        |_, kind, row, target| {
            // Repetition also weights the centering and scaling of the ridge fit.
            for _ in 0..kind.weight() {
                features.push(row.to_vec());
                targets.push(target);
            }
        },
    )?;
    Head::fit(&features, &targets)
}

#[derive(Default)]
struct Loss {
    sum: f64,
    count: usize,
}

fn mean_loss(cells: &[[Loss; 3]]) -> TokenResult<f64> {
    if cells.is_empty() {
        return Err("missing delay conditions".into());
    }
    let mut total = 0.0;
    for cell in cells.iter().flatten() {
        if cell.count == 0 || !cell.sum.is_finite() {
            return Err("missing or nonfinite H70-F validation loss".into());
        }
        total += cell.sum / cell.count as f64;
    }
    Ok(total / (3 * cells.len()) as f64)
}

pub(crate) fn fit_loss(
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    validation_loss(
        gate,
        training,
        validation,
        SHORT,
        read::Gates::default(),
        &FIT_SEEDS,
    )
}

pub(super) const FIT_SEEDS: [u64; 2] = [881, 883];

pub(super) fn validation_loss(
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
    delays: &[usize],
    reads: read::Gates,
    seeds: &[u64],
) -> TokenResult<f64> {
    if seeds.is_empty() {
        return Err("missing validation graph seeds".into());
    }
    let mut total = 0.0;
    for &seed in seeds {
        let mut graph = Graph::new(seed)?;
        graph.reads = reads;
        total += score_graph(&graph, gate, training, validation, delays)?;
    }
    Ok(total / seeds.len() as f64)
}

pub(super) fn score_graph(
    graph: &Graph,
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
    delays: &[usize],
) -> TokenResult<f64> {
    let head = train_lengths(graph, training, gate, delays)?;
    let mut cells: Vec<[Loss; 3]> = (0..delays.len()).map(|_| Default::default()).collect();
    examples(
        graph,
        gate,
        validation,
        &VALIDATION_NOISE.map(revision::key_noise),
        delays,
        |length, kind, row, target| {
            let cell = &mut cells[length][kind as usize];
            cell.sum += local::nll(head.scores(row), target);
            cell.count += 1;
        },
    )?;
    mean_loss(&cells)
}

pub(super) fn heads(
    graph: &Graph,
    training: &[Vec<usize>],
    gate: SynapticWriteGate,
) -> TokenResult<Vec<Arm>> {
    let prior = SynapticWriteGate::new(PRIOR)?;
    let [bias, activity, _, _] = gate.coefficients();
    let activity_only = SynapticWriteGate::new([bias, activity, 0.0, 0.0])?;
    let baseline = Rc::new(stream::local_head(graph, training, Some(prior))?);
    let joint = Rc::new(train_head(graph, training, gate)?);
    Ok(vec![
        ("Baseline", prior, Rc::clone(&baseline)),
        (
            "HeadOnly",
            prior,
            Rc::new(train_head(graph, training, prior)?),
        ),
        ("GateOnly", gate, baseline),
        ("Joint", gate, Rc::clone(&joint)),
        (
            "ActivityOnly",
            activity_only,
            Rc::new(train_head(graph, training, activity_only)?),
        ),
        ("Erased", gate, joint),
    ])
}

fn controls(
    graph: &Graph,
    training: &[Vec<usize>],
    gate: SynapticWriteGate,
) -> TokenResult<Vec<Arm>> {
    let half = SynapticWriteGate::new([0.0; 4])?;
    // In the runtime's f32 arithmetic, 1 + exp(-64) rounds to 1.
    let open = SynapticWriteGate::new([64.0, 0.0, 0.0, 0.0])?;
    [
        ("Half", half, SHORT),
        ("Open", open, SHORT),
        ("JointLong", gate, LONG),
        ("OpenLong", open, LONG),
    ]
    .into_iter()
    .map(|(name, rule, delays)| {
        let head = train_lengths(graph, training, rule, delays)?;
        Ok((name, rule, Rc::new(head)))
    })
    .collect()
}

pub(crate) fn run(
    seed: u64,
    fillers: [u64; 2],
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    constant_controls: bool,
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-F test group".into());
    };
    let graph = Graph::new(seed)?;
    println!("{}", revision::HEADER);
    let compare = if constant_controls { controls } else { heads };
    for (arm, rule, head) in compare(&graph, training, gate)? {
        let erased = (arm == "Erased")
            .then(|| revision::erased(&graph, &head, groups))
            .transpose()?;
        for filler in fillers {
            let noise = revision::key_noise(filler);
            for delay in [0, 16, 64] {
                if let Some(control) = &erased {
                    control.print(seed, filler, delay, arm);
                } else {
                    revision::probe(&graph, Some(rule), &head, groups, &noise[..delay])?
                        .print(seed, filler, delay, arm);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_controls_match_explicit_strengths() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        for (bias, strength) in [(0.0, 0.5), (64.0, 1.0)] {
            let rule = SynapticWriteGate::new([bias, 0.0, 0.0, 0.0])?;
            let mut intrinsic = graph.template.spawn(0)?;
            let mut explicit = graph.template.spawn(0)?;
            explicit.set_synaptic_trace_read(true);
            let activity = |lane: &IterativeExecution| {
                lane.outputs()
                    .iter()
                    .map(|s| s.clamp(-1.0, 1.0))
                    .collect::<Vec<_>>()
            };
            for token in [3, 0, 4, 1, 5, 2, 6, 1, 4, 2, 7] {
                stream::local_step(&graph, &mut intrinsic, token, Some(rule))?;
                let before = activity(&explicit);
                explicit.run_inference(&graph.drives[token])?;
                explicit.advance_synaptic_trace(&before, &activity(&explicit), SLOW, strength)?;
                assert_eq!(intrinsic.synaptic_trace(), explicit.synaptic_trace());
                assert_eq!(intrinsic.outputs(), explicit.outputs());
            }
        }
        Ok(())
    }

    #[test]
    fn fit_transitions_never_cross_assignment_splits() {
        let payloads = shuffled_copy_sequences(0);
        let mut seen = BTreeSet::new();
        for (part, expected) in [
            (&payloads[..TRAIN_END], 290),
            (&payloads[TRAIN_END..VALIDATION_END], 24),
            (&payloads[VALIDATION_END..], 16),
        ] {
            let rows = queries(part, false);
            let allowed = rows
                .as_chunks::<COPY_WIDTH>()
                .0
                .iter()
                .map(answers)
                .collect::<BTreeSet<_>>();
            assert_eq!(allowed.len(), part.len());
            assert!(seen.is_disjoint(&allowed));
            let mut count = 0;
            for &original in &allowed {
                for (index, value) in changes(original, &allowed) {
                    let mut next = original;
                    next[index] = value;
                    assert_ne!(original, next);
                    assert!(allowed.contains(&next));
                    count += 1;
                }
            }
            assert_eq!(count, expected);
            seen.extend(allowed);
        }
        assert_eq!(seen.len(), 81);
    }

    #[test]
    fn filler_rotation_preserves_the_training_budget() {
        let rows = queries(&shuffled_copy_sequences(0)[..TRAIN_END], false);
        let (groups, remainder) = rows.as_chunks::<COPY_WIDTH>();
        assert!(remainder.is_empty());
        assert_eq!(groups.len(), 54 * 4);
        let allowed = groups.iter().map(answers).collect::<BTreeSet<_>>();
        let revisions: usize = groups
            .iter()
            .map(|group| changes(answers(group), &allowed).count())
            .sum();
        assert_eq!(revisions, 1_160);
        let before = groups.len() * COPY_WIDTH * Target::Before.weight();
        let after =
            revisions * (Target::Updated.weight() + (COPY_WIDTH - 1) * Target::Preserved.weight());
        assert_eq!(LONG.len() * (before + after), 36_432);
    }

    #[test]
    fn schedules_rotate_per_prefix_and_reject_missing_fillers() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let gate = SynapticWriteGate::new(read::WRITE)?;
        // A single assignment has no admissible revisions.
        let rows = queries(&[vec![0, 1, 2, 0]], false);
        assert!(train_schedule(&graph, &rows, gate, &[16], &[]).is_err());
        for seeds in [&TRAIN_NOISE[..], &TRAIN_NOISE[..3]] {
            let head = train_schedule(&graph, &rows, gate, &[16], seeds)?;
            let mut features = Vec::new();
            let mut targets = Vec::new();
            for (i, group) in rows.as_chunks::<COPY_WIDTH>().0.iter().enumerate() {
                let noise = revision::key_noise(seeds[i % seeds.len()]);
                let writes = &group[0][..2 * COPY_WIDTH];
                let mut branch = revision::branches(&graph, Some(gate), writes, &noise[..16])?;
                for (response, target) in branch(&[])?.iter().zip(answers(group)) {
                    for _ in 0..6 {
                        features.push(response.clone());
                        targets.push(target);
                    }
                }
            }
            let direct = Head::fit(&features, &targets)?;
            for response in features.iter().step_by(6) {
                assert_eq!(head.scores(response), direct.scores(response));
            }
        }
        Ok(())
    }

    #[test]
    fn histories_require_complete_key_sequences_and_valid_unused_suffixes() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let gate = SynapticWriteGate::new(read::WRITE)?;
        let rows = queries(&[vec![0, 1, 2, 0]], false);
        let fit = |delays: &[usize], histories: &[Vec<usize>]| {
            train_histories(&graph, &rows, gate, delays, histories)
        };
        assert!(fit(&[0], &[vec![]]).is_err());
        assert!(fit(&[2, 0], &[vec![3, 4], vec![3]]).is_err());
        for invalid in [VALUES - 1, VALUES + COPY_WIDTH] {
            assert!(fit(&[1], &[vec![3, invalid]]).is_err());
        }
        fit(&[2, 0], &[vec![3, 3], vec![6, 4]])?;
        Ok(())
    }

    #[test]
    fn readout_controls_share_the_frozen_heads_and_keep_rules_separate() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let rows = queries(&[vec![0, 1, 2, 0], vec![1, 1, 2, 0]], false);
        let gate = SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?;
        let arms = heads(&graph, &rows, gate)?;
        let find = |name| arms.iter().find(|(arm, _, _)| *arm == name).unwrap();
        assert!(Rc::ptr_eq(&find("Baseline").2, &find("GateOnly").2));
        assert!(Rc::ptr_eq(&find("Joint").2, &find("Erased").2));
        assert!(!Rc::ptr_eq(&find("HeadOnly").2, &find("Baseline").2));
        assert_eq!(find("HeadOnly").1.coefficients(), PRIOR);
        assert_eq!(find("Baseline").1.coefficients(), PRIOR);
        assert_eq!(find("GateOnly").1.coefficients(), gate.coefficients());
        assert_eq!(find("Joint").1.coefficients(), gate.coefficients());
        assert_eq!(
            find("ActivityOnly").1.coefficients(),
            [-0.5, 12.0, 0.0, 0.0]
        );
        Ok(())
    }

    #[test]
    fn loss_weights_categories_equally_even_when_counts_differ() -> TokenResult<()> {
        let mut cells: [[Loss; 3]; 2] = Default::default();
        assert!(mean_loss(&cells).is_err());
        for (i, cell) in cells.iter_mut().flatten().enumerate() {
            cell.count = i + 1;
            cell.sum = (i * cell.count) as f64;
        }
        assert_eq!(mean_loss(&cells)?, 2.5);
        Ok(())
    }

    #[test]
    fn empty_prefix_filler_and_revision_forks_are_independent() -> TokenResult<()> {
        let graph = Graph::new(881)?;
        let gate = SynapticWriteGate::new(PRIOR)?;
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let mut query = revision::branches(&graph, Some(gate), &writes, &[])?;
        let before = query(&[])?;
        let after = query(&[4, 2])?;
        assert_ne!(before, after);
        assert_eq!(before, query(&[])?);
        let mut tokens = writes.to_vec();
        tokens.extend([4, 2, VOCABULARY - 1]);
        let direct = stream::local_prefix(&graph, &tokens, None, Some(gate))?;
        assert_eq!(
            after,
            graph.read(&direct, direct.synaptic_trace(), &[], true, 4)?
        );
        Ok(())
    }
}
