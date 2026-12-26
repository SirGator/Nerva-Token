//! H70-F. Fit and score on disjoint sets of complete assignments, using
//! exactly the same pre-update fork and read operation as H70-E.
use super::*;
use revision::Answers;
use std::{collections::BTreeSet, rc::Rc};

const TRAIN_NOISE: [u64; COPY_WIDTH] = [731, 733, 739, 743];
const VALIDATION_NOISE: [u64; COPY_WIDTH] = [751, 757, 761, 769];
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
    noise_seeds: [u64; COPY_WIDTH],
    mut observe: impl FnMut(usize, Target, &[f32], usize),
) -> TokenResult<()> {
    let (groups, []) = rows.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-F prefix".into());
    };
    let allowed = groups.iter().map(answers).collect::<BTreeSet<_>>();
    let noises = noise_seeds.map(revision::key_noise);
    for (number, group) in groups.iter().enumerate() {
        let original = answers(group);
        let noise = &noises[number % COPY_WIDTH];
        for (length, delay) in [0, 16].into_iter().enumerate() {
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
    let mut features = Vec::new();
    let mut targets = Vec::new();
    examples(graph, gate, rows, TRAIN_NOISE, |_, kind, row, target| {
        // Repetition also weights the centering and scaling of the ridge fit.
        for _ in 0..kind.weight() {
            features.push(row.to_vec());
            targets.push(target);
        }
    })?;
    Head::fit(&features, &targets)
}

#[derive(Default)]
struct Loss {
    sum: f64,
    count: usize,
}

fn mean_loss(cells: &[[Loss; 3]; 2]) -> TokenResult<f64> {
    let mut total = 0.0;
    for cell in cells.iter().flatten() {
        if cell.count == 0 || !cell.sum.is_finite() {
            return Err("missing or nonfinite H70-F validation loss".into());
        }
        total += cell.sum / cell.count as f64;
    }
    Ok(total / 6.0)
}

pub(crate) fn fit_loss(
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    let mut total = 0.0;
    for seed in [881, 883] {
        let graph = Graph::new(seed)?;
        let head = train_head(&graph, training, gate)?;
        let mut cells: [[Loss; 3]; 2] = Default::default();
        examples(
            &graph,
            gate,
            validation,
            VALIDATION_NOISE,
            |length, kind, row, target| {
                let cell = &mut cells[length][kind as usize];
                cell.sum += local::nll(head.scores(row), target);
                cell.count += 1;
            },
        )?;
        total += mean_loss(&cells)?;
    }
    Ok(total / 2.0)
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

pub(crate) fn run(
    seed: u64,
    fillers: [u64; 2],
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-F test group".into());
    };
    let graph = Graph::new(seed)?;
    println!("{}", revision::HEADER);
    for (arm, rule, head) in heads(&graph, training, gate)? {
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
