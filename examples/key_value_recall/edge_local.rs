//! H70-D. The optimizer sees only the mean validation loss. The write
//! mechanism sees the same four parameters at every token in every task.
use super::*;

const START: [f32; 4] = [-3.0, 8.0, 0.0, 0.0];

#[derive(Clone, Copy, Debug)]
pub(super) enum Task {
    Now,
    Delay16,
    Delay64,
    Delay1024,
    Late64,
}

impl Task {
    pub(super) fn prefix(self, writes: &[usize], noise: &[usize]) -> (Vec<usize>, Option<usize>) {
        let delay = match self {
            Self::Now => 0,
            Self::Delay16 => 16,
            Self::Delay64 | Self::Late64 => 64,
            Self::Delay1024 => 1024,
        };
        let noise = &noise[..delay];
        let mut tokens = if matches!(self, Self::Late64) {
            [noise, writes].concat()
        } else {
            [writes, noise].concat()
        };
        tokens.push(VOCABULARY - 1);
        let reset = matches!(self, Self::Delay1024).then_some(writes.len() + 512);
        (tokens, reset)
    }
}

pub(super) fn nll(scores: [f64; VALUES], target: usize) -> f64 {
    let peak = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let sum = scores
        .into_iter()
        .map(|x| (4.0 * (x - peak)).exp())
        .sum::<f64>();
    sum.ln() + 4.0 * (peak - scores[target])
}

struct Outcome {
    hits: Vec<bool>,
    loss: f64,
}

fn evaluate(
    graph: &Graph,
    rows: &[Vec<usize>],
    noise: &[usize],
    task: Task,
    gate: Option<SynapticWriteGate>,
    head: &Head,
    erased: bool,
) -> TokenResult<Outcome> {
    let (groups, []) = rows.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 query group".into());
    };
    let mut hits = Vec::with_capacity(rows.len());
    let mut loss = 0.0;
    for group in groups {
        let (tokens, reset) = task.prefix(&group[0][..2 * COPY_WIDTH], noise);
        let lane = stream::local_prefix(graph, &tokens, reset, gate)?;
        let trace = if erased {
            &[][..]
        } else {
            lane.synaptic_trace()
        };
        let responses = graph.read(&lane, trace, &[], true, 4)?;
        for (row, response) in group.iter().zip(responses) {
            let target = row[FIRST_TARGET + 1];
            hits.push(head.predict(&response) == target);
            loss += nll(head.scores(&response), target);
        }
    }
    Ok(Outcome {
        hits,
        loss: loss / rows.len() as f64,
    })
}

pub(crate) fn fit_loss(
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    validation: &[Vec<usize>],
) -> TokenResult<f64> {
    let noise = filler(64, 719);
    let mut total = 0.0;
    let mut count = 0;
    for seed in [881, 883] {
        let graph = Graph::new(seed)?;
        let head = stream::local_head(&graph, training, Some(gate))?;
        for task in [Task::Now, Task::Delay16, Task::Delay64] {
            total += evaluate(&graph, validation, &noise, task, Some(gate), &head, false)?.loss;
            count += 1;
        }
    }
    Ok(total / f64::from(count))
}

pub(crate) fn run(
    seed: u64,
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let graph = Graph::new(seed)?;
    let [bias, activity, _, _] = gate.coefficients();
    let pairs = addresses::h70::write_pairs(test);
    println!(
        "seed\tfiller_seed\ttask\tarm\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\tnll"
    );
    for (arm, rule) in [
        ("Fixed", None),
        ("Initial", Some(SynapticWriteGate::new(START)?)),
        ("Learned", Some(gate)),
        (
            "ActivityOnly",
            Some(SynapticWriteGate::new([bias, activity, 0.0, 0.0])?),
        ),
    ] {
        let head = stream::local_head(&graph, training, rule)?;
        // From rest with the trace removed every prefix gives the same
        // four responses. Reuse this one negative control for the same head.
        let erased = if arm == "Learned" {
            Some(evaluate(&graph, test, &[], Task::Now, rule, &head, true)?)
        } else {
            None
        };
        for filler_seed in [901, 907] {
            let noise = filler(1024, filler_seed);
            for task in [
                Task::Now,
                Task::Delay16,
                Task::Delay64,
                Task::Delay1024,
                Task::Late64,
            ] {
                let current = evaluate(&graph, test, &noise, task, rule, &head, false)?;
                let print_row = |arm: &str, outcome: &Outcome| {
                    let hits = &outcome.hits;
                    let correct = hits.iter().filter(|&&hit| hit).count();
                    let (qc, qp) = contrastive_pairs(test, hits);
                    let wc = pairs.iter().filter(|&&(a, b)| hits[a] && hits[b]).count();
                    println!(
                        "{seed}\t{filler_seed}\t{task:?}\t{arm}\t{correct}\t{}\t{qc}\t{qp}\t{wc}\t{}\t{:.12}",
                        hits.len(),
                        pairs.len(),
                        outcome.loss
                    );
                };
                print_row(arm, &current);
                if let Some(erased) = &erased {
                    print_row("Erased", erased);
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
    fn loss_is_stable_and_uses_the_correct_target() {
        assert_eq!(nll([1e5; VALUES], 2), 3.0_f64.ln());
        assert_eq!(nll([-1e5, 1e5, 0.0], 0), 8e5);
        assert!(nll([0.0, 1.0, 0.0], 1) < nll([0.0, 1.0, 0.0], 2));
    }

    #[test]
    fn early_and_late_differ_only_in_position_of_the_same_payload() {
        let writes = [3, 0, 4, 1, 5, 2, 6, 1];
        let noise = filler(1024, 901);
        let (early, _) = Task::Delay64.prefix(&writes, &noise);
        let (late, _) = Task::Late64.prefix(&writes, &noise);
        assert_eq!(&early[..8], &late[64..72]);
        assert_eq!(&late[..64], &early[8..72]);
        assert_eq!(late.last(), early.last());
        let (long, reset) = Task::Delay1024.prefix(&writes, &noise);
        assert_eq!(&long[8..1032], &noise);
        assert_eq!(reset, Some(520));
    }
}
