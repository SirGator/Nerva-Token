//! Supervise the existing sigmoid gate on roles, then evaluate without a span mask.

use super::*;
use nerva_token::{RecallCondition, RecallProbe, SplitMix64};

pub(super) const HEADER: &str = "seed\tgate\tfiller_seed\ttask\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\tfirst_correct\tfirst_total\tother_correct\tother_total\tnll";

fn fit_gate(model: &mut TokenModel, train: &[Vec<usize>]) -> TokenResult<AssociativeWriteGate> {
    let short = delayed_rows(train, 0);
    let long = long_delay_rows(train, 16, LongRecall::Varied);
    let mut samples = Vec::new();
    for (a, b) in short.iter().zip(&long) {
        for sequence in [a, b] {
            model.reset_state()?;
            for (position, &token) in sequence[..sequence.len() - 1].iter().enumerate() {
                let features = model.forward(token)?.features;
                let label = f32::from(position < 2 * COPY_WIDTH && position % 2 == 1);
                let rate = 0.1 / (1.0 + features.iter().map(|x| x * x).sum::<f32>());
                samples.push((features, label, rate));
            }
        }
    }
    let mut gate = AssociativeWriteGate {
        weights: vec![0.0; model.config().readout_width],
        bias: 0.0,
    };
    for _ in 0..12 {
        for (features, label, rate) in &samples {
            let update = rate * (label - gate.write_strength(features)?);
            for (weight, x) in gate.weights.iter_mut().zip(features) {
                *weight += update * x;
            }
            gate.bias += update;
        }
    }
    Ok(gate)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Task {
    Immediate,
    Keys,
    Values,
    Update,
}

fn distractors(task: Task, seed: u64) -> Vec<usize> {
    if task == Task::Immediate {
        return Vec::new();
    }
    let (start, width) = if task == Task::Values {
        (0, VALUES)
    } else {
        (VALUES, COPY_WIDTH)
    };
    let mut rng = SplitMix64::new(seed);
    let mut tokens = Vec::with_capacity(1024);
    while tokens.len() < 1024 {
        let mut block: Vec<_> = (start..start + width).collect();
        for index in (1..block.len()).rev() {
            let other = (rng.next_u64() % (index as u64 + 1)) as usize;
            block.swap(index, other);
        }
        tokens.extend(block);
    }
    tokens.truncate(1024);
    tokens
}

fn trial(writes: &[usize], filler: &[usize], task: Task) -> (Vec<usize>, [usize; COPY_WIDTH]) {
    let mut prefix = writes.to_vec();
    let mut targets = [0; COPY_WIDTH];
    for pair in writes.chunks_exact(2) {
        targets[pair[0] - VALUES] = pair[1];
    }
    prefix.extend_from_slice(filler);
    if task == Task::Update {
        targets[0] = (targets[0] + 1) % VALUES;
        prefix.extend([VALUES, targets[0]]);
    }
    prefix.push(VOCABULARY - 1);
    (prefix, targets)
}

fn evaluate(
    probe: &RecallProbe<'_>,
    orders: &[Vec<usize>],
    task: Task,
    model_seed: u64,
    gate: &str,
    filler_seed: u64,
) -> TokenResult<()> {
    let filler = distractors(task, filler_seed);
    let queries = std::array::from_fn::<_, COPY_WIDTH, _>(|i| VOCABULARY + i);
    let mut expected = orders.to_vec();
    let mut hits = Vec::new();
    let mut loss = 0.0;
    for group in expected.chunks_exact_mut(COPY_WIDTH) {
        let (prefix, targets) = trial(&group[0][..2 * COPY_WIDTH], &filler, task);
        // All tokens after the first use the preceding features, independent
        // of position, token identity or the location of the recall target.
        let mut previous = vec![true; prefix.len()];
        previous[0] = false;
        let scores = probe
            .evaluate(&prefix, &previous, prefix.len()..prefix.len(), &queries)?
            .into_iter()
            .find(|row| row.condition == RecallCondition::ResetReadOnly)
            .ok_or("missing read-only reset")?;
        for (index, row) in group.iter_mut().enumerate() {
            assert_eq!(row[FIRST_TARGET], VALUES + index);
            row[FIRST_TARGET + 1] = targets[index];
            let (prediction, nll) = scores.score(index, targets[index])?;
            hits.push(prediction == targets[index]);
            loss += f64::from(nll);
        }
    }
    let (query_correct, query_pairs) = contrastive_pairs(&expected, &hits);
    // In the update arm, changing key 0 changes both its initial and late
    // value. Restrict single-write contrasts there to the other three keys.
    let substitutions = h70::write_pairs(orders)
        .into_iter()
        .filter(|&(a, _)| task != Task::Update || orders[a][FIRST_TARGET] != VALUES)
        .collect::<Vec<_>>();
    let write_correct = substitutions
        .iter()
        .filter(|&&(a, b)| hits[a] && hits[b])
        .count();
    let correct = hits.iter().filter(|&&hit| hit).count();
    let first = hits.iter().step_by(COPY_WIDTH).filter(|&&hit| hit).count();
    let first_total = hits.len() / COPY_WIDTH;
    println!(
        "{model_seed}\t{gate}\t{filler_seed}\t{task:?}\t{correct}\t{}\t{query_correct}\t{query_pairs}\t{write_correct}\t{}\t{first}\t{first_total}\t{}\t{}\t{:.9}",
        hits.len(),
        substitutions.len(),
        correct - first,
        hits.len() - first_total,
        loss / hits.len() as f64
    );
    Ok(())
}

pub(super) fn run(
    model: &mut TokenModel,
    memory: &AddressedAssociativeReadout,
    train: &[Vec<usize>],
    orders: &[Vec<usize>],
    seed: u64,
) -> TokenResult<()> {
    let fitted = fit_gate(model, train)?;
    let mut sharp = fitted.clone();
    sharp.bias *= 4.0;
    for weight in &mut sharp.weights {
        *weight *= 4.0;
    }
    for (name, gate) in [
        ("original", memory.gate.clone()),
        ("role", Some(fitted)),
        ("sharp", Some(sharp)),
    ] {
        let readout = AddressedAssociativeReadout {
            gate,
            ..memory.clone()
        };
        let probe = RecallProbe::new(model, &readout)?;
        evaluate(&probe, orders, Task::Immediate, seed, name, 0)?;
        for filler_seed in [501, 503] {
            for task in [Task::Keys, Task::Values, Task::Update] {
                evaluate(&probe, orders, task, seed, name, filler_seed)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_changes_only_key_zero_after_the_same_filler() {
        let writes = [6, 2, 4, 0, 3, 2, 5, 1];
        let keys = distractors(Task::Keys, 501);
        assert_eq!(keys, distractors(Task::Update, 501));
        assert_eq!(keys.len(), 1024);
        let (prefix, original) = trial(&writes, &keys, Task::Keys);
        let (update, changed) = trial(&writes, &keys, Task::Update);
        assert_eq!(original, [2, 0, 1, 2]);
        assert_eq!(changed, [0, 0, 1, 2]);
        assert_eq!(&prefix[..prefix.len() - 1], &update[..update.len() - 3]);
        assert_eq!(&update[update.len() - 3..], &[3, 0, 7]);
    }
}
