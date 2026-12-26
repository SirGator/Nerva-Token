//! Exploratory H70-J diagnostic: fit equal-size probes on one interference
//! history, then test every probe on exactly the same neuronal responses.
use super::*;

struct Observations {
    responses: Vec<Vec<f32>>,
    targets: Vec<usize>,
}

fn observe(
    graph: &Graph,
    gate: SynapticWriteGate,
    rows: &[Vec<usize>],
    noise: &[usize],
) -> TokenResult<Observations> {
    let (groups, []) = rows.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-J probe group".into());
    };
    let mut responses = Vec::with_capacity(rows.len());
    let mut targets = Vec::with_capacity(rows.len());
    for group in groups {
        let mut branch = revision::branches(graph, Some(gate), &group[0][..2 * COPY_WIDTH], noise)?;
        responses.extend(branch(&[])?);
        targets.extend(group.iter().map(|query| query[FIRST_TARGET + 1]));
    }
    Ok(Observations { responses, targets })
}

pub(crate) fn run(
    seed: u64,
    arm: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    if !matches!(arm, "Open" | "Prefix") {
        return Err("expected Open or Prefix for H70-J cross probe".into());
    }
    let graph = continuous::graph_for(seed, arm)?;
    let gate = SynapticWriteGate::new(read::WRITE)?;
    let mut heads = Vec::new();
    for train_filler in [0].into_iter().chain(continuous::FILLERS) {
        let noise = if train_filler == 0 {
            Vec::new()
        } else {
            revision::key_noise(train_filler)
        };
        let sample = observe(&graph, gate, training, &noise)?;
        heads.push((train_filler, Head::fit(&sample.responses, &sample.targets)?));
    }
    println!("seed\tprefix\ttrain_filler\tfiller_seed\ttrials\tall_correct\tcorrect");
    for filler in continuous::FILLERS {
        let sample = observe(&graph, gate, test, &revision::key_noise(filler))?;
        let trials = sample.targets.len() / COPY_WIDTH;
        for (train_filler, head) in &heads {
            let hits: Vec<_> = sample
                .responses
                .iter()
                .zip(&sample.targets)
                .map(|(row, &target)| head.predict(row) == target)
                .collect();
            let all = hits
                .as_chunks::<COPY_WIDTH>()
                .0
                .iter()
                .filter(|group| group.iter().all(|&x| x))
                .count();
            let correct = hits.iter().filter(|&&x| x).count();
            println!("{seed}\t{arm}\t{train_filler}\t{filler}\t{trials}\t{all}\t{correct}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_responses_do_not_use_the_answer_tokens() -> TokenResult<()> {
        let graph = continuous::graph_for(2001, "Prefix")?;
        let gate = SynapticWriteGate::new(read::WRITE)?;
        let mut rows = queries(&[vec![1, 0, 0, 2]], false);
        let noise = revision::key_noise(2103);
        let regular = observe(&graph, gate, &rows, &noise)?;
        assert_eq!(regular.responses.len(), rows.len());
        assert_eq!(regular.targets, [1, 0, 0, 2].repeat(COPY_WIDTH));
        for row in &mut rows {
            row[FIRST_TARGET + 1] = (row[FIRST_TARGET + 1] + 1) % VALUES;
        }
        let relabeled = observe(&graph, gate, &rows, &noise)?;
        assert_ne!(regular.targets, relabeled.targets);
        assert_eq!(regular.responses, relabeled.responses);
        assert_ne!(
            regular.responses,
            observe(&graph, gate, &rows, &[])?.responses
        );
        Ok(())
    }
}
