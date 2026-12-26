//! H70-M. Continuous writes with paired changes and no-change controls.
use super::*;
use nerva_token::WriteDamping;
use revision::Answers;

#[derive(Default)]
struct Counts {
    trials: usize,
    before_all: usize,
    paired_update: usize,
    paired_preserved: usize,
    before_and_after: usize,
    confirmed: usize,
    ignored: usize,
    selective: usize,
    new_all: usize,
}

impl Counts {
    fn observe(
        &mut self,
        original: Answers,
        mut ask: impl FnMut(&[usize]) -> TokenResult<Answers>,
    ) -> TokenResult<()> {
        let before = ask(&[])? == original;
        for (index, &old) in original.iter().enumerate() {
            let key = VALUES + index;
            let mut updated = true;
            let mut preserved = true;
            for value in (0..VALUES).filter(|&v| v != old) {
                let after = ask(&[key, value])?;
                updated &= after[index] == value;
                preserved &= (0..COPY_WIDTH).all(|i| i == index || after[i] == original[i]);
            }
            let revised = before && updated && preserved;
            let confirmed = ask(&[key, old])? == original;
            let ignored = ask(&[key, VALUES + (index + 1) % COPY_WIDTH])? == original;
            self.trials += 1;
            self.before_all += usize::from(before);
            self.paired_update += usize::from(updated);
            self.paired_preserved += usize::from(preserved);
            self.before_and_after += usize::from(revised);
            self.confirmed += usize::from(confirmed);
            self.ignored += usize::from(ignored);
            self.selective += usize::from(revised && confirmed && ignored);
        }
        Ok(())
    }
}

fn configure(graph: &mut Graph, arm: &str) -> TokenResult<SynapticWriteGate> {
    let gate = SynapticWriteGate::new(read::WRITE)?;
    graph.pattern_mode = match arm {
        "Off" | "Shadow" => None,
        "Pattern" => Some(pattern::Mode::Pattern),
        "Matched" => Some(pattern::Mode::Matched),
        _ => return Err("expected Off, Shadow, Pattern or Matched".into()),
    };
    Ok(if arm == "Off" {
        gate
    } else {
        gate.with_damping(WriteDamping::Depression)
    })
}

pub(crate) fn run(
    seed: u64,
    arm: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-M test group".into());
    };
    if training.len() != TRAIN_END * COPY_WIDTH * COPY_WIDTH || groups.len() != 240 {
        return Err("unexpected H70-M split".into());
    }
    let mut graph = continuous::graph_for(seed, "LiveOpen")?;
    let gate = configure(&mut graph, arm)?;
    let plan = diversity::schedule(1, TRAIN_END * COPY_WIDTH);
    let head = joint::train_schedule(&graph, training, gate, joint::LONG, &plan)?;
    let predict =
        |outputs: &[Vec<f32>]| -> Answers { std::array::from_fn(|i| head.predict(&outputs[i])) };
    println!(
        "seed\tfiller_seed\tdelay\tarm\ttrials\tbefore_all\tpaired_update\tpaired_preserved\tbefore_and_after\tconfirmed\tignored\tselective\tnew_all"
    );
    for (id, noise) in novelty::histories() {
        let mut c = Counts::default();
        for group in groups {
            let original = std::array::from_fn(|i| group[i][FIRST_TARGET + 1]);
            let writes = &group[0][..2 * COPY_WIDTH];
            let mut branch = revision::branches(&graph, Some(gate), writes, &noise)?;
            c.observe(original, |suffix| Ok(predict(&branch(suffix)?)))?;
            // A separate history omits the first pair and inserts it only at the end.
            let mut add = revision::branches(&graph, Some(gate), &writes[2..], &noise)?;
            c.new_all += usize::from(predict(&add(&writes[..2])?) == original);
        }
        println!(
            "{seed}\t{id}\t{}\t{arm}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            noise.len(),
            c.trials,
            c.before_all,
            c.paired_update,
            c.paired_preserved,
            c.before_and_after,
            c.confirmed,
            c.ignored,
            c.selective,
            c.new_all
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_twenty_answers_count() -> TokenResult<()> {
        let mut c = Counts::default();
        let original = [0, 1, 1, 2];
        c.observe(original, |suffix| {
            let mut out = original;
            if let &[key, t] = suffix {
                if t < VALUES {
                    out[key - VALUES] = t;
                }
                // Independent failures of bystander, confirmation and distractor.
                if matches!((key, t), (3, 2) | (4, 1) | (5, 6)) {
                    out[3] = 0;
                }
            }
            Ok(out)
        })?;
        assert_eq!(
            (c.trials, c.before_all, c.paired_update, c.paired_preserved),
            (4, 4, 4, 3)
        );
        assert_eq!(
            (c.before_and_after, c.confirmed, c.ignored, c.selective),
            (3, 3, 3, 1)
        );
        Ok(())
    }

    #[test]
    fn branches_restore_adaptation_and_refractory_state() -> TokenResult<()> {
        for arm in ["Shadow", "Pattern", "Matched"] {
            let mut graph = continuous::graph_for(7101, "LiveOpen")?;
            let gate = configure(&mut graph, arm)?;
            let mode = graph.pattern_mode.unwrap_or(pattern::Mode::Shadow);
            let writes = [3, 0, 4, 1, 5, 1, 6, 2];
            let noise = [6, 4, 5, 3];
            let mut ask = revision::branches(&graph, Some(gate), &writes, &noise)?;
            for suffix in [&[3, 1][..], &[3, 4], &[], &[3, 0], &[3, 1]] {
                let mut lane = continuous::prefix_lane(&graph)?;
                let mut history = pattern::History::default();
                for token in writes
                    .into_iter()
                    .chain(noise)
                    .chain(suffix.iter().copied())
                    .chain([VOCABULARY - 1])
                {
                    pattern::step(&graph, &mut lane, &mut history, token, mode)?;
                }
                assert_eq!(ask(suffix)?, continuous::responses(&graph, &lane)?);
            }
        }
        Ok(())
    }
}
