//! H70-E: branch before a revision and require both alternative updates
//! to succeed without corrupting any of the other associations.
use super::*;

pub(super) const HEADER: &str = "seed\tfiller_seed\tdelay\tarm\ttrials\tbefore_all\tupdate_correct\told_recalled\tunchanged_correct\tpaired_update\tpaired_preserved\tpaired_all\tbefore_and_after";

pub(super) type Answers = [usize; COPY_WIDTH];

pub(super) fn key_noise(seed: u64) -> Vec<usize> {
    let mut random = SplitMix64::new(seed);
    let mut noise = Vec::new();
    while noise.len() < 64 {
        let mut keys: Vec<_> = (VALUES..VALUES + COPY_WIDTH).collect();
        shuffle(&mut keys, &mut random);
        noise.extend(keys);
    }
    noise
}

#[derive(Default)]
pub(super) struct Counts {
    trials: usize,
    before_all: usize,
    updated: usize,
    old: usize,
    unchanged: usize,
    paired_update: usize,
    paired_preserved: usize,
    paired_all: usize,
    before_and_after: usize,
}

impl Counts {
    fn observe(
        &mut self,
        original: Answers,
        before: Answers,
        mut revise: impl FnMut(usize, usize) -> TokenResult<Answers>,
    ) -> TokenResult<()> {
        for (index, &old) in original.iter().enumerate() {
            let mut updated = true;
            let mut preserved = true;
            for value in (0..VALUES).filter(|&v| v != old) {
                let after = revise(VALUES + index, value)?;
                self.updated += usize::from(after[index] == value);
                self.old += usize::from(after[index] == old);
                updated &= after[index] == value;
                for i in 0..COPY_WIDTH {
                    if i != index {
                        self.unchanged += usize::from(after[i] == original[i]);
                        preserved &= after[i] == original[i];
                    }
                }
            }
            self.trials += 1;
            self.before_all += usize::from(before == original);
            self.paired_update += usize::from(updated);
            self.paired_preserved += usize::from(preserved);
            self.paired_all += usize::from(updated && preserved);
            self.before_and_after += usize::from(before == original && updated && preserved);
        }
        Ok(())
    }

    pub(super) fn print(&self, seed: u64, filler: u64, delay: usize, arm: &str) {
        println!(
            "{seed}\t{filler}\t{delay}\t{arm}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.trials,
            self.before_all,
            self.updated,
            self.old,
            self.unchanged,
            self.paired_update,
            self.paired_preserved,
            self.paired_all,
            self.before_and_after
        );
    }
}

/// All branches start immediately before the optional replacement pair.
/// The marker belongs to the branch, not the shared prefix.
pub(super) fn branches<'a>(
    graph: &'a Graph,
    gate: Option<SynapticWriteGate>,
    writes: &[usize],
    noise: &[usize],
) -> TokenResult<impl FnMut(&[usize]) -> TokenResult<Vec<Vec<f32>>> + 'a> {
    let mut lane = graph.template.spawn(0)?;
    lane.set_synaptic_read_gate(graph.reads.prefix);
    for &token in writes.iter().chain(noise) {
        stream::local_step(graph, &mut lane, token, gate)?;
    }
    let fork = lane.continuous_replay_point()?;
    Ok(move |suffix: &[usize]| {
        lane.restore_continuous_replay_point(&fork)?;
        for &token in suffix.iter().chain([VOCABULARY - 1].iter()) {
            stream::local_step(graph, &mut lane, token, gate)?;
        }
        graph.read(&lane, lane.synaptic_trace(), &[], true, 4)
    })
}

/// An erased read from rest is identical for every branch.
pub(super) fn erased(
    graph: &Graph,
    head: &Head,
    groups: &[[Vec<usize>; COPY_WIDTH]],
) -> TokenResult<Counts> {
    let mut counts = Counts::default();
    let lane = graph.template.spawn(0)?;
    let empty = graph.read(&lane, &[], &[], true, 4)?;
    let prediction = std::array::from_fn(|i| head.predict(&empty[i]));
    for group in groups {
        let original = std::array::from_fn(|i| group[i][FIRST_TARGET + 1]);
        counts.observe(original, prediction, |_, _| Ok(prediction))?;
    }
    Ok(counts)
}

pub(super) fn probe(
    graph: &Graph,
    gate: Option<SynapticWriteGate>,
    head: &Head,
    groups: &[[Vec<usize>; COPY_WIDTH]],
    noise: &[usize],
) -> TokenResult<Counts> {
    let mut counts = Counts::default();
    for group in groups {
        let mut branch = branches(graph, gate, &group[0][..2 * COPY_WIDTH], noise)?;
        let mut query = |suffix: &[usize]| -> TokenResult<Answers> {
            let responses = branch(suffix)?;
            Ok(std::array::from_fn(|i| head.predict(&responses[i])))
        };
        let original = std::array::from_fn(|i| group[i][FIRST_TARGET + 1]);
        counts.observe(original, query(&[])?, |key, value| query(&[key, value]))?;
    }
    Ok(counts)
}

pub(crate) fn run(
    seed: u64,
    gate: SynapticWriteGate,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70 revision group".into());
    };
    let graph = Graph::new(seed)?;
    let [bias, activity, _, _] = gate.coefficients();
    println!("{HEADER}");
    for (arm, rule) in [
        ("Fixed", None),
        ("Learned", Some(gate)),
        (
            "ActivityOnly",
            Some(SynapticWriteGate::new([bias, activity, 0.0, 0.0])?),
        ),
    ] {
        let head = stream::local_head(&graph, training, rule)?;
        let control = (arm == "Learned")
            .then(|| erased(&graph, &head, groups))
            .transpose()?;
        for filler in [911, 919] {
            let noise = key_noise(filler);
            for delay in [0, 16, 64] {
                probe(&graph, rule, &head, groups, &noise[..delay])?
                    .print(seed, filler, delay, arm);
                if let Some(erased) = &control {
                    erased.print(seed, filler, delay, "Erased");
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
    fn revisions_require_two_new_values_and_six_preserved_answers() -> TokenResult<()> {
        let original = [0, 1, 2, 0];
        let mut counts = Counts::default();
        counts.observe(original, original, |key, value| {
            let mut after = original;
            let index = key - VALUES;
            assert_ne!(after[index], value);
            if index != 1 {
                after[index] = value;
            }
            if index == 2 && value == 1 {
                after[0] = 2;
            }
            Ok(after)
        })?;
        assert_eq!((counts.trials, counts.before_all), (4, 4));
        assert_eq!((counts.updated, counts.old, counts.unchanged), (6, 2, 23));
        assert_eq!((counts.paired_update, counts.paired_preserved), (3, 3));
        assert_eq!((counts.paired_all, counts.before_and_after), (2, 2));
        Ok(())
    }

    #[test]
    fn key_noise_has_no_value_tokens_and_is_balanced() {
        for seed in [911, 919] {
            let noise = key_noise(seed);
            assert_eq!(noise.len(), 64);
            for mut block in noise.as_chunks::<COPY_WIDTH>().0.iter().copied() {
                block.sort();
                assert_eq!(block, [3, 4, 5, 6]);
            }
        }
    }
}
