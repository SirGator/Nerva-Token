//! H70-O. Fork one realized write, then score all arms with the same Predict head.
use super::*;
use prediction::{History, Mode};
use revision::Answers;
use std::io::{BufWriter, Write};

#[path = "edge_credit_pair.rs"]
mod pair;

const ARMS: [&str; 5] = ["Predict", "Credit", "Reverse", "RandomA", "RandomB"];
const EVENTS: [&str; 4] = ["Change", "Confirm", "Distractor", "New"];
type Responses = [Answers; ARMS.len()];

#[derive(Default)]
struct Budget {
    steps: usize,
    pairs: usize,
    total: f64,
    moved: f64,
    advantage: f64,
    max_error: f64,
}

impl Budget {
    fn record(&mut self, a: &credit::Allocation) -> TokenResult<()> {
        if !a.max_error.is_finite() || a.max_error > 1e-5 {
            return Err("target or sign budget exceeded".into());
        }
        self.steps += 1;
        self.pairs += a.pairs;
        self.total += a.budget;
        self.moved += a.moved;
        self.advantage += a.advantage;
        self.max_error = self.max_error.max(a.max_error);
        Ok(())
    }
}

#[derive(Default)]
struct Outcome {
    trials: usize,
    before: usize,
    updated: usize,
    preserved: usize,
    revised: usize,
    confirmed: usize,
    ignored: usize,
    selective: usize,
    new_all: usize,
    gained: usize,
    lost: usize,
}

#[derive(Default)]
struct Cell {
    counts: [Outcome; ARMS.len()],
    budgets: [Budget; EVENTS.len()],
}

impl Cell {
    fn observe(
        &mut self,
        original: Answers,
        before: Answers,
        index: usize,
        values: &[Responses; VALUES],
        distractor: Responses,
    ) {
        let mut reference = false;
        for (arm, c) in self.counts.iter_mut().enumerate() {
            let mut updated = true;
            let mut preserved = true;
            for (value, after) in values.iter().enumerate() {
                if value != original[index] {
                    updated &= after[arm][index] == value;
                    preserved &=
                        (0..COPY_WIDTH).all(|i| i == index || after[arm][i] == original[i]);
                }
            }
            let revised = before == original && updated && preserved;
            let confirmed = values[original[index]][arm] == original;
            let ignored = distractor[arm] == original;
            let selective = revised && confirmed && ignored;
            if arm == 0 {
                reference = selective;
            }
            c.trials += 1;
            c.before += usize::from(before == original);
            c.updated += usize::from(updated);
            c.preserved += usize::from(preserved);
            c.revised += usize::from(revised);
            c.confirmed += usize::from(confirmed);
            c.ignored += usize::from(ignored);
            c.selective += usize::from(selective);
            c.gained += usize::from(selective && !reference);
            c.lost += usize::from(!selective && reference);
        }
    }

    fn emit(
        &self,
        seed: u64,
        id: u64,
        delay: usize,
        context: &str,
        audit: &mut impl Write,
    ) -> TokenResult<()> {
        for (arm, c) in ARMS.into_iter().zip(&self.counts) {
            println!(
                "{seed}\t{id}\t{delay}\t{context}\t{arm}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                c.trials,
                c.before,
                c.updated,
                c.preserved,
                c.revised,
                c.confirmed,
                c.ignored,
                c.selective,
                c.new_all,
                c.gained,
                c.lost
            );
        }
        for (event, b) in EVENTS.into_iter().zip(&self.budgets) {
            writeln!(
                audit,
                "{seed}\t{id}\t{delay}\t{context}\t{event}\t{}\t{}\t{}\t{}\t{}\t{}",
                b.steps, b.pairs, b.total, b.moved, b.advantage, b.max_error
            )?;
        }
        Ok(())
    }
}

struct Trial<'a> {
    graph: &'a Graph,
    head: &'a Head,
    restore: bool,
}

impl Trial<'_> {
    fn prefix(
        &self,
        writes: &[usize],
        noise: &[usize],
    ) -> TokenResult<(IterativeExecution, History)> {
        let mut lane = continuous::prefix_lane(self.graph)?;
        let mut history = History::default();
        for &token in writes {
            prediction::step(self.graph, &mut lane, &mut history, token, Mode::Predict)?;
        }
        let saved = self.restore.then(|| history.clone());
        for &token in noise {
            prediction::step(self.graph, &mut lane, &mut history, token, Mode::Predict)?;
        }
        Ok((lane, saved.unwrap_or(history)))
    }

    fn read(&self, lane: &mut IterativeExecution, history: &History) -> TokenResult<Answers> {
        prediction::step(
            self.graph,
            lane,
            &mut history.clone(),
            VOCABULARY - 1,
            Mode::Predict,
        )?;
        let outputs = continuous::responses(self.graph, lane)?;
        Ok(std::array::from_fn(|i| self.head.predict(&outputs[i])))
    }

    fn intervene(
        &self,
        lane: &mut IterativeExecution,
        history: &History,
        token: usize,
        seed: u64,
        budget: &mut Budget,
    ) -> TokenResult<Responses> {
        let mut next = history.clone();
        let allocation = prediction::credit_step(self.graph, lane, &mut next, token, seed)?;
        budget.record(&allocation)?;
        let point = lane.continuous_replay_point()?;
        let mut result = [[0; COPY_WIDTH]; ARMS.len()];
        result[0] = self.read(lane, &next)?;
        for (answers, trace) in result[1..].iter_mut().zip(allocation.traces) {
            lane.restore_continuous_replay_point(&point)?;
            lane.set_synaptic_trace(trace)?;
            *answers = self.read(lane, &next)?;
        }
        Ok(result)
    }

    fn evaluate(
        &self,
        group: &[Vec<usize>; COPY_WIDTH],
        noise: &[usize],
        rng: &mut SplitMix64,
        c: &mut Cell,
    ) -> TokenResult<()> {
        let original: Answers = std::array::from_fn(|i| group[i][FIRST_TARGET + 1]);
        let writes = &group[0][..2 * COPY_WIDTH];
        let (mut lane, history) = self.prefix(writes, noise)?;
        let start = lane.continuous_replay_point()?;
        let before = self.read(&mut lane, &history)?;
        for (index, &old) in original.iter().enumerate() {
            lane.restore_continuous_replay_point(&start)?;
            let mut keyed = history.clone();
            prediction::step(
                self.graph,
                &mut lane,
                &mut keyed,
                VALUES + index,
                Mode::Predict,
            )?;
            let key = lane.continuous_replay_point()?;
            let mut values = [[[0; COPY_WIDTH]; ARMS.len()]; VALUES];
            // Labels only choose the reporting bucket. All tokens use the same intervention.
            for (value, responses) in values.iter_mut().enumerate() {
                lane.restore_continuous_replay_point(&key)?;
                *responses = self.intervene(
                    &mut lane,
                    &keyed,
                    value,
                    rng.next_u64(),
                    &mut c.budgets[usize::from(value == old)],
                )?;
            }
            lane.restore_continuous_replay_point(&key)?;
            let distractor = self.intervene(
                &mut lane,
                &keyed,
                VALUES + (index + 1) % COPY_WIDTH,
                rng.next_u64(),
                &mut c.budgets[2],
            )?;
            c.observe(original, before, index, &values, distractor);
        }
        let (mut add, mut fresh) = self.prefix(&writes[2..], noise)?;
        prediction::step(self.graph, &mut add, &mut fresh, writes[0], Mode::Predict)?;
        let added = self.intervene(
            &mut add,
            &fresh,
            writes[1],
            rng.next_u64(),
            &mut c.budgets[3],
        )?;
        for (counter, answer) in c.counts.iter_mut().zip(added) {
            counter.new_all += usize::from(answer == original);
        }
        Ok(())
    }
}

fn histories() -> impl Iterator<Item = (u64, Vec<usize>)> {
    novelty::histories_for(9201, [3, 4, 6, 5]).filter(|(_, noise)| noise.len() != 16)
}

pub(crate) fn run(
    seed: u64,
    context: &str,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    path: Option<&str>,
) -> TokenResult<()> {
    let restore = match context {
        "Live" => false,
        "Restore" => true,
        _ => return Err("expected Live or Restore".into()),
    };
    let (groups, []) = test.as_chunks::<COPY_WIDTH>() else {
        return Err("incomplete H70-O group".into());
    };
    if groups.len() != 240 || training.len() != TRAIN_END * COPY_WIDTH * COPY_WIDTH {
        return Err("unexpected H70-O split".into());
    }
    let mut graph = continuous::graph_for(seed, "LiveOpen")?;
    graph.write_study = WriteStudy::Prediction(Mode::Predict);
    let gate =
        SynapticWriteGate::new(read::WRITE)?.with_damping(nerva_token::WriteDamping::Depression);
    let plan = diversity::schedule(1, TRAIN_END * COPY_WIDTH);
    let head = joint::train_schedule(&graph, training, gate, joint::LONG, &plan)?;
    let study = Trial {
        graph: &graph,
        head: &head,
        restore,
    };
    let Some(path) = path else {
        return pair::run(&study, seed, context, groups);
    };
    let mut audit = BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        audit,
        "seed\tfiller_seed\tdelay\tcontext\tevent\tsteps\tpairs\tbudget\tmoved\tadvantage\tmax_error"
    )?;
    println!(
        "seed\tfiller_seed\tdelay\tcontext\tarm\ttrials\tbefore_all\tpaired_update\tpaired_preserved\tbefore_and_after\tconfirmed\tignored\tselective\tnew_all\tgained\tlost"
    );
    for (id, noise) in histories() {
        let mut rng = SplitMix64::new((seed << 32) ^ id);
        let mut cell = Cell::default();
        for group in groups {
            study.evaluate(group, &noise, &mut rng, &mut cell)?;
        }
        cell.emit(seed, id, noise.len(), context, &mut audit)?;
        audit.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn nine_unique_histories_outside_training() {
        let inputs: BTreeSet<_> = histories().map(|(_, noise)| noise).collect();
        assert_eq!(inputs.len(), 9);
        for id in diversity::schedule(1, TRAIN_END * COPY_WIDTH) {
            assert!(!inputs.contains(&revision::key_noise(id)));
        }
    }

    #[test]
    fn unshifted_branch_matches_h70_n_in_both_contexts() -> TokenResult<()> {
        let writes = [3, 0, 4, 1, 5, 2, 6, 0];
        let noise = revision::key_noise(9201);
        let mut graph = continuous::graph_for(9101, "LiveOpen")?;
        let gate = SynapticWriteGate::new(read::WRITE)?
            .with_damping(nerva_token::WriteDamping::Depression);
        let rows: Vec<_> = graph
            .drives
            .iter()
            .map(|drive| {
                let mut lane = continuous::prefix_lane(&graph)?;
                lane.run_inference(drive)?;
                Ok(lane.outputs().to_vec())
            })
            .collect::<TokenResult<_>>()?;
        let head = Head::fit(&rows, &[0, 1, 2, 0, 1, 2, 0, 1])?;
        for restore in [false, true] {
            graph.write_study = if restore {
                WriteStudy::RestoreForecast
            } else {
                WriteStudy::Prediction(Mode::Predict)
            };
            let trial = Trial {
                graph: &graph,
                head: &head,
                restore,
            };
            let mut direct = revision::branches(&graph, Some(gate), &writes, &noise)?;
            for value in [0, 1, 2, 4] {
                let expected = direct(&[3, value])?;
                let (mut lane, mut h) = trial.prefix(&writes, &noise)?;
                prediction::step(&graph, &mut lane, &mut h, 3, Mode::Predict)?;
                let mut budget = Budget::default();
                let answers = trial.intervene(&mut lane, &h, value, 41, &mut budget)?;
                assert_eq!(
                    answers[0],
                    std::array::from_fn(|i| head.predict(&expected[i]))
                );
                assert!(budget.moved > 0.0 && budget.advantage > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn paired_outcomes_count_wins_and_losses_separately() {
        let mut c = Cell::default();
        let original = [0, 1, 1, 2];
        let unchanged = [original; ARMS.len()];
        let correct = std::array::from_fn(|v| [[v, 1, 1, 2]; ARMS.len()]);
        let mut bad = unchanged;
        bad[1][3] = 0;
        c.observe(original, original, 0, &correct, bad);
        let mut modified = correct;
        modified[2][0][2] = 0;
        c.observe(original, original, 0, &modified, unchanged);
        assert_eq!((c.counts[0].gained, c.counts[0].lost), (0, 0));
        assert_eq!((c.counts[1].gained, c.counts[1].lost), (1, 1));
        assert_eq!(c.counts[0].updated, 2);
        assert_eq!(c.counts[0].preserved, 1);
    }
}
