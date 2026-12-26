//! Exploratory single-pair intervention at an actual replacement.
use super::*;

#[derive(Default)]
struct Tally {
    trials: usize,
    skipped: usize,
    delta: f64,
    gap: [f64; 2],
    margin: [f64; 2],
    spare: [f64; 2],
    wins: [usize; 2],
    ties: [usize; 2],
    better: usize,
    equal: usize,
    gained: [usize; 2],
    lost: [usize; 2],
    max_error: f64,
}

fn margin(scores: [f64; VALUES], target: usize) -> f64 {
    scores[target]
        - scores
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != target)
            .map(|(_, x)| x)
            .fold(f64::NEG_INFINITY, f64::max)
}

fn evaluate(
    trial: &Trial,
    lane: &mut IterativeExecution,
    history: &History,
    expected: Answers,
    index: usize,
    seed: u64,
    t: &mut Tally,
) -> TokenResult<()> {
    let mut next = history.clone();
    let edges = prediction::recorded_step(trial.graph, lane, &mut next, expected[index])?;
    let Some(choice) = credit::isolate(&edges, lane.edges().rows(), seed) else {
        t.skipped += 1;
        return Ok(());
    };
    if choice.max_error > 1e-5 {
        return Err("single-pair budget exceeded".into());
    }
    t.trials += 1;
    t.delta += choice.delta;
    t.max_error = t.max_error.max(choice.max_error);
    let point = lane.continuous_replay_point()?;
    let mut effects = [0.0; 2];
    for (pair, arms) in choice.traces.into_iter().enumerate() {
        t.gap[pair] += choice.gaps[pair];
        let mut hit = [false; 2];
        let mut spare = 0.0;
        for (arm, trace) in arms.into_iter().enumerate() {
            lane.restore_continuous_replay_point(&point)?;
            lane.set_synaptic_trace(trace)?;
            prediction::step(
                trial.graph,
                lane,
                &mut next.clone(),
                VOCABULARY - 1,
                Mode::Predict,
            )?;
            let answers = continuous::responses(trial.graph, lane)?;
            let sign = if arm == 0 { 1.0 } else { -1.0 };
            for (key, row) in answers.iter().enumerate() {
                let m = margin(trial.head.scores(row), expected[key]);
                if key == index {
                    effects[pair] += sign * m;
                    hit[arm] = trial.head.predict(row) == expected[key];
                } else {
                    spare += sign * m;
                }
            }
        }
        t.margin[pair] += effects[pair];
        t.spare[pair] += spare / (COPY_WIDTH - 1) as f64;
        t.wins[pair] += usize::from(effects[pair] > 0.0);
        t.ties[pair] += usize::from(effects[pair] == 0.0);
        t.gained[pair] += usize::from(hit[0] && !hit[1]);
        t.lost[pair] += usize::from(hit[1] && !hit[0]);
    }
    t.better += usize::from(effects[0] > effects[1]);
    t.equal += usize::from(effects[0] == effects[1]);
    Ok(())
}

pub(super) fn run(
    trial: &Trial,
    seed: u64,
    context: &str,
    groups: &[[Vec<usize>; COPY_WIDTH]],
) -> TokenResult<()> {
    println!(
        "seed\tfiller_seed\tdelay\tcontext\ttrials\tskipped\tdelta\ttop_gap\tother_gap\ttop_margin\tother_margin\ttop_wins\ttop_ties\tother_wins\tother_ties\ttop_better\tequal\ttop_spare\tother_spare\ttop_gained\ttop_lost\tother_gained\tother_lost\tmax_error"
    );
    for (id, noise) in histories().filter(|(_, n)| n.len() == 64) {
        let mut rng = SplitMix64::new((seed << 32) ^ id ^ 0x70_0f);
        let mut t = Tally::default();
        for group in groups {
            let original: Answers = std::array::from_fn(|i| group[i][FIRST_TARGET + 1]);
            let (mut lane, history) = trial.prefix(&group[0][..2 * COPY_WIDTH], &noise)?;
            let start = lane.continuous_replay_point()?;
            for (index, &old) in original.iter().enumerate() {
                lane.restore_continuous_replay_point(&start)?;
                let mut keyed = history.clone();
                prediction::step(
                    trial.graph,
                    &mut lane,
                    &mut keyed,
                    VALUES + index,
                    Mode::Predict,
                )?;
                let key = lane.continuous_replay_point()?;
                for value in (0..VALUES).filter(|&v| v != old) {
                    let mut expected = original;
                    expected[index] = value;
                    lane.restore_continuous_replay_point(&key)?;
                    evaluate(
                        trial,
                        &mut lane,
                        &keyed,
                        expected,
                        index,
                        rng.next_u64(),
                        &mut t,
                    )?;
                }
            }
        }
        println!(
            "{seed}\t{id}\t64\t{context}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            t.trials,
            t.skipped,
            t.delta,
            t.gap[0],
            t.gap[1],
            t.margin[0],
            t.margin[1],
            t.wins[0],
            t.ties[0],
            t.wins[1],
            t.ties[1],
            t.better,
            t.equal,
            t.spare[0],
            t.spare[1],
            t.gained[0],
            t.lost[0],
            t.gained[1],
            t.lost[1],
            t.max_error
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compares_against_strongest_other_value() {
        assert_eq!(margin([-0.5, -1.0, -0.75], 0), 0.25);
        assert_eq!(margin([2.0, 2.0, 1.0], 1), 0.0);
        assert_eq!(margin([2.0, 3.0, 1.0], 2), -2.0);
    }
}
