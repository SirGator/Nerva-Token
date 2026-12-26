//! Role decisions from graph activity. Reference labels are confined to
//! fitting, the protected control and scoring.

use super::*;

const KEY: usize = 0;
const VALUE: usize = 1;
const OTHER: usize = 2;
const MARKER: usize = VOCABULARY - 1;
const LENGTH: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Task {
    Keys,
    Values,
    Mixed,
    Interleaved,
    Ambiguous,
}

fn train_roles(graph: &Graph, rows: &[Vec<usize>]) -> TokenResult<Head> {
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for row in rows.iter().step_by(COPY_WIDTH) {
        let mut lane = graph.template.spawn(0)?;
        for (index, &token) in row[..FIRST_TARGET].iter().enumerate() {
            lane.run_inference(&graph.drives[token])?;
            features.push(lane.outputs().to_vec());
            labels.push(if index == 2 * COPY_WIDTH {
                OTHER
            } else {
                index % 2
            });
        }
    }
    Head::fit(&features, &labels)
}

fn stream(writes: &[usize], task: Task, seed: u64) -> (Vec<usize>, Vec<bool>) {
    let (first, last) = match task {
        Task::Keys => (VALUES, MARKER),
        Task::Values => (0, VALUES),
        _ => (0, MARKER),
    };
    let mut random = SplitMix64::new(seed);
    let mut noise = Vec::new();
    while noise.len() < LENGTH {
        let mut block: Vec<_> = (first..last).collect();
        shuffle(&mut block, &mut random);
        noise.extend(block);
    }
    let offsets = if task == Task::Interleaved {
        [32, 96, 192, 320]
    } else {
        [0; COPY_WIDTH]
    };
    let mut tokens = Vec::new();
    let mut writes_at = Vec::new();
    for (index, &token) in noise.iter().take(LENGTH).enumerate() {
        for (slot, &offset) in offsets.iter().enumerate() {
            if index == offset {
                tokens.extend_from_slice(&writes[2 * slot..2 * slot + 2]);
                writes_at.extend([false, true]);
            }
        }
        let after_key = tokens.last().is_some_and(|t| (VALUES..MARKER).contains(t));
        let blocked = task != Task::Ambiguous && after_key && token < VALUES;
        tokens.push(if blocked { MARKER } else { token });
        writes_at.push(false);
    }
    tokens.push(MARKER);
    writes_at.push(false);
    (tokens, writes_at)
}

#[derive(Clone)]
struct Trace {
    values: Vec<f32>,
    retention: f32,
    hits: usize,
    false_writes: usize,
}

impl Trace {
    fn new(edges: usize, retention: f32) -> Self {
        Self {
            values: vec![0.0; edges],
            retention,
            hits: 0,
            false_writes: 0,
        }
    }

    fn advance(&mut self, write: bool, target: bool, change: &[f32]) {
        if write {
            self.hits += usize::from(target);
            self.false_writes += usize::from(!target);
            for (s, &delta) in self.values.iter_mut().zip(change) {
                *s = update(*s, self.retention, delta);
            }
        } else if self.retention < 1.0 {
            for s in &mut self.values {
                *s *= self.retention;
            }
        }
    }
}

#[derive(Default)]
struct ResultRow {
    hits: Vec<bool>,
    writes: usize,
    false_writes: usize,
}

fn evaluate(
    graph: &Graph,
    roles: &Head,
    head: &Head,
    group: &[Vec<usize>],
    tokens: &[usize],
    labels: &[bool],
    results: &mut BTreeMap<&'static str, ResultRow>,
) -> TokenResult<()> {
    let mut lane = graph.template.spawn(0)?;
    let edges = lane.edges().len();
    let mut protected = Trace::new(edges, SLOW);
    let mut values = Trace::new(edges, SLOW);
    let mut pair = Trace::new(edges, SLOW);
    let mut unit = Trace::new(edges, 1.0);
    let mut previous = vec![0.0; lane.edges().rows()];
    let mut last_role = OTHER;
    let mut changes = vec![0.0; edges];
    // All four insertions precede token 512 in every task.
    let boundary = LENGTH / 2 + 2 * COPY_WIDTH;
    let mut continuous = None;
    for (index, (&token, &target)) in tokens.iter().zip(labels).enumerate() {
        if index == boundary {
            let advanced = graph
                .template
                .spawn_from_replay(&lane.continuous_replay_point()?)?;
            continuous = Some((advanced, pair.clone(), previous.clone(), last_role));
            lane.reset()?;
            previous.fill(0.0);
            last_role = OTHER;
        }
        if let Some((running, trace, pre, role)) = &mut continuous {
            running.run_inference(&graph.drives[token])?;
            let now = roles.predict(running.outputs());
            let current = graph.standard.activity(running.outputs());
            let write = *role == KEY && now == VALUE;
            if write {
                for (i, change) in changes.iter_mut().enumerate() {
                    *change = local_change(running.edges(), i, pre, &current);
                }
            }
            trace.advance(write, target, &changes);
            *role = now;
            *pre = current;
        }
        lane.run_inference(&graph.drives[token])?;
        let role = roles.predict(lane.outputs());
        let current = graph.standard.activity(lane.outputs());
        let value = role == VALUE;
        let both = value && last_role == KEY;
        if target || value {
            for (i, change) in changes.iter_mut().enumerate() {
                *change = local_change(lane.edges(), i, &previous, &current);
            }
        }
        protected.advance(target, target, &changes);
        values.advance(value, target, &changes);
        pair.advance(both, target, &changes);
        unit.advance(both, target, &changes);
        last_role = role;
        previous = current;
    }
    let (_, running, _, _) = continuous.ok_or("missing intermediate reset")?;
    let erased = Trace::new(edges, SLOW);
    for (arm, trace) in [
        ("Protected", protected),
        ("Value", values),
        ("Pair", pair),
        ("Unit", unit),
        ("FinalResetOnly", running),
        ("ClearBoth", erased),
    ] {
        let responses = graph.read(&lane, &trace.values, &[], true, 4)?;
        let result = results.entry(arm).or_default();
        result.writes += trace.hits;
        result.false_writes += trace.false_writes;
        for (response, row) in responses.iter().zip(group) {
            result
                .hits
                .push(head.predict(response) == row[FIRST_TARGET + 1]);
        }
    }
    Ok(())
}

pub(super) fn local_step(
    graph: &Graph,
    lane: &mut IterativeExecution,
    token: usize,
    gate: Option<SynapticWriteGate>,
) -> TokenResult<()> {
    if let Some(gate) = gate {
        lane.run_gated_trace(&graph.drives[token], SLOW, gate)?;
    } else {
        lane.run_intrinsic_trace(&graph.drives[token], SLOW)?;
    }
    Ok(())
}

pub(super) fn local_prefix(
    graph: &Graph,
    tokens: &[usize],
    reset_at: Option<usize>,
    gate: Option<SynapticWriteGate>,
) -> TokenResult<IterativeExecution> {
    let mut lane = graph.template.spawn(0)?;
    for (index, &token) in tokens.iter().enumerate() {
        if reset_at == Some(index) {
            lane.reset()?;
        }
        local_step(graph, &mut lane, token, gate)?;
    }
    lane.reset()?;
    Ok(lane)
}

pub(super) fn local_head(
    graph: &Graph,
    training: &[Vec<usize>],
    gate: Option<SynapticWriteGate>,
) -> TokenResult<Head> {
    let mut features = Vec::new();
    let mut targets = Vec::new();
    for group in training.chunks_exact(COPY_WIDTH) {
        for delay in [0, 16] {
            let mut prefix = group[0][..2 * COPY_WIDTH].to_vec();
            prefix.extend(filler(delay, 701));
            prefix.push(MARKER);
            let lane = local_prefix(graph, &prefix, None, gate)?;
            features.extend(graph.read(&lane, lane.synaptic_trace(), &[], true, 4)?);
            targets.extend(group.iter().map(|row| row[FIRST_TARGET + 1]));
        }
    }
    Head::fit(&features, &targets)
}

pub(crate) fn run(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let graph = Graph::new(seed)?;
    let head = train(&graph, training)?;
    let roles = train_roles(&graph, training)?;
    let intrinsic = local_head(&graph, training, None)?;
    let pairs = addresses::h70::write_pairs(test);
    println!(
        "seed\tfiller_seed\ttask\tarm\tcorrect\ttargets\tquery_correct\tquery_pairs\twrite_correct\twrite_pairs\twrites\twrite_targets\tfalse_writes\tnegative_positions"
    );
    for filler_seed in [901, 907] {
        for task in [
            Task::Keys,
            Task::Values,
            Task::Mixed,
            Task::Interleaved,
            Task::Ambiguous,
        ] {
            let mut results = BTreeMap::new();
            for group in test.chunks_exact(COPY_WIDTH) {
                let (tokens, labels) = stream(&group[0][..2 * COPY_WIDTH], task, filler_seed);
                evaluate(&graph, &roles, &head, group, &tokens, &labels, &mut results)?;
                let lane = local_prefix(&graph, &tokens, Some(LENGTH / 2 + 2 * COPY_WIDTH), None)?;
                for (arm, trace) in [
                    ("Intrinsic", lane.synaptic_trace()),
                    ("IntrinsicErased", &[][..]),
                ] {
                    let responses = graph.read(&lane, trace, &[], true, 4)?;
                    let result = results.entry(arm).or_default();
                    for (response, row) in responses.iter().zip(group) {
                        result
                            .hits
                            .push(intrinsic.predict(response) == row[FIRST_TARGET + 1]);
                    }
                }
            }
            for (arm, result) in results {
                let hits = &result.hits;
                let correct = hits.iter().filter(|&&hit| hit).count();
                let (query_correct, query_pairs) = contrastive_pairs(test, hits);
                let write_correct = pairs.iter().filter(|&&(a, b)| hits[a] && hits[b]).count();
                let negatives = (LENGTH + COPY_WIDTH + 1) * test.len() / COPY_WIDTH;
                if matches!(arm, "ClearBoth" | "IntrinsicErased") && write_correct != 0 {
                    return Err("target leakage after reset".into());
                }
                // The intrinsic rule gates each edge independently. There
                // is no single binary write decision per token to count.
                let (writes, false_writes) = if matches!(arm, "Intrinsic" | "IntrinsicErased") {
                    ("NA".to_owned(), "NA".to_owned())
                } else {
                    (result.writes.to_string(), result.false_writes.to_string())
                };
                println!(
                    "{seed}\t{filler_seed}\t{task:?}\t{arm}\t{correct}\t{}\t{query_correct}\t{query_pairs}\t{write_correct}\t{}\t{writes}\t{}\t{false_writes}\t{negatives}",
                    hits.len(),
                    pairs.len(),
                    test.len()
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ambiguous_streams_contain_decoy_pairs() {
        for seed in [901, 907] {
            for task in [
                Task::Keys,
                Task::Values,
                Task::Mixed,
                Task::Interleaved,
                Task::Ambiguous,
            ] {
                let (tokens, writes) = stream(&[5, 0, 3, 1, 4, 1, 6, 2], task, seed);
                assert_eq!(tokens.len(), LENGTH + 2 * COPY_WIDTH + 1);
                assert_eq!(tokens.len(), writes.len());
                assert_eq!(writes.iter().filter(|&&x| x).count(), COPY_WIDTH);
                let mut decoys = 0;
                for i in 1..tokens.len() {
                    let is_pair = (VALUES..MARKER).contains(&tokens[i - 1]) && tokens[i] < VALUES;
                    if writes[i] {
                        assert!(is_pair && i < LENGTH / 2);
                    } else if is_pair {
                        decoys += 1;
                    }
                }
                assert_eq!(decoys > 0, task == Task::Ambiguous);
                assert_eq!(writes[1], task != Task::Interleaved);
            }
        }
    }
}
