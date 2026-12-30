//! Late selection of one of two contents. Stimuli are eight ordinary direct
//! tokens. Only the training labels and the independent scorer know the rule.
use super::*;

#[path = "role_wiring.rs"]
mod wiring;

const ALPHABET: &str = "ABCDEF12";
const N: usize = 6;
const UPDATES: usize = 480;
const BATCH: usize = 12;

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Mixed,
    Cues,
    Square,
}

impl Order {
    fn parse(name: &str) -> TokenResult<Self> {
        match name {
            "mixed" => Ok(Self::Mixed),
            "cues" => Ok(Self::Cues),
            "square" => Ok(Self::Square),
            _ => Err("expected mixed, cues or square".into()),
        }
    }

    fn shuffle(self, rng: &mut SplitMix64, rows: &mut [Vec<usize>]) {
        // Related examples travel together in a batch but never share
        // neural states. No label information is passed to the forward path.
        let width = match self {
            Self::Mixed => return shuffle(rng, rows),
            Self::Cues => 2,
            Self::Square => 4,
        };
        assert_eq!(rows.len() % width, 0);
        for i in (1..rows.len() / width).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            for k in 0..width {
                rows.swap(width * i + k, width * j + k);
            }
        }
        for group in rows.chunks_exact_mut(width) {
            shuffle(rng, group);
        }
    }
}
const TRAIN: [(usize, usize); 9] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 4),
    (3, 5),
];

fn examples(kind: &str, select: bool) -> TokenResult<Vec<Vec<usize>>> {
    let mut ids = [0, 1, 2, 3, 4, 5];
    let len = match kind {
        "literal" | "reverse" => 3,
        "balanced" => 9,
        _ => {
            let code = kind
                .strip_prefix("balanced-")
                .ok_or("unknown training pairs")?;
            if code.len() != N || !ALPHABET[..N].chars().all(|c| code.contains(c)) {
                return Err("expected a permutation of ABCDEF".into());
            }
            for (id, letter) in ids.iter_mut().zip(code.bytes()) {
                *id = (letter - b'A') as usize;
            }
            9
        }
    };
    let mut cases = Vec::new();
    for &(a, b) in &TRAIN[..len] {
        let (a, b) = (ids[a], ids[b]);
        for (x, y) in [(a, b), (b, a)] {
            if select {
                cases.push(vec![x, y, N, x]);
                cases.push(vec![x, y, N + 1, y]);
            } else {
                cases.push(vec![x, y, x]);
            }
            if kind == "literal" {
                break;
            }
        }
    }
    Ok(cases)
}

fn recipe(seed: u64, mode: &str) -> TokenResult<Recipe> {
    let (active, write, plastic) = match mode {
        "plain" => (false, false, false),
        "gate" => (true, false, false),
        "trace" => (false, true, false),
        "full" => (true, true, false),
        "plastic" => (true, true, true),
        _ => return Err("expected plain, gate, trace, full or plastic".into()),
    };
    let scale = if write { "0.65" } else { "0" };
    Ok(Recipe {
        seed,
        epochs: 1,
        batch: BATCH,
        merges: 0,
        core: 32,
        degree: 12,
        ticks: 3,
        initial_memory: 0.65,
        cell_gate: active.then_some(UpdateGate {
            recurrent: -1.,
            input: 4.,
            bias: -0.5,
        }),
        separate_spaces: false,
        writes: Writes::parse(&[scale, "-0.5", "12", "-6", "-12"].map(String::from))?,
        rate: 0.005,
        plastic,
        cuda_padding: 0,
        bias_adam: Some(1.),
        temperature: None,
        shared_input: None,
        slow: None,
        slow_drift: None,
    })
}

fn configure(mut setup: Recipe, mut args: &[String]) -> TokenResult<Recipe> {
    let mut keys = std::collections::BTreeSet::new();
    while let [flag, rest @ ..] = args {
        if !keys.insert(flag) {
            return Err("duplicate role-training option".into());
        }
        args =
            match (flag.as_str(), rest) {
                ("--core", [count, degree, tail @ ..]) => {
                    setup.core = count.parse()?;
                    setup.degree = degree.parse()?;
                    tail
                }
                ("--ticks", [x, tail @ ..]) => {
                    setup.ticks = x.parse()?;
                    tail
                }
                ("--temperature", [x, tail @ ..]) => {
                    setup.temperature = Some(output_temperature(x)?);
                    tail
                }
                ("--initial-memory", [x, tail @ ..]) => {
                    setup.initial_memory = x.parse()?;
                    tail
                }
                ("--cell-gate", [r, i, b, tail @ ..]) if setup.cell_gate.is_some() => {
                    setup.cell_gate = Some(UpdateGate {
                        recurrent: r.parse()?,
                        input: i.parse()?,
                        bias: b.parse()?,
                    });
                    tail
                }
                _ => return Err(
                    "expected --core N DEGREE, --ticks N, --temperature T, --initial-memory M or --cell-gate R I B on a gated cell"
                        .into(),
                ),
            };
    }
    Ok(setup)
}

// The same interval applies to every case in a full pass. A separate
// RNG keeps the sample order independent of the timing experiment.
struct Intervals {
    rng: SplitMix64,
    values: Vec<usize>,
    index: usize,
    current: usize,
}

impl Intervals {
    fn new(seed: u64, durations: &str) -> TokenResult<Self> {
        let values = durations
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        if values.iter().any(|&v| v > 4096) {
            return Err("role interval exceeds 4096 ticks".into());
        }
        Ok(Self {
            rng: SplitMix64::new(seed ^ 0x9e31_8c1a_ac21_7259),
            values,
            index: 0,
            current: 0,
        })
    }

    fn next_pass(&mut self) {
        if self.index == 0 {
            shuffle(&mut self.rng, &mut self.values);
        }
        self.current = self.values[self.index];
        self.index = (self.index + 1) % self.values.len();
    }
}

fn probe(
    out: &mut impl Write,
    model: &NeuralTokenModel,
    rule: ActivityTrace,
    at: usize,
    last: usize,
) -> TokenResult<()> {
    // All cuts are diagnostic. Every normal trial has exactly the same
    // unbroken graph dynamics as in generation, with no supplied role state.
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    let mut stream = frozen.session(rule)?;
    for cut in [
        "intact",
        "traces_cleared",
        "cells_cleared",
        "cleared",
        "no_writes",
        "wait6",
        "wait24",
    ] {
        if at != last && cut != "intact" {
            continue;
        }
        for x in 0..N {
            for y in 0..N {
                for cue in (if cut == "intact" { 0 } else { 1 })..=2 {
                    stream.reset_sequence()?;
                    for token in [x, y] {
                        if cut == "no_writes" {
                            stream.advance_without_trace_writes(token)?;
                        } else {
                            stream.advance_token(token)?;
                        }
                    }
                    match cut {
                        "traces_cleared" => stream.clear_synaptic_trace()?,
                        "cells_cleared" => stream.reset_activity_keep_trace()?,
                        "cleared" => {
                            stream.clear_synaptic_trace()?;
                            stream.reset_activity_keep_trace()?;
                        }
                        "wait6" | "wait24" => {
                            for _ in 0..if cut == "wait6" { 6 } else { 24 } {
                                stream.tick_without_input()?;
                            }
                        }
                        _ => {}
                    }
                    if cue != 0 {
                        let id = N + cue - 1;
                        if cut == "no_writes" {
                            stream.advance_without_trace_writes(id)?;
                        } else {
                            stream.advance_token(id)?;
                        }
                    }
                    let logits = stream.observe()?.logits;
                    if logits.len() != ALPHABET.len() || logits.iter().any(|z| !z.is_finite()) {
                        return Err("invalid direct observation".into());
                    }
                    write!(out, "{at}\t{cut}\t{x}\t{y}\t{cue}")?;
                    for z in logits {
                        write!(out, "\t{z}")?;
                    }
                    writeln!(out)?;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn run(args: &[String]) -> TokenResult<()> {
    let [seed, kind, mode, opts @ .., dest] = args else {
        return Err("expected roles SEED PAIRS CELL [ORDER STEPS [PROJECTION]] DIR".into());
    };
    let (order, last, projection, extra) = match opts {
        [] => (Order::Mixed, UPDATES, "original", &opts[..]),
        [name, steps] => (Order::parse(name)?, steps.parse()?, "original", &opts[2..]),
        [name, steps, target, rest @ ..] => {
            (Order::parse(name)?, steps.parse()?, target.as_str(), rest)
        }
        _ => return Err("expected [ORDER STEPS [PROJECTION [options]]] before directory".into()),
    };
    if !(UPDATES..=1_000_000).contains(&last)
        || !last.is_multiple_of(30)
        || (order == Order::Square && kind == "literal")
    {
        return Err(
            "expected a whole reporting period from 480 steps and compatible grouping".into(),
        );
    }
    let (intervals, extra) = match extra {
        [flag, values, rest @ ..] if flag == "--intervals" => (Some(values.as_str()), rest),
        _ => (None, extra),
    };
    let setup = configure(recipe(seed.parse()?, mode)?, extra)?;
    let mut schedule = intervals
        .map(|s| Intervals::new(setup.seed, s))
        .transpose()?;
    if schedule.is_some() && !kind.starts_with("balanced") {
        return Err("intervals need complete balanced passes".into());
    }
    let rule = setup.writes.rule()?;
    let mut model = setup.build_with_projection(ALPHABET.len(), 0, |graph, inputs| {
        wiring::install(graph, inputs, projection, setup.seed)
    })?;
    let inputs = model.input_ids().to_vec();
    let outputs = model.output_ids().to_vec();
    let tokenizer = Tokenizer::from_text(ALPHABET);
    let mut rng = SplitMix64::new(setup.seed ^ 0x7d91_afce_9753_1f19);
    let mut cases = examples(kind, false)?;
    let dir = Path::new(dest);
    std::fs::create_dir(dir)?;
    let file = |s: &str| File::create_new(dir.join(s)).map(BufWriter::new);
    let mut log = file("training.tsv")?;
    let mut scores = file("outputs.tsv")?;
    writeln!(scores, "update\tcut\tx\ty\tcue\tA\tB\tC\tD\tE\tF\t1\t2")?;
    writeln!(
        log,
        "update\tphase\ttargets\ttransitions\tloss\tcells\tedges\tborn\tformed\tpruned\tseconds"
    )?;
    let mut delays = intervals.map(|_| file("pauses.tsv")).transpose()?;
    if let Some(log) = delays.as_mut() {
        writeln!(log, "update\tgap\tsilent_ticks")?;
    }
    probe(&mut scores, &model, rule, 0, last)?;
    let (mut cursor, mut born, mut formed, mut removed, mut transitions) = (0, 0, 0, 0, 0);
    let mut silence = 0u64;
    let mut elapsed = 0.;
    let mut loss = 0.;
    let quarter = UPDATES / 4;
    for step in 1..=last {
        let start = Instant::now();
        if step == quarter + 1 {
            assert_eq!(cursor, 0);
            cases = examples(kind, true)?;
        }
        if step > quarter && cursor == 0 {
            if let Some(s) = schedule.as_mut() {
                s.next_pass();
            }
        }
        let seq: Vec<_> = (0..BATCH)
            .map(|_| {
                if cursor == 0 {
                    if step <= quarter {
                        shuffle(&mut rng, &mut cases);
                    } else {
                        order.shuffle(&mut rng, &mut cases);
                    }
                }
                let s = cases[cursor].clone();
                cursor = (cursor + 1) % cases.len();
                s
            })
            .collect();
        let mut mask = vec![0; seq[0].len() - 1];
        *mask.last_mut().unwrap() = 1;
        let weights = vec![mask; BATCH];
        let phase = model.phase_scheduler().unwrap().phase();
        let grow = phase == TrainingPhase::Development;
        let edit = setup.plastic && phase != TrainingPhase::FineTuning && (step - 1) % 30 == 0;
        let mut observer = edit.then(|| setup.observe(&model, step)).transpose()?;
        let batch = NeuralBatchConfig {
            weights: Some(&weights),
            growth: (edit && grow).then_some(GradientGrowth {
                minimum_descent: 0.,
                max_neurons: setup.core + 2 * ALPHABET.len() + 4,
                initial_weight: Weight::new(0.02)?,
            }),
            pruning: edit.then_some(GradientPruning {
                max_weight: Weight::new(if grow { 0.01 } else { 0.07 })?,
                max_importance: if grow { 1e-5 } else { 1e-4 },
                max_removals: if grow { 1 } else { 4 },
            }),
            formation: observer.as_mut(),
            local: setup.plastic.then_some(LocalOja {
                learning_rate: 0.0005,
            }),
            ..Default::default()
        };
        let (report, plan) = match schedule.as_ref() {
            Some(s) if step > quarter => {
                silence += s.current as u64 * BATCH as u64;
                let gaps = vec![vec![0, s.current, 0]; BATCH];
                model.train_activity_language_paused(rule, &seq, &gaps, batch)?
            }
            _ => model.train_activity_language_batch(rule, &seq, batch)?,
        };
        if let Some(mut window) = observer {
            formed += model.form_activity_synapses(&mut window)?;
        }
        born += plan.neurons.len();
        removed += plan.removed_synapses.len();
        if !report.loss.is_finite()
            || report.tokens != BATCH * (seq[0].len() - 1)
            || model.input_ids() != inputs
            || model.output_ids() != outputs
            || (!grow && !plan.neurons.is_empty())
            || (!edit && !plan.is_empty())
        {
            return Err("invalid training step or changed port identity".into());
        }
        elapsed += start.elapsed().as_secs_f64();
        transitions += report.tokens;
        loss += report.loss as f64;
        if step > quarter && cursor == 0 {
            if let (Some(s), Some(log)) = (&schedule, delays.as_mut()) {
                writeln!(log, "{step}\t{}\t{silence}", s.current)?;
            }
        }
        if step % 30 == 0 {
            let avg = loss / 30.;
            loss = 0.;
            writeln!(
                log,
                "{step}\t{phase:?}\t{}\t{transitions}\t{avg}\t{}\t{}\t{born}\t{formed}\t{removed}\t{elapsed}",
                step * BATCH,
                model.execution().edges().rows(),
                model.execution().edges().len()
            )?;
            if step == quarter || step == 2 * quarter || step == UPDATES || step == last {
                probe(&mut scores, &model, rule, step, last)?;
                let dest = file(&format!("step-{step}.nvt"))?;
                setup
                    .writes
                    .export(&model.inference_checkpoint()?, &tokenizer, dest)?;
                if step < UPDATES {
                    model.observe_training_quality(-avg as f32, PhaseBudgets::default())?;
                }
            }
        }
    }
    if let Some(log) = delays.as_mut() {
        log.flush()?;
    }
    scores.flush()?;
    log.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pauses_shuffle_balanced_passes_only() -> TokenResult<()> {
        for s in ["", "9,", "a", "-1", "4097"] {
            assert!(Intervals::new(1, s).is_err());
        }
        let mut schedule = Intervals::new(2, "0,0,4,8,12,20,22,30")?;
        for _ in 0..80 {
            let mut rows = vec![];
            for _ in 0..8 {
                schedule.next_pass();
                rows.push(schedule.current);
            }
            rows.sort_unstable();
            assert_eq!(rows, [0, 0, 4, 8, 12, 20, 22, 30]);
        }
        Ok(())
    }

    #[test]
    fn timing_controls_reject_duplicates_or_absent_gate() -> TokenResult<()> {
        let options = [
            "--ticks",
            "4",
            "--initial-memory",
            "0.9",
            "--cell-gate",
            "-1",
            "-4",
            "-0.5",
        ]
        .map(String::from);
        let full = configure(recipe(1, "full")?, &options)?;
        assert_eq!(
            (
                full.ticks,
                full.initial_memory,
                full.cell_gate.unwrap().input
            ),
            (4, 0.9, -4.)
        );
        assert!(configure(recipe(1, "trace")?, &options).is_err());
        assert!(configure(full, &["--ticks", "4", "--ticks", "6"].map(String::from)).is_err());
        Ok(())
    }

    #[test]
    fn shuffling_respects_every_batch_without_changing_examples() -> TokenResult<()> {
        let mut rng = SplitMix64::new(1);
        for order in [Order::Cues, Order::Square] {
            let mut rows = examples("balanced", true)?;
            let mut reference = rows.clone();
            reference.sort();
            for _ in 0..20 {
                order.shuffle(&mut rng, &mut rows);
                for batch in rows.chunks_exact(BATCH) {
                    for row in batch {
                        for i in 0..2 {
                            assert!(batch.contains(&vec![row[0], row[1], N + i, row[i]]));
                            if order == Order::Square {
                                assert!(batch.contains(&vec![row[1], row[0], N + i, row[1 - i]]));
                            }
                        }
                    }
                }
                let mut check = rows.clone();
                check.sort();
                assert_eq!(check, reference);
            }
        }
        Ok(())
    }

    #[test]
    fn held_cycle_has_no_reversals_or_fixed_point_in_the_training_set() -> TokenResult<()> {
        for bad in ["ABCDF", "AABBCC", "ABCDEF1", "ABCDF1", "abcdeF"] {
            assert!(examples(&format!("balanced-{bad}"), true).is_err());
        }
        let held = ["AB", "BD", "DF", "FE", "EC", "CA"];
        for select in [false, true] {
            let rows = examples("balanced-AFDCEB", select)?;
            assert_eq!(rows.len(), if select { 36 } else { 18 });
            for row in rows {
                let x = ALPHABET.as_bytes()[row[0]];
                let y = ALPHABET.as_bytes()[row[1]];
                assert!(
                    x != y
                        && held
                            .iter()
                            .all(|pair| pair.as_bytes() != [x, y] && pair.as_bytes() != [y, x])
                );
                assert_eq!(row.last(), Some(&row[if select { row[2] - N } else { 0 }]));
            }
            assert_eq!(
                examples("balanced", select)?,
                examples("balanced-ABCDEF", select)?
            );
        }
        Ok(())
    }

    #[test]
    fn held_pairs_and_both_selectors_are_balanced() -> TokenResult<()> {
        for select in [false, true] {
            let rows = examples("balanced", select)?;
            assert_eq!(rows.len(), if select { 36 } else { 18 });
            let mut keys = std::collections::BTreeSet::new();
            for r in &rows {
                assert!(keys.insert(r.clone()));
                assert_ne!(r[0], r[1]);
                if select {
                    assert_eq!(r.last(), Some(&r[r[2] - N]));
                } else {
                    assert_eq!(r.last(), Some(&r[0]));
                }
            }
            for i in 0..N {
                for j in [0, 1, rows[0].len() - 1] {
                    assert_eq!(rows.iter().filter(|r| r[j] == i).count(), rows.len() / N);
                }
            }
        }
        assert_eq!(
            examples("literal", false)?,
            [vec![0, 1, 0], vec![2, 3, 2], vec![4, 5, 4]]
        );
        assert_eq!(examples("reverse", true)?.len(), 12);
        Ok(())
    }
}
