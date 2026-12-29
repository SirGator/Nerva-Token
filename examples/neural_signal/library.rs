//! Direct training on different presentations of the same prose pool.
#[path = "library/cells.rs"]
mod cells;
use cells::Cells;
#[path = "library/current.rs"]
mod current;
#[path = "library/data.rs"]
mod data;
#[path = "library/history.rs"]
mod history;
#[path = "library/interaction.rs"]
mod interaction;
#[path = "library/ngram.rs"]
mod ngram;
#[cfg(feature = "cuda")]
#[path = "library/replay.rs"]
mod replay;

use super::local_pairing::books::{self, Study, cross};
use super::{
    ActivityTrace, BATCH, LEN, NeuralTokenConfig, NeuralTokenModel, PhaseBudgets, PhaseScheduler,
    TokenResult, TrainingPhase, TransitionConfig, Trial, Weight, density::Density, top, trace,
};
use data::{Arm, Books, Library};
use nerva::runtime::iterative::{RoutingConfig, RoutingMode};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
struct Drive {
    ticks: u32,
    temperature: f32,
    gain: f32,
}

impl Drive {
    const REFERENCE: Self = Self {
        ticks: 4,
        temperature: 0.02,
        gain: 1.,
    };

    fn parse(args: &[String]) -> TokenResult<(Option<Self>, &[String])> {
        if let [flag, ticks, temperature, gain, rest @ ..] = args
            && flag == "--drive"
        {
            let d = Self {
                ticks: ticks.parse()?,
                temperature: temperature.parse()?,
                gain: gain.parse()?,
            };
            if !matches!(d.ticks, 3 | 4)
                || !matches!(d.temperature, 0.02 | 0.08 | 0.16)
                || !matches!(d.gain, 1. | 4.)
            {
                return Err("unsupported pulse, temperature or input gain".into());
            }
            return Ok((Some(d), rest));
        }
        Ok((None, args))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Schedule {
    passes: usize,
    batch: usize,
    repeated_study: bool,
    drive: Option<Drive>,
    cells: Option<Cells>,
    routing: Option<RoutingConfig>,
}

impl Schedule {
    fn parse(args: &[String]) -> TokenResult<(Self, &[String])> {
        let (routing, args) = match args {
            [flag, bias, gain, cutoff, rest @ ..] if flag == "--cutoff" => {
                let r = RoutingConfig::sparse(bias.parse()?, gain.parse()?, cutoff.parse()?);
                r.validate()?;
                (Some(r), rest)
            }
            [flag, bias, gain, rest @ ..] if flag == "--routing" => {
                let r = RoutingConfig::soft(bias.parse()?, gain.parse()?);
                r.validate()?;
                (Some(r), rest)
            }
            _ => (None, args),
        };
        let (cells, args) = Cells::parse(args)?;
        let (drive, args) = Drive::parse(args)?;
        if let [flag, passes, batch, rest @ ..] = args
            && flag == "--passes"
        {
            let plan = Self {
                passes: passes.parse()?,
                batch: batch.parse()?,
                repeated_study: true,
                drive,
                cells,
                routing,
            };
            if !matches!(plan.passes, 1 | 4 | 12) || !matches!(plan.batch, 4 | 16) {
                return Err("expected 1/4/12 passes and 4/16 blocks per batch".into());
            }
            return Ok((plan, rest));
        }
        Ok((
            Self {
                passes: 1,
                batch: BATCH,
                repeated_study: false,
                drive,
                cells,
                routing,
            },
            args,
        ))
    }

    // A crossed graph imports only the completed contact plan, so
    // individual cell learning can begin at the joint handoff. The
    // original live-growth controls still use their reference cells.
    fn check_paired(self, paired: Option<Study>) -> TokenResult<()> {
        let Some(study) = paired else { return Ok(()) };
        let custom = self.cells.is_some() || self.routing.is_some();
        if !self.repeated_study
            || self.passes != 1
            || self.batch != books::BATCH
            || self.drive.is_some()
            || (custom && !matches!(study, Study::Cross(_)))
        {
            return Err(
                "paired book trial requires --passes 1 16 and reference drive, with routing and cell changes only after --cross"
                    .into(),
            );
        }
        Ok(())
    }

    fn updates(self) -> usize {
        self.passes * data::ROWS / self.batch
    }

    fn transitions(self, step: usize) -> bool {
        step == self.updates() / 4 || step == self.updates() / 2
    }

    fn measures(self, step: usize) -> bool {
        self.transitions(step) || step.is_multiple_of(data::ROWS / self.batch)
    }

    fn load(self, dir: &Path, test: bool, paired: Option<Study>) -> TokenResult<Library> {
        if test && matches!(paired, Some(Study::Cross(_))) {
            Library::with_held_books(dir, &cross::TEST)
        } else if test && paired.is_some() {
            Library::with_held_books(dir, &books::TEST)
        } else if self.repeated_study && test {
            Library::with_held_books(dir, &data::PASSES_TEST)
        } else {
            Library::load(dir, test)
        }
    }
}

fn score(trial: &mut Trial, books: &Books, stage: &str, plan: Schedule) -> TokenResult<f64> {
    let rule = if stage == "no-write" {
        ActivityTrace {
            scale: 0.,
            ..trial.trace
        }
    } else {
        trial.trace
    };
    let mut total = 0.;
    let mut n = 0;
    for (id, rows) in books {
        let mut hits = 0usize;
        let observe = |_: usize, target: usize, step: &nerva_token::TokenStep| {
            hits += usize::from(top(&step.logits) == target);
        };
        let r = match plan.repeated_study {
            #[cfg(feature = "cuda")]
            true if trial.device.is_some() => {
                trial.model.evaluate_activity_language_cuda_observed(
                    trial.device.as_ref().unwrap(),
                    rule,
                    rows,
                    256,
                    observe,
                )?
            }
            _ => trial
                .model
                .evaluate_activity_language_observed(rule, rows, observe)?,
        };
        assert_eq!(r.tokens, rows.len() * (LEN - 1));
        assert!(r.loss.is_finite());
        n += r.tokens;
        total += f64::from(r.loss) * r.tokens as f64;
        let mut diagnostics = if let Some(d) = plan.drive {
            let model = &trial.model;
            let memory = model.execution().continuous_params().unwrap().memory;
            format!(
                "\t{}\t{}\t{}\t{}\t{memory}",
                model.ticks_per_token(),
                model.temperature(),
                d.gain,
                model.weight_budget()
            )
        } else {
            String::new()
        };
        if let Some(expected) = plan.routing {
            let actual = trial.model.execution().config().routing;
            assert_eq!(actual, expected);
            diagnostics += &format!("	{}	{}", actual.gate_bias, actual.gate_gain);
            if actual.mode == RoutingMode::Sparse {
                diagnostics += &format!("\t{}", actual.sparsity_threshold);
            }
        }
        if let Some(cells) = plan.cells {
            diagnostics += &cells.describe(&trial.model);
        }
        println!(
            "{}\t{stage}\t{id}\t{:?}\t{}\t{}\t{}\t{:.9}\t{hits}\t{:.6}{diagnostics}",
            trial.label,
            trial.model.phase_scheduler().unwrap().phase(),
            trial.updates,
            trial.targets,
            r.tokens,
            r.loss,
            trial.seconds
        );
    }
    std::io::stdout().flush()?;
    Ok(total / n as f64)
}

fn base(seed: u64, density: Density, profile: &str, drive: Drive) -> TokenResult<books::Base> {
    let factors = density.factors(profile)?;
    let (mut graph, inputs, outputs) = density.build(seed)?;
    for syn in graph.synapses_mut() {
        let mut factor = factors.multiplier(syn.pre(), syn.post());
        if syn.pre().get() < inputs.len() as u64 {
            factor *= drive.gain;
        }
        syn.set_weight(Weight::new(syn.weight().get() * density.gain() * factor)?)?;
    }
    Ok((graph, inputs, outputs))
}

pub fn run(args: &[String]) -> TokenResult<()> {
    if let [flag, dir, file] = args
        && flag == "--current"
    {
        return current::run(Path::new(dir), file);
    }
    if let [flag, tail @ ..] = args
        && flag == "--plan-sources"
    {
        let (plan, args) = Schedule::parse(tail)?;
        let [s, dir, work] = args else {
            return Err(
                "expected --plan-sources [--cutoff BIAS GAIN THRESHOLD] SEED DIR WORK".into(),
            );
        };
        if plan.drive.is_some() || plan.cells.is_some() || plan.repeated_study {
            return Err("only source routing may vary during formation".into());
        }
        let seed = s.parse()?;
        let data = Library::load(Path::new(dir), false)?;
        let graph = base(seed, Density::new(526, 2)?, "loop", Drive::REFERENCE)?;
        let path = Path::new(work).join(format!("{seed}.growth"));
        let start = Instant::now();
        let routing = plan.routing.unwrap_or_else(|| RoutingConfig::soft(0., 0.5));
        let model = Study::Structure.grow(
            seed,
            graph,
            &data.train,
            &Arm::Interleaved.order(),
            &path,
            routing,
        )?;
        let (extra, values) = if plan.routing.is_some() {
            (
                "\tsource_bias\tsource_gain\tsource_cutoff",
                format!(
                    "\t{}\t{}\t{}",
                    routing.gate_bias, routing.gate_gain, routing.sparsity_threshold
                ),
            )
        } else {
            ("", String::new())
        };
        println!("seed\tlocal_steps\ttargets\tedges\tseconds{extra}");
        println!(
            "{seed}\t{}\t{}\t{}\t{:.6}{values}",
            books::WINDOWS,
            books::WINDOWS * books::BATCH * (LEN - 1),
            model.execution().network().synapse_count(),
            start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if let [flag, dir, file, mode] = args
        && matches!(
            flag.as_str(),
            "--interaction" | "--interaction-full" | "--interaction-check"
        )
    {
        return interaction::run(Path::new(dir), file, mode, flag);
    }
    if let [flag, dir, file] = args
        && flag == "--exchange-history"
    {
        return history::exchange::run(Path::new(dir), file);
    }
    if let [flag, dir, file] = args
        && flag == "--history"
    {
        return history::run(Path::new(dir), file);
    }
    #[cfg(feature = "cuda")]
    if let [flag, index, dir, file] = args
        && flag == "--replay"
    {
        return replay::compare(index.parse()?, Path::new(dir), Path::new(file));
    }
    let (paired, args) = Study::parse(args)?;
    let (plan, args) = Schedule::parse(args)?;
    plan.check_paired(paired)?;
    if let [flag, name, split, dir] = args
        && flag == "--frequencies"
    {
        let arm = Arm::parse(name)?;
        if !matches!(split.as_str(), "test" | "validation") {
            return Err("invalid control split".into());
        }
        let data = plan.load(Path::new(dir), split == "test", paired)?;
        let books = if split == "test" {
            &data.test
        } else {
            &data.valid
        };
        return ngram::evaluate(&data, arm, name, split, books);
    }
    #[cfg(feature = "cuda")]
    let (device, args) = match args {
        [flag, index, block, lanes, tail @ ..]
            if matches!(flag.as_str(), "--cuda-layout" | "--cuda-reuse") =>
        {
            let device = nerva::compute::CudaCompute::new(index.parse()?)?
                .with_activity_block_threads(block.parse()?)?
                .with_activity_row_lanes(lanes.parse()?)?;
            let device = if flag == "--cuda-reuse" {
                device.with_activity_index_reuse()
            } else {
                device
            };
            (Some(device), tail)
        }
        [flag, index, tail @ ..] if flag == "--cuda-batch" => (
            Some(nerva::compute::CudaCompute::new(index.parse()?)?),
            tail,
        ),
        _ => (None, args),
    };
    let [seed, n, k, profile, name, split, dir, file] = args else {
        return Err("expected --library [--routing BIAS GAIN | --cutoff BIAS GAIN THRESHOLD] [--cells BIAS MEMORY] [--drive TICKS TEMP INPUT_GAIN] [--passes P B] [--cuda-batch N | --cuda-layout N THREADS LANES | --cuda-reuse N THREADS LANES] SEED CELLS K SCALE STRATEGY validation|test DIR MODEL".into());
    };
    let seed: u64 = seed.parse()?;
    let density = Density::new(n.parse()?, k.parse()?)?;

    let strategy = Arm::parse(name)?;
    if paired.is_some() && (n != "526" || k != "2" || profile != "loop") {
        return Err("paired comparison requires the reference 526 2 loop graph".into());
    }
    if plan.repeated_study && strategy != Arm::Interleaved {
        return Err("the repeated trial uses interleaved books".into());
    }
    if !matches!(split.as_str(), "test" | "validation") || Path::new(file).try_exists()? {
        return Err("invalid library split or existing model".into());
    }
    let data = plan.load(Path::new(dir), split == "test", paired)?;
    let drive = plan.drive.unwrap_or(Drive::REFERENCE);
    let (graph, inputs, outputs) = base(seed, density, profile, drive)?;
    let routing = plan.routing.unwrap_or_else(|| RoutingConfig::soft(0., 0.5));
    let mut growth_seconds = 0.;
    let mut local_steps = 0;
    let mut skipped = 0;
    let mut model = if let Some(Study::Cross(arm)) = paired {
        local_steps = arm.local_steps();
        skipped = arm.skipped();
        arm.make(seed, (graph, inputs, outputs), Path::new(file), routing)?
    } else if let Some(arm) = paired
        && arm != Study::Fixed
    {
        let start = Instant::now();
        let model = arm.grow(
            seed,
            (graph, inputs, outputs),
            &data.train,
            &strategy.order(),
            &Path::new(file).with_extension("contacts"),
            routing,
        )?;
        growth_seconds = start.elapsed().as_secs_f64();
        local_steps = books::WINDOWS;
        model
    } else {
        NeuralTokenModel::from_network_with_routing(
            graph,
            inputs,
            outputs,
            NeuralTokenConfig {
                temperature: drive.temperature,
                learning_rate: 0.008,
                seed,
                ..Default::default()
            },
            drive.ticks,
            routing,
        )?
    };
    model.enable_trainable_cell_biases()?;
    if let Some(cells) = plan.cells {
        cells.apply(&mut model)?;
    }
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    let details = paired
        .map(|p| {
            format!(
                "\t{}\t{local_steps}\t{growth_seconds:.6}\t{}",
                p.name(),
                model.execution().network().synapse_count()
            )
        })
        .unwrap_or_default();
    let growth_fields = if paired.is_some() {
        "\tarm\tlocal_steps\tgrowth_seconds\tedges"
    } else {
        ""
    };
    let first_joint = local_steps + skipped;
    let mut trial = Trial {
        model,
        #[cfg(feature = "cuda")]
        device,
        trace: trace()?,
        stories: false,
        profile: None,
        response: false,
        structural: None,
        updates: first_joint,
        targets: local_steps * plan.batch * (LEN - 1),
        seconds: growth_seconds,
        label: format!(
            "{seed}\t{n}\t{k}\t{profile}\t{name}\t{}{details}",
            strategy.unique().len()
        ),
    };
    let extra = if plan.drive.is_some() {
        "\tticks\ttemperature\tinput_gain\tweight_budget\tmemory"
    } else {
        ""
    };
    let routing_fields = if plan.routing.is_some_and(|r| r.mode == RoutingMode::Sparse) {
        "\tsource_bias\tsource_gain\tsource_cutoff"
    } else if plan.routing.is_some() {
        "	source_bias	source_gain"
    } else {
        ""
    };
    let cell_fields = plan.cells.map(|_| Cells::header()).unwrap_or_default();
    println!(
        "seed\tcells\tk\tscale\tstrategy\tunique{growth_fields}\tstage\tbook\tphase\tupdates\ttrain_targets\tscored\tnll\thits\ttrain_seconds{extra}{routing_fields}{cell_fields}"
    );
    if paired.is_none() || first_joint > 0 {
        score(&mut trial, &data.valid, "validation", plan)?;
    }
    for pass in 0..plan.passes {
        let order = if pass == 0 {
            strategy.order()
        } else {
            strategy.order_with_seed(94100 + pass as u64)
        };
        for batch in order.chunks_exact(plan.batch).skip(first_joint) {
            let rows: Vec<_> = batch.iter().map(|&i| data.train[i].clone()).collect();
            let start = Instant::now();
            let r = trial.train_batch(&rows)?;
            trial.seconds += start.elapsed().as_secs_f64();
            assert!(r.loss.is_finite() && r.tokens == plan.batch * (LEN - 1));
            trial.updates += 1;
            trial.targets += r.tokens;
            if plan.measures(trial.updates) || (paired.is_some() && trial.updates == books::WINDOWS)
            {
                let loss = score(&mut trial, &data.valid, "validation", plan)?;
                if plan.transitions(trial.updates) {
                    assert!(
                        trial
                            .model
                            .observe_training_quality(-loss as f32, PhaseBudgets::default())?
                            .is_some()
                    );
                }
            }
        }
    }
    assert_eq!(
        (trial.updates, trial.targets),
        (
            plan.updates(),
            (data::ROWS * plan.passes - skipped * plan.batch) * (LEN - 1)
        )
    );
    assert_eq!(
        trial.model.phase_scheduler().unwrap().phase(),
        TrainingPhase::FineTuning
    );
    #[cfg(feature = "cuda")]
    if let Some(device) = &trial.device
        && let Some(stats) = device.activity_index_stats()?
    {
        let edges = trial.model.execution().edges();
        assert_eq!(
            (stats.uploads, stats.reuses),
            (1, (trial.updates - first_joint) as u64 - 1)
        );
        assert_eq!(
            stats.resident_bytes,
            4 * (5 * edges.len() + 2 * (edges.rows() + 1))
        );
        eprintln!("training index {stats:?}");
        device.clear_activity_index()?;
    }
    trial.model.inference_checkpoint()?.write_with_tokenizer(
        &data.tokenizer,
        BufWriter::new(std::fs::File::create_new(file)?),
    )?;
    if !data.test.is_empty() {
        score(&mut trial, &data.test, "test", plan)?;
        score(&mut trial, &data.test, "no-write", plan)?;
    }
    Ok(())
}

#[test]
fn phase_boundaries_do_not_depend_on_the_number_of_reports() {
    for passes in [1, 4, 12] {
        for batch in [4, 16] {
            let arguments = [
                "--passes".to_string(),
                passes.to_string(),
                batch.to_string(),
                "other".to_string(),
            ];
            let (plan, extra) = Schedule::parse(&arguments).unwrap();
            assert_eq!(extra, ["other"]);
            let steps = plan.updates();
            assert_eq!(steps * batch * 22, passes * 360448);
            let observations: Vec<_> = (0..=steps).filter(|&i| plan.measures(i)).collect();
            let switches: Vec<_> = observations
                .iter()
                .copied()
                .filter(|&i| plan.transitions(i))
                .collect();
            assert_eq!(switches, [steps / 4, steps / 2]);
            assert_eq!(observations.len(), if passes == 1 { 4 } else { passes + 1 });
        }
    }
    for (p, b) in [(0, 4), (2, 4), (1, 0), (12, 8)] {
        assert!(Schedule::parse(&["--passes".to_string(), p.to_string(), b.to_string()]).is_err());
    }
}

#[test]
fn drive_controls_are_explicit_and_preserve_the_old_reference() -> TokenResult<()> {
    let (plan, _) = Schedule::parse(&[])?;
    assert_eq!(plan.drive, None);
    let args = ["--drive", "4", "0.02", "1", "--passes", "1", "4", "rest"].map(String::from);
    let (plan, rest) = Schedule::parse(&args)?;
    assert_eq!(plan.drive, Some(Drive::REFERENCE));
    assert_eq!(plan.updates(), 4096);
    assert_eq!(rest, ["rest"]);
    for (i, s) in [(1, "2"), (2, "NaN"), (3, "-1")] {
        let mut bad = args.clone();
        bad[i] = s.into();
        assert!(Schedule::parse(&bad).is_err());
    }
    Ok(())
}

#[test]
fn source_transfer_is_fixed_for_the_whole_run() -> TokenResult<()> {
    for (bias, gain) in [(-1., 0.), (0., 0.5), (-1., 128.)] {
        let arguments = [
            "--routing".to_string(),
            bias.to_string(),
            gain.to_string(),
            "--drive".into(),
            "4".into(),
            "0.02".into(),
            "1".into(),
            "rest".into(),
        ];
        let (plan, rest) = Schedule::parse(&arguments)?;
        assert_eq!(rest, ["rest"]);
        assert_eq!(plan.routing, Some(RoutingConfig::soft(bias, gain)));
        assert_eq!(plan.drive, Some(Drive::REFERENCE));
        assert_eq!(plan.cells, None);
    }
    assert!(Schedule::parse(&["--routing", "1", "inf"].map(String::from)).is_err());
    Ok(())
}

#[test]
fn sparse_source_threshold_distinguishes_the_sign_of_tanh_activity() -> TokenResult<()> {
    let args = [
        "--cutoff",
        "0",
        "0.5",
        "0.50000006",
        "--passes",
        "1",
        "16",
        "end",
    ]
    .map(String::from);
    let (plan, rest) = Schedule::parse(&args)?;
    assert_eq!(rest, ["end"]);
    let rule = plan.routing.unwrap().fixed_source_gate().unwrap();
    assert_eq!(rule.coefficients()[2].to_bits(), 0.5f32.to_bits() + 1);
    for x in [-1., -0.5, -1e-8, 0.] {
        assert_eq!(rule.gate(x), 0.);
    }
    assert!(rule.gate(0.1) > 0.5);
    assert!(Schedule::parse(&["--cutoff", "0", "0.5", "2"].map(String::from)).is_err());
    Ok(())
}

#[test]
fn post_growth_profiles_cannot_change_the_local_lesson() -> TokenResult<()> {
    let args = [
        "--cross",
        "both",
        "--cutoff",
        "0",
        "2",
        "0.50000006",
        "--cells",
        "slow",
        "adam",
        "--passes",
        "1",
        "16",
    ]
    .map(String::from);
    let (arm, args) = Study::parse(&args)?;
    let (plan, rest) = Schedule::parse(args)?;
    assert!(rest.is_empty());
    assert!(plan.cells.is_some() && plan.routing.is_some());
    plan.check_paired(arm)?;
    assert!(plan.check_paired(Some(Study::Local)).is_err());
    let plain = Schedule {
        routing: None,
        ..plan
    };
    assert!(plain.check_paired(Some(Study::Fixed)).is_err());
    let same = Schedule {
        cells: None,
        ..plain
    };
    same.check_paired(Some(Study::Local))?;
    for changed in [
        Schedule {
            drive: Some(Drive::REFERENCE),
            ..plan
        },
        Schedule { batch: 4, ..plan },
    ] {
        assert!(changed.check_paired(arm).is_err());
    }
    Ok(())
}
