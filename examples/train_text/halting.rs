use super::{EvaluationReadout, normalize, training_window, windows_with_context};
use nerva::{primitives::Weight, runtime::iterative::HaltingConfig, training::{GradientGrowth, GradientPruning}};
use nerva_token::{SplitMix64, TokenModel, TokenResult, export_model, load_training_file, save_training_file};
use std::{fs, num::NonZeroUsize, path::Path, time::Instant};

const TOLERANCES: [f32; 7] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];
const LARGER_TOLERANCES: [f32; 7] = [1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0];

fn policies(max_steps: u32, selection: &str) -> TokenResult<Vec<(&'static str, HaltingConfig)>> {
    let mut policies = vec![("full", HaltingConfig::fixed(max_steps))];
    policies.extend(
        (1..max_steps).map(|depth| ("constant", HaltingConfig::budget(depth, max_steps, 0))),
    );
    let adaptive = |tolerance| {
        (
            "adaptive",
            HaltingConfig::convergence(1, max_steps, tolerance),
        )
    };
    match selection {
        "sweep" => policies.extend(TOLERANCES.into_iter().map(adaptive)),
        "sweep-large" => policies.extend(LARGER_TOLERANCES.into_iter().map(adaptive)),
        "fixed" => {}
        value => {
            for tolerance in value.split(',') {
                let policy = adaptive(tolerance.parse::<f32>()?);
                policy.1.validate()?;
                policies.push(policy);
            }
        }
    }
    Ok(policies)
}

fn depth_counts(
    model: &mut TokenModel,
    windows: &[&[usize]],
    max_steps: u32,
) -> TokenResult<Vec<u64>> {
    let mut counts = vec![0; max_steps as usize];
    for window in windows {
        model.reset_state()?;
        for &token in &window[..window.len() - 1] {
            let depth = model.forward(token)?.steps;
            let index = depth.checked_sub(1).ok_or("a token executed zero steps")? as usize;
            *counts
                .get_mut(index)
                .ok_or("a token exceeded its hard step limit")? += 1;
        }
    }
    Ok(counts)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, context, target_budget, selection, documents @ ..] = args else {
        return Err("usage: train_text --score-halting MODEL CONTEXT TARGETS {sweep|sweep-large|fixed|TOLERANCE[,TOLERANCE...]} [--packed=LANES] [--cuda-device=N] DOCUMENT...".into());
    };
    let (packed, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--packed=") => (
            Some(arg.trim_start_matches("--packed=").parse::<NonZeroUsize>()?.get()), rest,
        ),
        _ => (None, documents),
    };
    let (cuda_device, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--cuda-device=") => (
            Some(arg.trim_start_matches("--cuda-device=").parse::<usize>()?), rest,
        ),
        _ => (None, documents),
    };
    if documents.is_empty() {
        return Err("at least one document is required".into());
    }
    let context = context.parse::<NonZeroUsize>()?;
    let targets = target_budget.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, cuda_device)?;
    let max_steps = model.config().steps;
    let policies = policies(max_steps, selection)?;
    if packed.is_some() {
        println!("document\tpolicy\tminimum\tmaximum\ttolerance\ttargets\tloss\tseconds\titerations\tpacked_iterations\tneuron_updates\tpeak_lanes");
    } else {
        println!("document\tpolicy\tminimum\tmaximum\ttolerance\ttargets\tloss\tseconds\titerations\tdepth_counts");
    }
    for document in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(document)?)?;
        let available = tokens.len().saturating_sub(1);
        if available < targets {
            return Err(format!(
                "{document} contains just {available} targets, expected {targets}"
            )
            .into());
        }
        let windows: Vec<_> = windows_with_context(&tokens[..=targets], context).collect();
        for &(name, config) in &policies {
            model.use_halting(config)?;
            if let Some(lanes) = packed {
                let windows = windows.iter().map(|window| window.to_vec()).collect::<Vec<_>>();
                let (loss, seconds, work) = score_packed(&mut model, &windows, lanes, targets)?;
                let neurons = u64::try_from(model.execution().edges().rows())?;
                let updates = work.lane_iterations.checked_mul(neurons).ok_or("neuron update count overflow")?;
                println!("{document:?}\t{name}\t{}\t{max_steps}\t{}\t{targets}\t{loss:.9}\t{seconds:.6}\t{}\t{}\t{updates}\t{}",
                    config.min_steps, config.tolerance, work.lane_iterations, work.packed_iterations, work.peak_active_lanes);
                continue;
            }
            model.evaluate(windows[0])?;
            let start = Instant::now();
            let mut total_loss = 0.0;
            for window in &windows {
                let report = model.evaluate(window)?;
                total_loss += f64::from(report.loss) * report.tokens as f64;
            }
            let seconds = start.elapsed().as_secs_f64();
            // Repeat the same reset windows to gather counters outside the timed path.
            let counts = depth_counts(&mut model, &windows, max_steps)?;
            if counts.iter().sum::<u64>() != targets as u64 || !total_loss.is_finite() {
                return Err("halting counters or loss are invalid".into());
            }
            let iterations: u64 = counts
                .iter()
                .enumerate()
                .map(|(index, count)| (index + 1) as u64 * count)
                .sum();
            let loss = total_loss / targets as f64;
            let counts = counts
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{document:?}\t{name}\t{}\t{max_steps}\t{}\t{targets}\t{loss:.9}\t{seconds:.6}\t{iterations}\t{counts}",
                config.min_steps, config.tolerance
            );
        }
    }
    Ok(())
}

fn score_packed(
    model: &mut TokenModel,
    windows: &[Vec<usize>],
    lanes: usize,
    targets: usize,
) -> TokenResult<(f64, f64, nerva_token::PackedGenerationProfile)> {
    use nerva_token::{DeclarativeReadout, PackedGenerationProfile};
    model.evaluate_declarative_batch_packed(&windows[..windows.len().min(lanes)], 0, DeclarativeReadout::Backbone)?;
    let start = Instant::now();
    let mut total_loss = 0.0;
    let mut work = PackedGenerationProfile::default();
    for batch in windows.chunks(lanes) {
        let (scores, profile) = model.evaluate_declarative_batch_packed_profiled(batch, 0, DeclarativeReadout::Backbone)?;
        for (report, _) in scores {
            total_loss += f64::from(report.loss) * report.tokens as f64;
        }
        work.lane_iterations += profile.lane_iterations;
        work.packed_iterations += profile.packed_iterations;
        work.token_transitions += profile.token_transitions;
        work.peak_active_lanes = work.peak_active_lanes.max(profile.peak_active_lanes);
    }
    let seconds = start.elapsed().as_secs_f64();
    if work.token_transitions != targets || !total_loss.is_finite() {
        return Err("packed halting counters or loss are invalid".into());
    }
    Ok((total_loss / targets as f64, seconds, work))
}

pub(super) fn probe_depth(args: &[String]) -> TokenResult<()> {
    let [path, context, count, documents @ ..] = args else {
        return Err("usage: train_text --probe-halting-depth MODEL CONTEXT TARGETS [--followup=N] DOCUMENT...".into());
    };
    let (followup, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--followup=") => (
            arg.trim_start_matches("--followup=").parse::<usize>()?, rest,
        ),
        _ => (0, documents),
    };
    if documents.is_empty() {
        return Err("at least one document is required".into());
    }
    let context = context.parse::<NonZeroUsize>()?;
    let count = count.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, None)?;
    if model.vocab_size() < 2 {
        return Err("confidence margin requires at least two vocabulary tokens".into());
    }
    println!("document\tposition\tshallow_margin\tshallow_loss\tfull_loss\tfollowup_tokens\tfollowup_loss_delta\tinput_token\tactivity");
    for path in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(path)?)?;
        let tokens = tokens.get(..=count).ok_or("document has insufficient targets")?;
        let mut start = 0;
        for window in windows_with_context(tokens, context) {
            model.visit_depth_activity_followup(window, followup, |position, shallow, full, short_tail, full_tail, activity| {
                let (top, second) = shallow.logits.iter().copied().fold(
                    (f32::NEG_INFINITY, f32::NEG_INFINITY),
                    |(top, second), value| if value > top { (value, top) } else { (top, second.max(value)) },
                );
                let target = window[position + 1];
                let delta: f64 = short_tail.iter().zip(full_tail).enumerate().map(|(index, (short, full))| {
                    let target = window[position + index + 2];
                    next_loss(&short.logits, target) - next_loss(&full.logits, target)
                }).sum();
                println!("{path:?}\t{}\t{:.9}\t{:.9}\t{:.9}\t{}\t{delta:.9}\t{}\t{activity:.17}",
                         start + position, top - second, next_loss(&shallow.logits, target),
                         next_loss(&full.logits, target), full_tail.len(), window[position]);
                Ok(())
            })?;
            start += window.len() - 1;
        }
    }
    Ok(())
}

fn next_loss(logits: &[f32], target: usize) -> f64 {
    let top = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum: f64 = logits.iter().map(|&value| (f64::from(value) - top).exp()).sum();
    top + sum.ln() - f64::from(logits[target])
}

fn load_token_mask(ids: &str, vocabulary: usize) -> TokenResult<Vec<bool>> {
    let mut mask = vec![false; vocabulary];
    for id in ids.split_whitespace() {
        let index = id.parse::<usize>()?;
        let enabled = mask.get_mut(index).ok_or("halt token ID exceeds vocabulary")?;
        if std::mem::replace(enabled, true) {
            return Err("duplicate halt token ID".into());
        }
    }
    Ok(mask)
}

pub(super) fn score_token_policy(args: &[String]) -> TokenResult<()> {
    let [path, context, count, ids, documents @ ..] = args else {
        return Err("usage: train_text --score-token-halting MODEL CONTEXT TARGETS TOKEN_IDS DOCUMENT...".into());
    };
    if documents.is_empty() {
        return Err("at least one document is required".into());
    }
    let context = context.parse::<NonZeroUsize>()?;
    let count = count.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, None)?;
    let early = load_token_mask(&fs::read_to_string(ids)?, model.vocab_size())?;
    let limit = model.config().steps;
    if limit < 2 {
        return Err("token halting requires at least two steps".into());
    }
    let full = HaltingConfig::fixed(limit);
    let short = HaltingConfig::budget(1, limit, 0);
    println!("document\ttargets\titerations\tearly\tloss");
    for path in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(path)?)?;
        let tokens = tokens.get(..=count).ok_or("document has insufficient targets")?;
        let mut steps = 0;
        let mut stopped = 0;
        let mut loss = 0.0;
        for window in windows_with_context(tokens, context) {
            model.reset_state()?;
            for pair in window.windows(2) {
                let halt = early[pair[0]];
                model.use_halting(if halt { short } else { full })?;
                let step = model.forward(pair[0])?;
                let expected = if halt { 1 } else { limit };
                if step.steps != expected {
                    return Err("runtime did not honor the selected token depth".into());
                }
                steps += u64::from(step.steps);
                stopped += usize::from(halt);
                loss += next_loss(&step.logits, pair[1]);
            }
        }
        println!("{path:?}\t{count}\t{steps}\t{stopped}\t{:.9}", loss / count as f64);
    }
    Ok(())
}

pub(super) fn generate_token_policy(args: &[String]) -> TokenResult<()> {
    let [path, ids, documents @ ..] = args else {
        return Err("usage: train_text --generate-token-halting MODEL TOKEN_IDS DOCUMENT...".into());
    };
    if documents.is_empty() {
        return Err("at least one document is required".into());
    }
    const PROMPT: usize = 48;
    const CONTINUATION: usize = 64;
    const PROMPTS: usize = 8;
    const STRIDE: usize = 128;
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, None)?;
    let early = load_token_mask(&fs::read_to_string(ids)?, model.vocab_size())?;
    let full = vec![false; early.len()];
    println!("document\toffset\tprompt_tokens\tgenerated_tokens\tfull_steps\tpolicy_steps\tshared_head\tfull_text\tpolicy_text");
    for path in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(path)?)?;
        for start in (0..PROMPTS).map(|index| index * STRIDE) {
            let prompt = tokens.get(start..start + PROMPT).ok_or("document has insufficient prompts")?;
            let (baseline, full_steps) = model.greedy_with_token_halting(prompt, CONTINUATION, &full)?;
            let (candidate, policy_steps) = model.greedy_with_token_halting(prompt, CONTINUATION, &early)?;
            let baseline = &baseline[PROMPT..];
            let candidate = &candidate[PROMPT..];
            let shared = baseline.iter().zip(candidate).take_while(|(a, b)| a == b).count();
            println!("{path:?}\t{start}\t{PROMPT}\t{CONTINUATION}\t{full_steps}\t{policy_steps}\t{shared}\t{:?}\t{:?}",
                     tokenizer.decode(baseline)?, tokenizer.decode(candidate)?);
        }
    }
    Ok(())
}

pub(super) fn score_activity_policy(args: &[String]) -> TokenResult<()> {
    let [path, context, count, direction, threshold, documents @ ..] = args else {
        return Err("usage: train_text --score-activity-halting MODEL CONTEXT TARGETS {low|high|full} THRESHOLD DOCUMENT...".into());
    };
    if documents.is_empty() {
        return Err("at least one document is required".into());
    }
    let rule = match direction.as_str() {
        "full" => None,
        "low" => Some((threshold.parse::<f64>()?, false)),
        "high" => Some((threshold.parse::<f64>()?, true)),
        _ => return Err("direction must be low, high or full".into()),
    };
    let context = context.parse::<NonZeroUsize>()?;
    let count = count.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, None)?;
    println!("document\ttargets\titerations\tearly\tloss");
    for path in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(path)?)?;
        let tokens = tokens.get(..=count).ok_or("document has insufficient targets")?;
        let mut totals = (0.0, 0, 0);
        for window in windows_with_context(tokens, context) {
            let (loss, steps, early) = model.score_activity_halting(window, rule)?;
            totals.0 += loss * (window.len() - 1) as f64;
            totals.1 += steps;
            totals.2 += early;
        }
        println!("{path:?}\t{count}\t{}\t{}\t{:.9}", totals.1, totals.2, totals.0 / count as f64);
    }
    Ok(())
}

fn fit_policy(mode: &str, update: usize, max_steps: u32) -> TokenResult<HaltingConfig> {
    match mode {
        "full" => Ok(HaltingConfig::fixed(max_steps)),
        "alternating" if max_steps < 2 => Err("alternating depth requires at least two steps".into()),
        "alternating" if update % 2 == 0 => Ok(HaltingConfig::budget(1, max_steps, 0)),
        "alternating" => Ok(HaltingConfig::fixed(max_steps)),
        _ => Err("training depth must be full or alternating".into()),
    }
}

fn routing_stage(update: usize, updates: usize, count: usize) -> usize {
    ((update as u128 * count as u128) / updates as u128) as usize
}

pub(super) fn fit(args: &[String]) -> TokenResult<()> {
    let [checkpoint, output, updates, mode, documents @ ..] = args else {
        return Err("usage: train_text --fit-halting-depth CHECKPOINT EXPORT UPDATES {full|alternating} [--training-export=CHECKPOINT] [--incoming-budget=N[,N...]|--grow-at=UPDATE|--prune-at=UPDATE:COUNT] TRAIN...".into());
    };
    let (training_export, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--training-export=") => (
            Some(Path::new(arg.trim_start_matches("--training-export="))), rest,
        ),
        _ => (None, documents),
    };
    if let Some(path) = training_export
        && (path.as_os_str().is_empty() || path == Path::new(output) || path.exists())
    {
        return Err("provide a distinct new path for the training export".into());
    }
    let (structure_at, removals, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--grow-at=") => (
            Some(arg.trim_start_matches("--grow-at=").parse::<NonZeroUsize>()?.get()), None, rest,
        ),
        Some((arg, rest)) if arg.starts_with("--prune-at=") => {
            let (at, count) = arg.trim_start_matches("--prune-at=").split_once(':')
                .ok_or("pruning requires UPDATE:COUNT")?;
            (Some(at.parse::<NonZeroUsize>()?.get()), Some(count.parse::<NonZeroUsize>()?), rest)
        }
        _ => (None, None, documents),
    };
    let (incoming, documents) = match documents.split_first() {
        Some((arg, rest)) if arg.starts_with("--incoming-budget=") => (
            arg.trim_start_matches("--incoming-budget=").split(',')
                .map(str::parse::<NonZeroUsize>).collect::<Result<Vec<_>, _>>()?, rest,
        ),
        _ => (Vec::new(), documents),
    };
    const CONTEXT: usize = 48;
    const BATCH: usize = 2;
    let updates = updates.parse::<NonZeroUsize>()?.get();
    if documents.is_empty() || Path::new(output).exists() {
        return Err("provide training documents and a new export path".into());
    }
    if incoming.len() > updates || incoming.windows(2).any(|pair| pair[0] <= pair[1]) {
        return Err("routing curriculum requires strictly decreasing budgets and at least one update per stage".into());
    }
    if let Some(at) = structure_at
        && (at >= updates || mode != "full" || !incoming.is_empty())
    {
        return Err("structure changes require full depth, archive routing and at least one later update".into());
    }
    let (mut model, tokenizer) = load_training_file(checkpoint)?;
    let growth = if structure_at.is_some() && removals.is_none() {
        Some(GradientGrowth {
            minimum_descent: 0.0,
            max_neurons: model.execution().network().neuron_count().checked_add(1)
                .ok_or("relay exceeds neuron capacity")?,
            initial_weight: Weight::new(0.01)?,
        })
    } else {
        None
    };
    let pruning = removals.map(|count| GradientPruning {
        max_weight: Weight::MAX,
        max_importance: f32::MAX,
        max_removals: count.get(),
    });
    let max_steps = model.config().steps;
    fit_policy(mode, 0, max_steps)?;
    let tokens = documents.iter().map(|document| {
        let tokens = tokenizer.encode(&normalize(&fs::read_to_string(document)?))?;
        if tokens.len() <= CONTEXT {
            return Err("training document needs at least one full window".into());
        }
        Ok(tokens)
    }).collect::<TokenResult<Vec<_>>>()?;
    let windows: usize = tokens.iter().map(|document| document.len() - CONTEXT).sum();
    let mut random = SplitMix64::new(73);
    let mut targets = 0;
    let mut minimum_depth_targets = 0;
    let mut stage = None;
    let mut training_edge_slots = 0_u128;
    let training_start = Instant::now();
    for update in 0..updates {
        if !incoming.is_empty() {
            let next = routing_stage(update, updates, incoming.len());
            if stage != Some(next) {
                stage = Some(next);
                model.use_training_routing_budget(Some(incoming[next]))?;
                if incoming.len() > 1 {
                    println!("routing_stage_start={update} incoming_budget={}", incoming[next]);
                }
            }
        }
        let policy = fit_policy(mode, update, max_steps)?;
        model.use_halting(policy)?;
        let batch = (0..BATCH).map(|_| {
            let position = (random.next_u64() % windows as u64) as usize;
            training_window(&tokens, CONTEXT, position).expect("sampled window exists").to_vec()
        }).collect::<Vec<_>>();
        let edges_before = model.execution().edges().len();
        let report = if structure_at == Some(update + 1) {
            let (report, plan) = model.train_batch_through_sequence_with_structure_plan(&batch, growth, pruning)?;
            if let Some(count) = removals {
                if plan.removed_synapses.len() != count.get() || !plan.removed_neurons.is_empty() {
                    return Err(format!(
                        "pruning expected {count} synapse removals and no neuron removals, planned {} synapse and {} neuron removals",
                        plan.removed_synapses.len(), plan.removed_neurons.len()
                    ).into());
                }
                println!("prune_update={} removed_synapses={count}", update + 1);
            } else {
                if plan.neurons.len() != 1 || plan.synapses.len() != 2 {
                    return Err("expected exactly one relay with two connections".into());
                }
                println!("growth_update={} added_neurons=1 added_synapses=2", update + 1);
            }
            report
        } else {
            model.train_batch_supervised_suffix(&batch, 0)?
        };
        if let Some(current) = stage
            && model.execution().config().routing.incoming_budget != Some(incoming[current])
        {
            return Err("training update changed the incoming routing budget".into());
        }
        if report.tokens != BATCH * CONTEXT || !report.loss.is_finite() {
            return Err("depth fit produced invalid target counts or loss".into());
        }
        if mode == "full" {
            training_edge_slots += edges_before as u128 * report.tokens as u128 * u128::from(max_steps);
        }
        targets += report.tokens;
        if policy.min_steps < max_steps {
            minimum_depth_targets += report.tokens;
        }
        if (update + 1) % 8 == 0 || update + 1 == updates {
            eprintln!("depth_update={} targets={targets} loss={:.9}", update + 1, report.loss);
        }
    }
    if mode == "full" {
        println!("training_edge_slots={training_edge_slots} training_seconds={:.6}", training_start.elapsed().as_secs_f64());
    }
    model.use_halting(HaltingConfig::fixed(max_steps))?;
    if let Some(path) = training_export {
        save_training_file(&model, &tokenizer, path)?;
    }
    export_model(&model, &tokenizer, output)?;
    if let Some(&budget) = incoming.last() {
        let (exported, _, _) = EvaluationReadout::Plain.load_on_device(output, None)?;
        if exported.execution().config().routing.incoming_budget != Some(budget) {
            return Err("export changed the incoming routing budget".into());
        }
        println!("incoming_budget={budget}");
    }
    println!("updates={updates} targets={targets} minimum_depth_targets={minimum_depth_targets} max_steps={max_steps}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_curriculum_uses_every_stage_and_reaches_the_final_budget() {
        let stages: Vec<_> = (0..32).map(|update| routing_stage(update, 32, 3)).collect();
        assert_eq!(stages.iter().filter(|&&stage| stage == 0).count(), 11);
        assert_eq!(stages.iter().filter(|&&stage| stage == 1).count(), 11);
        assert_eq!(stages[22..], [2; 10]);
    }

    #[test]
    fn depth_probe_replays_the_full_trace_and_restores_policy() -> TokenResult<()> {
        let size = nerva_token::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        let sequence = [1, 2, 1, 3];
        let reference = sequence[..3].iter().map(|&token| model.forward(token)).collect::<TokenResult<Vec<_>>>()?;
        let short = HaltingConfig::budget(1, 2, 0);
        model.use_halting(short)?;
        model.visit_depth_comparison(&sequence, |index, shallow, deep| {
            assert_eq!(shallow.steps, 1);
            assert_eq!(deep.logits, reference[index].logits);
            Ok(())
        })?;
        assert_eq!(model.execution().config().halting, short);
        model.visit_depth_followup(&sequence, 2, |index, _, deep, short_tail, full_tail| {
            assert_eq!(deep.logits, reference[index].logits);
            assert_eq!(short_tail.len(), reference.len() - index - 1);
            for (step, expected) in full_tail.iter().zip(&reference[index + 1..]) {
                assert_eq!(step.logits, expected.logits);
            }
            Ok(())
        })?;
        assert_eq!(model.execution().config().halting, short);
        Ok(())
    }

    #[test]
    fn activity_scorer_respects_the_cap_and_restores_the_original_policy() -> TokenResult<()> {
        let size = nerva_token::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        model.enter_inference();
        let sequence = [1, 2, 1, 3];
        let full = model.score_activity_halting(&sequence, None)?;
        assert_eq!((full.1, full.2), (6, 0));
        let short = model.score_activity_halting(&sequence, Some((0.0, true)))?;
        assert_eq!((short.1, short.2), (3, 3));
        assert_eq!(model.execution().config().halting, HaltingConfig::fixed(2));
        let never = model.score_activity_halting(&sequence, Some((f64::MAX, true)))?;
        assert_eq!(never, full);
        Ok(())
    }

    #[test]
    fn token_halting_mask_rejects_duplicate_and_unknown_ids() -> TokenResult<()> {
        assert_eq!(load_token_mask("1 3", 4)?, [false, true, false, true]);
        assert!(load_token_mask("4", 4).is_err());
        assert!(load_token_mask("1 1", 4).is_err());
        Ok(())
    }

    #[test]
    fn fit_schedules_preserve_the_hard_limit() -> TokenResult<()> {
        assert_eq!(fit_policy("full", 0, 4)?, HaltingConfig::fixed(4));
        assert_eq!(fit_policy("alternating", 0, 4)?, HaltingConfig::budget(1, 4, 0));
        assert_eq!(fit_policy("alternating", 1, 4)?, HaltingConfig::fixed(4));
        assert!(fit_policy("alternating", 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn held_out_mode_reruns_only_the_selected_tolerance_and_fixed_controls() -> TokenResult<()> {
        let selected = policies(4, "0.03")?;
        assert_eq!(selected.len(), 5);
        assert_eq!(selected[0].1, HaltingConfig::fixed(4));
        assert_eq!(selected[3].1, HaltingConfig::budget(3, 4, 0));
        assert_eq!(selected[4].1, HaltingConfig::convergence(1, 4, 0.03));
        assert!(policies(2, "NaN").is_err());
        assert!(policies(2, "-0.1").is_err());
        Ok(())
    }

    #[test]
    fn depth_counts_match_scored_transitions_with_fixed_policies() -> TokenResult<()> {
        let size = nerva_token::ModelSize {
            neurons: 16,
            layers: 4,
            degree: 4,
            steps: 2,
            context_length: 6,
            vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        let tokens = [1, 2, 1, 3, 0, 3];
        let windows: Vec<_> =
            windows_with_context(&tokens, NonZeroUsize::new(3).unwrap()).collect();
        for ((_, config), expected) in policies(2, "fixed")?.into_iter().zip([[0, 5], [5, 0]]) {
            model.use_halting(config)?;
            let scored = windows.iter().try_fold(0, |sum, tokens| {
                Ok::<_, Box<dyn std::error::Error>>(sum + model.evaluate(tokens)?.tokens)
            })?;
            let counts = depth_counts(&mut model, &windows, config.max_steps)?;
            assert_eq!(counts, expected);
            assert_eq!(counts.iter().sum::<u64>(), scored as u64);
            let packed_windows = windows.iter().map(|window| window.to_vec()).collect::<Vec<_>>();
            let (_, _, profile) = score_packed(&mut model, &packed_windows, 2, scored)?;
            let depth = u64::from(config.min_steps);
            assert_eq!(profile.lane_iterations, 5 * depth);
            assert_eq!(profile.packed_iterations, 3 * depth);
            assert_eq!(profile.peak_active_lanes, 2);
        }
        Ok(())
    }
}
