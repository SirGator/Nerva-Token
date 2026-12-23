use super::{CONTEXT, normalize, windows_with_context};
use nerva_token::{
    TokenModel, TokenResult, export_model, load_exported_model, load_exported_model_with_expanded_synapses,
    load_training_file, save_training_file,
};
use std::{collections::BTreeMap, fs, num::NonZeroUsize, path::Path, time::Instant};

const WINDOW_COUNT: usize = 64;
const TRIALS: usize = 5;

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, document, flags @ ..] = args else {
        return Err("usage: train_text --profile-cuda MODEL TEST [--context=N] [--windows=N] [--lanes=N] [--trials=N]".into());
    };
    let mut context = NonZeroUsize::new(CONTEXT).unwrap();
    let mut count = WINDOW_COUNT;
    let mut lanes = None;
    let mut trials = TRIALS;
    for flag in flags {
        let (option, value) = flag.split_once('=').ok_or("expected --option=N")?;
        let value = value.parse::<NonZeroUsize>()?;
        match option {
            "--context" => context = value,
            "--windows" => count = value.get(),
            "--lanes" => lanes = Some(value.get()),
            "--trials" => trials = value.get(),
            _ => return Err(format!("unknown profile option {option}").into()),
        }
    }
    let (mut cpu, tokenizer) = load_exported_model(path)?;
    let (mut gpu, _) = load_exported_model(path)?;
    gpu.use_cuda(0)?;
    let text = normalize(&fs::read_to_string(document)?);
    let tokens = tokenizer.encode(&text)?;
    let windows: Vec<_> = windows_with_context(&tokens, context)
        .take(count)
        .map(<[_]>::to_vec)
        .collect();
    if windows.len() != count {
        return Err(format!("CUDA profiling requires {count} evaluation windows").into());
    }
    let mut backends = [("cpu", &mut cpu), ("cuda", &mut gpu)];
    let predicted: usize = windows.iter().map(|window| window.len() - 1).sum();
    let reference = evaluate(backends[0].1, &windows, 1)?;
    if reference.iter().map(|row| row.0).sum::<usize>() != predicted {
        return Err("CPU reference did not score every target".into());
    }
    println!(
        "lanes\tbackend\tpredictions\tmedian_ms\ttokens_per_second\tmin_ms\tmax_ms\tmax_window_loss_delta\tmax_window_correct_delta"
    );
    let lanes = lanes.as_slice();
    let defaults = [1, 4, 16, 64];
    for &lanes in if lanes.is_empty() { &defaults } else { lanes } {
        let mut times = vec![[0.0; 2]; trials];
        let mut loss_deltas = [0.0_f32; 2];
        let mut correct_deltas = [0; 2];
        for (_, model) in &mut backends {
            evaluate(model, &windows, lanes)?;
        }
        for (trial, elapsed) in times.iter_mut().enumerate() {
            for offset in 0..backends.len() {
                let index = (trial + offset) % backends.len();
                let start = Instant::now();
                let scores = evaluate(backends[index].1, &windows, lanes)?;
                elapsed[index] = start.elapsed().as_secs_f64();
                if scores.len() != reference.len() {
                    return Err("CPU and CUDA returned different window counts".into());
                }
                for (&(tokens, correct, loss), &(target, hits, baseline)) in
                    scores.iter().zip(&reference)
                {
                    if tokens != target {
                        return Err("CPU and CUDA scored different token counts".into());
                    }
                    let delta = (loss - baseline).abs();
                    if !delta.is_finite() || delta > 0.00002 {
                        return Err(format!("CPU/CUDA loss differs by {delta}").into());
                    }
                    loss_deltas[index] = loss_deltas[index].max(delta);
                    correct_deltas[index] = correct_deltas[index].max(correct.abs_diff(hits));
                }
            }
        }
        for (index, (backend, _)) in backends.iter().enumerate() {
            let mut timings: Vec<_> = times.iter().map(|trial| trial[index]).collect();
            timings.sort_by(f64::total_cmp);
            let elapsed = timings[trials / 2];
            println!(
                "{lanes}\t{backend}\t{predicted}\t{:.3}\t{:.2}\t{:.3}\t{:.3}\t{:.9}\t{}",
                elapsed * 1_000.0,
                predicted as f64 / elapsed,
                timings[0] * 1_000.0,
                timings[trials - 1] * 1_000.0,
                loss_deltas[index],
                correct_deltas[index]
            );
        }
    }
    Ok(())
}

/// Time identical independent CPU and CUDA training updates from one archive.
pub(super) fn train(args: &[String]) -> TokenResult<()> {
    const CONTEXT: usize = 256;
    const TRIALS: usize = 3;

    let [path, document, lanes @ ..] = args else {
        return Err("usage: train_text --profile-cuda-train CHECKPOINT TRAIN [LANES ...]".into());
    };
    let default_lanes = [NonZeroUsize::new(2).unwrap(), NonZeroUsize::new(4).unwrap()];
    let requested = lanes.iter().map(|value| value.parse::<NonZeroUsize>())
        .collect::<Result<Vec<_>, _>>()?;
    let batches = if requested.is_empty() { &default_lanes[..] } else { &requested };

    let (_, tokenizer) = load_training_file(path)?;
    let tokens = tokenizer.encode(&normalize(&fs::read_to_string(document)?))?;
    let windows: Vec<_> = tokens.chunks_exact(CONTEXT + 1)
        .take(batches.iter().map(|lanes| lanes.get()).max().unwrap())
        .map(<[_]>::to_vec)
        .collect();
    if batches.iter().any(|lanes| lanes.get() > windows.len()) {
        return Err("training document needs one complete window per profiling lane".into());
    }

    println!("lanes\ttrial\tbackend\tpredictions\tseconds\tpredictions_per_second\tloss");
    for &lanes in batches {
        let expected = lanes.get() * CONTEXT;
        for trial in 0..TRIALS {
            let mut losses = [0.0_f32; 2];
            for index in 0..2 {
                let backend = (trial + index) % 2;
                let (mut model, _) = load_training_file(path)?;
                if backend == 1 {
                    model.use_cuda(0)?;
                }
                let start = Instant::now();
                let report = model.train_batch_through_sequence_parallel(
                    &windows[..lanes.get()], lanes, None, None,
                )?;
                let seconds = start.elapsed().as_secs_f64();
                if report.tokens != expected || !report.loss.is_finite() {
                    return Err("training benchmark did not score every target with finite loss".into());
                }
                losses[backend] = report.loss;
                let name = ["cpu", "cuda"][backend];
                println!("{lanes}\t{trial}\t{name}\t{expected}\t{seconds:.6}\t{:.2}\t{:.9}",
                         expected as f64 / seconds, report.loss);
            }
            if (losses[0] - losses[1]).abs() > 0.00002 {
                return Err("CPU/CUDA training losses differ".into());
            }
        }
    }
    Ok(())
}

/// Time checkpointed CUDA updates and save the final model and training state.
pub(super) fn train_replay(args: &[String]) -> TokenResult<()> {
    let [path, document, output, segment, targets, offsets @ ..] = args else {
        return Err("usage: train_text --profile-cuda-replay CHECKPOINT TRAIN OUTPUT SEGMENT TARGETS [--updates=N] [--windows-per-update=N] OFFSET...".into());
    };
    let (updates, offsets) = match offsets.split_first() {
        Some((arg, rest)) if arg.starts_with("--updates=") => (
            arg.trim_start_matches("--updates=").parse::<NonZeroUsize>()?, rest,
        ),
        _ => (NonZeroUsize::MIN, offsets),
    };
    let (windows_per_update, offsets) = match offsets.split_first() {
        Some((arg, rest)) if arg.starts_with("--windows-per-update=") => (
            Some(arg["--windows-per-update=".len()..].parse::<NonZeroUsize>()?.get()), rest,
        ),
        _ => (None, offsets),
    };
    if let Some(size) = windows_per_update
        && size.checked_mul(updates.get()) != Some(offsets.len())
    {
        return Err("provide exactly one group of offsets per update".into());
    }
    if offsets.is_empty() {
        return Err("CUDA replay profiling needs at least one window offset".into());
    }
    let segment = segment.parse::<NonZeroUsize>()?;
    let targets = targets.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer) = load_training_file(path)?;
    let tokens = tokenizer.encode(&normalize(&fs::read_to_string(document)?))?;
    let windows = offsets.iter().map(|offset| -> TokenResult<_> {
        let start = offset.parse::<usize>()?;
        let end = start.checked_add(targets).ok_or("training window overflow")?;
        Ok(tokens.get(start..=end).ok_or("training window exceeds the document")?.to_vec())
    }).collect::<TokenResult<Vec<_>>>()?;
    let expected = windows_per_update.unwrap_or(offsets.len()).checked_mul(targets).ok_or("training target count overflow")?;
    let total_targets = expected.checked_mul(updates.get()).ok_or("training target count overflow")?;
    model.use_cuda(0)?;
    let start = Instant::now();
    let mut profile = nerva_token::CheckpointedTrainingProfile::default();
    let mut loss = 0.0_f64;
    for update in 1..=updates.get() {
        let batch = if let Some(size) = windows_per_update {
            &windows[(update - 1) * size..update * size]
        } else {
            &windows
        };
        let (report, phases) = model.train_batch_checkpointed_profiled(batch, segment)?;
        if report.tokens != expected || !report.loss.is_finite() {
            return Err("replay benchmark did not score every target with finite loss".into());
        }
        loss += f64::from(report.loss);
        profile.preparation += phases.preparation;
        profile.accumulation += phases.accumulation;
        profile.gradient_preparation += phases.gradient_preparation;
        profile.optimizer += phases.optimizer;
        profile.initial_forward += phases.initial_forward;
        profile.replay_forward += phases.replay_forward;
        profile.replay_backward += phases.replay_backward;
        profile.replay_recorded_steps += phases.replay_recorded_steps;
        profile.peak_replay_edge_field_bytes = profile
            .peak_replay_edge_field_bytes
            .max(phases.peak_replay_edge_field_bytes);
        if updates.get() > 1 {
            eprintln!("replay_update={update} targets={} loss={:.9}", report.tokens, report.loss);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let output = Path::new(output);
    fs::create_dir(output)?;
    export_model(&model, &tokenizer, output.join("model.nt"))?;
    save_training_file(&model, &tokenizer, output.join("training.nt"))?;
    println!("targets\tloss\tseconds");
    println!("{total_targets}\t{:.9}\t{elapsed:.6}", loss / updates.get() as f64);
    eprintln!(
        "preparation={:.6} accumulation={:.6} gradient_preparation={:.6} optimizer={:.6}",
        profile.preparation.as_secs_f64(), profile.accumulation.as_secs_f64(),
        profile.gradient_preparation.as_secs_f64(), profile.optimizer.as_secs_f64(),
    );
    eprintln!(
        "initial_forward={:.6} replay_forward={:.6} replay_backward={:.6}",
        profile.initial_forward.as_secs_f64(), profile.replay_forward.as_secs_f64(),
        profile.replay_backward.as_secs_f64(),
    );
    eprintln!(
        "replay_recorded_steps={} peak_replay_edge_field_bytes={}",
        profile.replay_recorded_steps, profile.peak_replay_edge_field_bytes,
    );
    Ok(())
}

/// Profile generation from distinct document prompts that share their first token.
pub(super) fn generate(args: &[String]) -> TokenResult<()> {
    const REQUESTS: usize = 16;
    const PROMPT_TOKENS: usize = 12;
    const NEW_TOKENS: usize = 32;

    let [path, document, flags @ ..] = args else {
        return Err(
            "usage: train_text --profile-cuda-generate MODEL TEST [--expanded-synapses] [--sliding-prompts] [--component-times] [--lanes=N]".into(),
        );
    };
    let mut expanded = false;
    let mut sliding = false;
    let mut component_times = false;
    let mut lanes_override = None;
    for flag in flags {
        match flag.as_str() {
            "--expanded-synapses" => expanded = true,
            "--sliding-prompts" => sliding = true,
            "--component-times" => component_times = true,
            _ => {
                let value = flag.strip_prefix("--lanes=")
                    .ok_or_else(|| format!("unknown generation profile option {flag}"))?;
                let lanes = value.parse::<usize>()?;
                if !(1..=REQUESTS).contains(&lanes) {
                    return Err("lane count must be between one and the number of requests".into());
                }
                lanes_override = Some(lanes);
            }

        }
    }
    let load = |path: &str| {
        if expanded {
            load_exported_model_with_expanded_synapses(path)
        } else {
            load_exported_model(path)
        }
    };
    let (mut cpu, tokenizer) = load(path)?;
    let (mut gpu, _) = load(path)?;
    let amplitude_bytes = cpu.execution().edges().amplitude_storage_bytes();
    gpu.use_cuda(0)?;
    let text = normalize(&fs::read_to_string(document)?);
    let tokens = tokenizer.encode(&text)?;
    let mut groups = BTreeMap::<usize, Vec<Vec<usize>>>::new();
    let stride = if sliding { 1 } else { PROMPT_TOKENS };
    for prompt in tokens.windows(PROMPT_TOKENS).step_by(stride) {
        let group = groups.entry(prompt[0]).or_default();
        if group.len() < REQUESTS && !group.iter().any(|suffix| suffix == &prompt[1..]) {
            group.push(prompt[1..].to_vec());
        }
    }
    let (first, suffixes) = groups
        .into_iter()
        .find(|(_, suffixes)| suffixes.len() == REQUESTS)
        .ok_or("document needs 16 distinct prompts sharing their first token")?;
    let prefix = [first];
    for suffix in &suffixes {
        let prompt: Vec<_> = prefix.iter().chain(suffix).copied().collect();
        eprintln!("profile_prompt={prompt:?} text={:?}", tokenizer.decode(&prompt)?);
    }
    let expected_length = PROMPT_TOKENS + NEW_TOKENS;
    let run = |model: &mut TokenModel, lanes: usize| -> TokenResult<_> {
        let mut results = Vec::with_capacity(suffixes.len());
        let mut work = [0.0; 2];
        let mut projections = 0;
        for batch in suffixes.chunks(lanes) {
            if component_times {
                let (continuations, profile) = model.greedy_declarative_branches_packed_profiled(
                    &prefix, batch, NEW_TOKENS, None,
                )?;
                results.extend(continuations);
                work[0] += profile.backbone_time.as_secs_f64();
                work[1] += profile.output_projection_time.as_secs_f64();
                projections += profile.output_projections;
            } else {
                results.extend(model.greedy_declarative_branches_packed(&prefix, batch, NEW_TOKENS, None)?);
            }
        }
        if component_times && projections != suffixes.len() * NEW_TOKENS {
            return Err("profile recorded a different number of vocabulary projections".into());
        }
        if results.len() != suffixes.len()
            || results.iter().zip(&suffixes).any(|(result, suffix)| {
                result.len() != expected_length
                    || result[0] != first
                    || result[1..PROMPT_TOKENS] != *suffix
            })
        {
            return Err("generation did not return every prompt and its full continuation".into());
        }
        Ok((results, work))
    };
    let mut backends = [("cpu", &mut cpu), ("cuda", &mut gpu)];
    let reference = if expanded {
        let (mut compact, _) = load_exported_model(path)?;
        run(&mut compact, 1)?.0
    } else {
        run(backends[0].1, 1)?.0
    };
    let generated = REQUESTS * NEW_TOKENS;
    println!(
        "lanes\tbackend\trequests\tprompt_tokens\tgenerated_tokens\tmedian_ms\ttokens_per_second\tmin_ms\tmax_ms\tmax_different_tokens\tmax_different_requests\tamplitude_bytes"
    );
    let default_lanes = [1, 4, REQUESTS];
    let lane_counts = lanes_override.as_ref().map_or(default_lanes.as_slice(), std::slice::from_ref);
    for &lanes in lane_counts {
        let mut times = [[0.0; 2]; TRIALS];
        let mut components = [[[0.0; 2]; 2]; TRIALS];
        let mut token_deltas = [0; 2];
        let mut request_deltas = [0; 2];
        for (_, model) in &mut backends {
            run(model, lanes)?;
        }
        for (trial, elapsed) in times.iter_mut().enumerate() {
            for offset in 0..backends.len() {
                let index = (trial + offset) % backends.len();
                let start = Instant::now();
                let (actual, work) = run(backends[index].1, lanes)?;
                elapsed[index] = start.elapsed().as_secs_f64();
                components[trial][index] = work;
                request_deltas[index] = request_deltas[index].max(
                    actual
                        .iter()
                        .zip(&reference)
                        .filter(|(left, right)| left != right)
                        .count(),
                );
                token_deltas[index] = token_deltas[index].max(
                    actual
                        .iter()
                        .flatten()
                        .zip(reference.iter().flatten())
                        .filter(|(left, right)| left != right)
                        .count(),
                );
            }
        }
        for (index, (backend, _)) in backends.iter().enumerate() {
            let mut timings = times.map(|trial| trial[index]);
            timings.sort_by(f64::total_cmp);
            let elapsed = timings[TRIALS / 2];
            if component_times {
                let median = |component| {
                    let mut values = components.map(|trial| trial[index][component]);
                    values.sort_by(f64::total_cmp);
                    values[TRIALS / 2] * 1_000.0
                };
                eprintln!(
                    "components lanes={lanes} backend={backend} backbone_ms={:.3} vocabulary_projection_ms={:.3}",
                    median(0), median(1)
                );
            }
            println!(
                "{lanes}\t{backend}\t{REQUESTS}\t{PROMPT_TOKENS}\t{generated}\t{:.3}\t{:.2}\t{:.3}\t{:.3}\t{}\t{}\t{amplitude_bytes}",
                elapsed * 1_000.0,
                generated as f64 / elapsed,
                timings[0] * 1_000.0,
                timings[TRIALS - 1] * 1_000.0,
                token_deltas[index],
                request_deltas[index]
            );
        }
    }
    Ok(())
}

fn evaluate(
    model: &mut TokenModel,
    windows: &[Vec<usize>],
    lanes: usize,
) -> TokenResult<Vec<(usize, usize, f32)>> {
    let mut scores = Vec::with_capacity(windows.len());
    for batch in windows.chunks(lanes) {
        scores.extend(
            model
                .evaluate_declarative_batch_packed(batch, 0, None)?
                .into_iter()
                .map(|(report, correct)| (report.tokens, correct, report.loss)),
        );
    }
    Ok(scores)
}
