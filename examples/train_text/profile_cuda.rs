use super::{full_evaluation_windows, normalize};
use nerva_token::{TokenModel, TokenResult, load_exported_model};
use std::{fs, time::Instant};

const WINDOW_COUNT: usize = 64;
const TRIALS: usize = 5;

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, document] = args else {
        return Err("usage: train_text --profile-cuda MODEL TEST".into());
    };
    let (mut cpu, tokenizer) = load_exported_model(path)?;
    let (mut gpu, _) = load_exported_model(path)?;
    gpu.use_cuda(0)?;
    let text = normalize(&fs::read_to_string(document)?);
    let tokens = tokenizer.encode(&text)?;
    let windows: Vec<_> = full_evaluation_windows(&tokens)
        .take(WINDOW_COUNT)
        .map(<[_]>::to_vec)
        .collect();
    if windows.len() != WINDOW_COUNT {
        return Err("CUDA profiling requires 64 evaluation windows".into());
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
    for lanes in [1, 4, 16, 64] {
        let mut times = [[0.0; 2]; TRIALS];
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
            let mut timings = times.map(|trial| trial[index]);
            timings.sort_by(f64::total_cmp);
            let elapsed = timings[TRIALS / 2];
            println!(
                "{lanes}\t{backend}\t{predicted}\t{:.3}\t{:.2}\t{:.3}\t{:.3}\t{:.9}\t{}",
                elapsed * 1_000.0,
                predicted as f64 / elapsed,
                timings[0] * 1_000.0,
                timings[TRIALS - 1] * 1_000.0,
                loss_deltas[index],
                correct_deltas[index]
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
