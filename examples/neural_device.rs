//! Technical probe of fixed direct graph training, transfer and free feedback.
//! No linguistic quality claim is possible with these synthetic inputs.
use nerva::compute::CudaCompute;
use nerva::training::{PhaseBudgets, PhaseScheduler, TrainingPhase, TransitionConfig};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenSize, SplitMix64, SynapticWriteGate, TokenResult,
};
use std::io::{self, Write};
use std::time::Instant;

fn rss() -> TokenResult<usize> {
    Ok(std::fs::read_to_string("/proc/self/status")?
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))
        .and_then(|s| s.split_whitespace().next())
        .ok_or("missing process RSS watermark")?
        .parse()?)
}

fn main() -> TokenResult<()> {
    let mut args = std::env::args().skip(1).peekable();
    let reuse = args.next_if(|s| s == "--reuse").is_some();
    let mut audit = if args.next_if(|s| s == "--probe").is_some() {
        let path = args.next().ok_or("missing binary comparison file")?;
        Some(io::BufWriter::new(std::fs::File::create_new(path)?))
    } else {
        None
    };
    let repeats = if audit.is_some() { 3u64 } else { 1 };
    let args: Vec<usize> = args.map(|s| s.parse()).collect::<Result<_, _>>()?;
    let &[neurons, vocab, degree, targets, generated] = args.as_slice() else {
        return Err(
            "expected [--reuse] [--probe FILE] NEURONS VOCAB DEGREE TRAIN_TARGETS GENERATED".into(),
        );
    };
    if vocab < 2 || !(2..=256).contains(&targets) || generated == 0 {
        return Err(
            "expected at least two ports, 2..=256 training targets and live feedback".into(),
        );
    }
    let size = NeuralTokenSize {
        neurons,
        vocabulary_size: vocab,
        degree,
        cell_biases: false,
    };
    let expected_bytes = size
        .cuda_stream_bytes()
        .ok_or("unsupported CUDA seed shape")?;
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut random = SplitMix64::new(14501);
    let mut new_sequence = || {
        let mut tokens: Vec<_> = (0..=targets)
            .map(|_| random.next_u64() as usize % vocab)
            .collect();
        tokens[0] = 0;
        tokens[1] = vocab - 1;
        [tokens]
    };
    let sequence = new_sequence();
    let stages = [
        TrainingPhase::Development,
        TrainingPhase::Consolidation,
        TrainingPhase::FineTuning,
    ];
    let emit = |stage: &str,
                start: Instant,
                count: usize,
                nll: Option<f32>,
                bytes: Option<usize>,
                error: Option<f32>,
                types: Option<usize>|
     -> TokenResult<()> {
        let elapsed = start.elapsed().as_secs_f64();
        let value = |x: Option<f32>| {
            x.map(|v| format!("{v:.9e}"))
                .unwrap_or_else(|| "NA".to_string())
        };
        let exact = |x: Option<usize>| x.map(|v| v.to_string()).unwrap_or_else(|| "NA".to_string());
        println!(
            "{neurons}\t{vocab}\t{degree}\t{stage}\t{count}\t{elapsed:.9}\t{}\t{}\t{}\t{}\t{}",
            rss()?,
            value(nll),
            exact(bytes),
            value(error),
            exact(types)
        );
        io::stdout().flush()?;
        Ok(())
    };
    println!(
        "neurons\tvocab\tdegree\tstage\tcount\tseconds\tpeak_rss_kib\tnll\tdevice_bytes\tmax_logit_error\tgenerated_types"
    );
    let start = Instant::now();
    let mut model = size.build(NeuralTokenConfig::default())?;
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?);
    assert_eq!(model.execution().edges().len(), neurons * degree);
    emit("build", start, 0, None, None, None, None)?;
    let start = Instant::now();
    let device = CudaCompute::new(0)?;
    let device = if reuse {
        device.with_activity_index_reuse()
    } else {
        device
    };
    emit("device", start, 0, None, None, None, None)?;
    for phase in stages {
        for step in 0..repeats {
            assert_eq!(model.phase_scheduler().unwrap().phase(), phase);
            let name = if repeats == 1 {
                format!("{phase:?}")
            } else {
                format!("{phase:?}.{}", step + 1)
            };
            let next;
            let batch = if phase == TrainingPhase::Development && step == 0 {
                &sequence
            } else if audit.is_some() {
                next = new_sequence();
                &next
            } else {
                &sequence
            };
            let start = Instant::now();
            let result = model.train_activity_language_cuda_batch(&device, rule, batch)?;
            assert_eq!(result.tokens, targets);
            assert!(result.loss.is_finite());
            emit(
                &name,
                start,
                result.tokens,
                Some(result.loss),
                None,
                None,
                None,
            )?;
            if let Some(file) = &mut audit {
                file.write_all(&result.loss.to_le_bytes())?;
            }
            if step + 1 == repeats {
                model.observe_training_quality(-result.loss, PhaseBudgets::default())?;
            }
        }
    }
    if let Some(file) = &mut audit {
        for &weight in model.execution().edges().amplitudes() {
            file.write_all(&weight.to_le_bytes())?;
        }
    }
    if reuse {
        let stats = device.activity_index_stats()?.unwrap();
        assert_eq!((stats.uploads, stats.reuses), (1, 3 * repeats - 1));
        assert_eq!(
            stats.resident_bytes,
            4 * (5 * neurons * degree + 2 * (neurons + 1))
        );
        eprintln!("training index {stats:?}");
        device.clear_activity_index()?;
        assert_eq!(device.activity_index_stats()?.unwrap().resident_bytes, 0);
    }
    // Only the diagnostic stores a short logit reference. The live generator
    // uses no sequence-sized input, score or feedback buffers.
    let prefix = &sequence[0][..targets];
    model.reset_state()?;
    model.clear_synaptic_trace();
    let start = Instant::now();
    let mut host = model.session(rule)?;
    let mut reference = Vec::new();
    for &token in prefix {
        reference.push(host.push_token(token)?.logits);
    }
    drop(host);
    emit("cpu_prompt", start, targets, None, None, None, None)?;
    let start = Instant::now();
    let mut session = model.cuda_session(&device, rule)?;
    let bytes = session.device_bytes();
    assert_eq!(bytes, Some(usize::try_from(expected_bytes)?));
    emit("upload", start, 0, None, bytes, None, None)?;
    let start = Instant::now();
    let mut error = 0f32;
    for (&token, expected) in prefix.iter().zip(reference) {
        let output = session.push_token(token)?;
        assert_eq!(output.logits.len(), vocab);
        if let Some(file) = &mut audit {
            for x in &output.logits {
                file.write_all(&x.to_le_bytes())?;
            }
        }
        assert_eq!(expected.len(), vocab);
        for (&x, y) in output.logits.iter().zip(expected) {
            assert!(x.is_finite() && y.is_finite());
            error = error.max((x - y).abs());
        }
    }
    emit(
        "cuda_prompt",
        start,
        targets,
        None,
        bytes,
        Some(error),
        None,
    )?;
    if error > 2e-5 {
        return Err("GPU and CPU prompt predictions differ by over 2e-5".into());
    }
    let first = session.observe()?;
    let mut seen = vec![false; vocab];
    let start = Instant::now();
    for _ in 0..generated {
        let token = session.greedy_next()?;
        seen[token] = true;
        if let Some(file) = &mut audit {
            file.write_all(&(token as u64).to_le_bytes())?;
        }
    }
    let end = session.observe()?;
    assert!(end.logits.iter().all(|x| x.is_finite()));
    assert_eq!(session.ticks(), 4 * (targets + generated) as u64);
    assert_eq!(session.device_bytes(), bytes);
    emit(
        "cuda_greedy",
        start,
        generated,
        None,
        bytes,
        None,
        Some(seen.into_iter().filter(|&x| x).count()),
    )?;
    if let Some(file) = &mut audit {
        for x in &end.logits {
            file.write_all(&x.to_le_bytes())?;
        }
        file.flush()?;
    }
    let start = Instant::now();
    session.reset_sequence()?;
    for &token in prefix {
        session.advance_token(token)?;
    }
    assert_eq!(session.observe()?, first);
    emit(
        "reset_and_replay",
        start,
        targets,
        None,
        session.device_bytes(),
        None,
        None,
    )
}
