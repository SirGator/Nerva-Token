//! Trains a tiny character-level model and generates a continuation.

use nerva_token::{ModelSize, TokenConfig, TokenModel, TokenResult, Tokenizer, greedy, sample};

#[cfg(feature = "checkpoint")]
mod generate_cli;

/// Small enough to overfit on a CPU within seconds.
const CORPUS: &[&str] = &[
    "nerva denkt in zyklen. ",
    "nerva lernt mit gradienten. ",
    "ein token nach dem anderen. ",
];

const PROMPT: &str = "nerva ";

fn main() -> TokenResult<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    if command.as_deref() == Some("size") {
        return report_size(args);
    }
    #[cfg(feature = "checkpoint")]
    match command.as_deref() {
        Some("save") => {
            let epochs = args.next().ok_or("save requires an epoch count")?.parse()?;
            let training_path = args
                .next()
                .ok_or("save requires a training checkpoint path")?;
            let export_path = args
                .next()
                .ok_or("save requires an inference export path")?;
            let (mut model, tokenizer) = demo_model()?;
            train_demo(&mut model, &tokenizer, epochs)?;
            nerva_token::save_training_file(&model, &tokenizer, training_path)?;
            return nerva_token::export_model(&model, &tokenizer, export_path);
        }
        Some("resume") => {
            let source = args
                .next()
                .ok_or("resume requires a training checkpoint path")?;
            let epochs = args
                .next()
                .ok_or("resume requires an epoch count")?
                .parse()?;
            let target = args
                .next()
                .ok_or("resume requires an output checkpoint path")?;
            let (mut model, tokenizer) = nerva_token::load_training_file(source)?;
            train_demo(&mut model, &tokenizer, epochs)?;
            return nerva_token::save_training_file(&model, &tokenizer, target);
        }
        Some("quantize") => {
            let source = args
                .next()
                .ok_or("quantize requires an inference export path")?;
            let target = args
                .next()
                .ok_or("quantize requires an output export path")?;
            let (mut model, tokenizer) = nerva_token::load_exported_model(source)?;
            let report = model.quantize_inference()?;
            nerva_token::export_model(&model, &tokenizer, target)?;
            println!(
                "embedding and readout: {} bytes -> {} bytes",
                report.fp32_bytes, report.int8_bytes
            );
            return Ok(());
        }
        Some("quantize-synapses") => {
            let source = args.next().ok_or("quantize-synapses requires an inference export path")?;
            let target = args.next().ok_or("quantize-synapses requires an output export path")?;
            let (model, tokenizer) = nerva_token::load_exported_model(source)?;
            return nerva_token::export_model_with_quantized_synapses(&model, &tokenizer, target);
        }
        Some("generate") => return generate_cli::run(args, false),
        Some("generate-stream") => return generate_cli::run(args, true),
        Some("generate-session") => return generate_cli::session(args),
        _ => {}
    }

    let epochs = command
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(300);
    let (mut model, tokenizer) = demo_model()?;
    train_demo(&mut model, &tokenizer, epochs)?;
    let prompt = tokenizer.encode(PROMPT)?;
    let greedy_tokens = greedy(&mut model, &prompt, 40)?;
    let sampled_tokens = sample(&mut model, &prompt, 40, 0.8)?;
    println!();
    println!("prompt    {PROMPT:?}");
    println!("greedy    {:?}", tokenizer.decode(&greedy_tokens)?);
    println!("sampled   {:?}", tokenizer.decode(&sampled_tokens)?);
    Ok(())
}

fn report_size(mut args: impl Iterator<Item = String>) -> TokenResult<()> {
    const USAGE: &str = "size requires N L d K C V [max_parameters max_edge_visits_per_token]";
    let mut next = || -> TokenResult<u64> { Ok(args.next().ok_or(USAGE)?.parse()?) };
    let mut size = ModelSize {
        neurons: next()?,
        layers: next()?,
        degree: next()?,
        steps: next()?,
        context_length: next()?,
        vocabulary_size: next()?,
    };
    if let Some(max_parameters) = args.next() {
        let max_visits = args.next().ok_or(USAGE)?.parse()?;
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        size = size.fit_neuron_budget(max_parameters.parse()?, max_visits)
            .ok_or("no valid model size fits both budgets")?;
    }
    let parameters = size.parameter_count().ok_or("invalid model size")?;
    let cost = size.backbone_cost().ok_or("backbone costs overflowed")?;
    println!(
        "neurons={} layers={} degree={} steps={} context={} vocabulary={}",
        size.neurons, size.layers, size.degree, size.steps, size.context_length, size.vocabulary_size,
    );
    println!("parameters={parameters}");
    println!("synapses={}", cost.synapse_weights);
    println!("edge_visits_per_token={}", cost.edge_visits_per_token);
    println!("neuron_updates_per_token={}", cost.neuron_updates_per_token);
    println!("fp32_synapse_bytes={}", cost.fp32_weight_bytes);
    println!("fp16_synapse_bytes={}", cost.fp16_weight_bytes);
    Ok(())
}

fn demo_model() -> TokenResult<(TokenModel, Tokenizer)> {
    let tokenizer = Tokenizer::from_text(&CORPUS.concat());
    let model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    Ok((model, tokenizer))
}

fn train_demo(model: &mut TokenModel, tokenizer: &Tokenizer, epochs: usize) -> TokenResult<()> {
    let sequences: Vec<Vec<usize>> = CORPUS
        .iter()
        .map(|line| tokenizer.encode(line))
        .collect::<TokenResult<_>>()?;
    let edges = model.execution().edges().len();
    let neurons = model.execution().edges().rows();
    let tokens: usize = sequences.iter().map(|sequence| sequence.len() - 1).sum();

    let measurement = *model.measurement();
    println!("vocabulary   {} characters", tokenizer.vocab_size());
    println!("backbone     {neurons} neurons, {edges} edges");
    println!(
        "calibration  drive {:.3} mV, input {:.3} mV, features {:.4} mV, {} spikes",
        measurement.drive, measurement.input_deviation, measurement.feature_rms, measurement.spikes
    );
    println!(
        "scales       embedding {:.4}, readout {:.4}",
        model.embedding_scale(),
        model.readout_scale()
    );
    println!(
        "training     {epochs} epochs, {tokens} predicted tokens per epoch, {} steps per token",
        model.config().steps
    );
    println!();
    println!("epoch    loss  perplexity  spikes");

    for epoch in 0..epochs {
        let report = model.train_batch(&sequences)?;
        let (loss, spikes) = (report.loss, report.spikes);
        if epoch % 10 == 0 || epoch + 1 == epochs {
            println!("{epoch:>5}  {loss:>6.4}  {:>10.2}  {spikes:>6}", loss.exp());
        }
    }

    Ok(())
}
