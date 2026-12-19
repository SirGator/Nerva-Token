//! Trains a tiny character-level model and generates a continuation.

use nerva_token::{greedy, sample, TokenConfig, TokenModel, TokenResult, Tokenizer};

/// Small enough to overfit on a CPU within seconds.
const CORPUS: &[&str] = &[
    "nerva denkt in zyklen. ",
    "nerva lernt mit gradienten. ",
    "ein token nach dem anderen. ",
];

const PROMPT: &str = "nerva ";

fn main() -> TokenResult<()> {
    let epochs: usize = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(300);

    let corpus = CORPUS.concat();
    let tokenizer = Tokenizer::from_text(&corpus);
    let sequences: Vec<Vec<usize>> = CORPUS
        .iter()
        .map(|line| tokenizer.encode(line))
        .collect::<TokenResult<_>>()?;

    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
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

    let prompt = tokenizer.encode(PROMPT)?;
    let greedy_tokens = greedy(&mut model, &prompt, 40)?;
    let sampled_tokens = sample(&mut model, &prompt, 40, 0.8)?;
    println!();
    println!("prompt    {PROMPT:?}");
    println!("greedy    {:?}", tokenizer.decode(&greedy_tokens)?);
    println!("sampled   {:?}", tokenizer.decode(&sampled_tokens)?);
    Ok(())
}
