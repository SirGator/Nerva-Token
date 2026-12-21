use nerva_token::{MultiScaleReadout, TokenConfig, TokenModel, TokenResult, Tokenizer};

const TRAIN: &[&str] = &[
    "red fox ran. ",
    "blue fox hid. ",
    "red bird hid. ",
    "blue bird ran. ",
];
const VALIDATION: &[&str] = &["blue fox ran. ", "red bird ran. "];
const TEST: &[&str] = &["red fox hid. ", "blue bird hid. "];
const UPDATES: usize = 40;

fn main() -> TokenResult<()> {
    let tokenizer = Tokenizer::from_text(&TRAIN.concat());
    let encode = |split: &[&str]| -> TokenResult<Vec<Vec<usize>>> {
        split.iter().map(|line| tokenizer.encode(line)).collect()
    };
    let train = encode(TRAIN)?;
    let validation = encode(VALIDATION)?;
    let test = encode(TEST)?;
    let options = MultiScaleReadout {
        mix: 0.35,
        retentions: vec![0.25, 0.75],
    };
    println!("seed,split,predictions,baseline_loss,memory_loss");
    for seed in [7, 29, 71, 113, 227] {
        let config = TokenConfig {
            seed,
            ..TokenConfig::default()
        };
        let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
        for _ in 0..UPDATES {
            model.train_batch(&train)?;
        }
        for (split, sequences) in [("validation", &validation), ("test", &test)] {
            let mut baseline = 0.0;
            let mut memory = 0.0;
            let mut predictions = 0;
            for sequence in sequences {
                let plain = model.evaluate(sequence)?;
                let contextual = model.evaluate_with_memory(sequence, options.clone())?;
                baseline += f64::from(plain.loss) * plain.tokens as f64;
                memory += f64::from(contextual.loss) * contextual.tokens as f64;
                predictions += plain.tokens;
            }
            println!(
                "{seed},{split},{predictions},{:.6},{:.6}",
                baseline / predictions as f64,
                memory / predictions as f64,
            );
        }
    }
    Ok(())
}
