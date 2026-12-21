use nerva::{core::continuous::ContinuousParams, training::Sgd};
use nerva_token::{MultiScaleReadout, TokenConfig, TokenModel, TokenResult, Tokenizer};
use std::num::NonZeroUsize;

const TRAIN: &[&str] = &[
    "red fox ran. ",
    "blue fox hid. ",
    "red bird hid. ",
    "blue bird ran. ",
];
const VALIDATION: &[&str] = &["blue fox ran. ", "red bird ran. "];
const TEST: &[&str] = &["red fox hid. ", "blue bird hid. "];
const UPDATES: usize = 40;
const READOUT_UPDATES: usize = 20;

fn main() -> TokenResult<()> {
    let mode = std::env::args().nth(1);
    let joint = mode.as_deref() == Some("--joint");
    let fit = match mode.as_deref() {
        None => false,
        Some("--fit" | "--joint") => true,
        Some(_) => return Err("select --fit, --joint or omit the option".into()),
    };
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
    if fit {
        println!("seed,split,predictions,baseline_loss,memory_loss,fast_retention,slow_retention");
    } else {
        println!("seed,split,predictions,baseline_loss,memory_loss");
    }
    for seed in [7, 29, 71, 113, 227] {
        let config = TokenConfig {
            seed,
            ..TokenConfig::default()
        };
        let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
        if joint {
            model.use_continuous_backbone(ContinuousParams::default())?;
        }
        for _ in 0..UPDATES {
            model.train_batch(&train)?;
        }
        let mut contextual = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let mut contextual_options = options.clone();
        if fit {
            let mut plain = MultiScaleReadout {
                mix: 0.0,
                retentions: options.retentions.clone(),
            };
            let optimizer = Sgd::new(0.1)?;
            let tape_budget = NonZeroUsize::new(
                train
                    .iter()
                    .map(|sequence| sequence.len() - 1)
                    .max()
                    .unwrap(),
            )
            .unwrap();
            for _ in 0..READOUT_UPDATES {
                if joint {
                    model.train_batch_with_memory(&train, &mut plain, optimizer, tape_budget)?;
                    contextual.train_batch_with_memory(
                        &train,
                        &mut contextual_options,
                        optimizer,
                        tape_budget,
                    )?;
                } else {
                    model.train_readout_with_memory(&train, &mut plain, optimizer, tape_budget)?;
                    contextual.train_readout_with_memory(
                        &train,
                        &mut contextual_options,
                        optimizer,
                        tape_budget,
                    )?;
                }
            }
        }
        for (split, sequences) in [("validation", &validation), ("test", &test)] {
            let mut baseline = 0.0;
            let mut memory = 0.0;
            let mut predictions = 0;
            for sequence in sequences {
                let plain = model.evaluate(sequence)?;
                let contextual =
                    contextual.evaluate_with_memory(sequence, contextual_options.clone())?;
                baseline += f64::from(plain.loss) * plain.tokens as f64;
                memory += f64::from(contextual.loss) * contextual.tokens as f64;
                predictions += plain.tokens;
            }
            let baseline = baseline / predictions as f64;
            let memory = memory / predictions as f64;
            if fit {
                println!(
                    "{seed},{split},{predictions},{baseline:.6},{memory:.6},{:.6},{:.6}",
                    contextual_options.retentions[0], contextual_options.retentions[1]
                );
            } else {
                println!("{seed},{split},{predictions},{baseline:.6},{memory:.6}");
            }
        }
    }
    Ok(())
}
