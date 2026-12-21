use nerva_token::{SamplingOptions, TokenResult, greedy, load_exported_model, sample_with_options};
use std::collections::BTreeSet;

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, prompts @ ..] = args.as_slice() else {
        return Err("usage: compare_decoding MODEL PROMPT [PROMPT ...]".into());
    };
    if prompts.is_empty()
        || prompts
            .iter()
            .any(|prompt| prompt.contains(['\n', '\r', '\t']))
    {
        return Err("provide single-line prompts without tabs".into());
    }
    let base = SamplingOptions {
        temperature: 0.8,
        ..SamplingOptions::default()
    };
    let nucleus = SamplingOptions { top_p: 0.9, ..base };
    let penalized = SamplingOptions {
        repetition_penalty: 1.4,
        repetition_window: 24,
        ..nucleus
    };
    println!("prompt\tpolicy\trepeated_4grams\ttotal_4grams\tcontinuation");
    for prompt in prompts {
        for (policy, options) in [
            ("greedy", None),
            ("temperature", Some(base)),
            ("nucleus", Some(nucleus)),
            ("nucleus-penalty", Some(penalized)),
        ] {
            let (mut model, tokenizer) = load_exported_model(path)?;
            let encoded = tokenizer.encode(prompt)?;
            let generated = if let Some(options) = options {
                sample_with_options(&mut model, &encoded, 64, options)?
            } else {
                greedy(&mut model, &encoded, 64)?
            };
            let continuation = &generated[encoded.len()..];
            let windows = continuation.windows(4);
            let total = windows.len();
            let unique = windows.collect::<BTreeSet<_>>().len();
            println!(
                "{prompt:?}\t{policy}\t{}\t{total}\t{:?}",
                total - unique,
                tokenizer.decode(continuation)?
            );
        }
    }
    Ok(())
}
