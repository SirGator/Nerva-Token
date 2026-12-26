use super::{TokenResult, load_exported_model, normalize};
use std::fs;

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [archive, book] = args else {
        return Err("expected --intrinsic-trace-book MODEL BOOK".into());
    };
    let (mut model, tokenizer) = load_exported_model(archive)?;
    let tokens = tokenizer.encode(&normalize(&fs::read_to_string(book)?))?;
    const WARM: usize = 256;
    const TARGETS: usize = 128;
    const WIDTH: usize = WARM + TARGETS + 1;
    if tokens.len() < 4 * WIDTH {
        return Err("need four nonoverlapping book passages".into());
    }
    println!("passage\tcondition\ttargets\tnll");
    for passage in 0..4 {
        let start = passage * (tokens.len() / 4);
        let window = &tokens[start..start + WIDTH];
        for condition in ["backbone", "intrinsic", "clear_at_boundary"] {
            model.reset_state()?;
            model.clear_synaptic_trace();
            let mut nll = 0.0;
            for (index, pair) in window.windows(2).enumerate() {
                if index == WARM && condition == "clear_at_boundary" {
                    model.clear_synaptic_trace();
                }
                let step = if condition == "backbone" {
                    model.forward(pair[0])?
                } else {
                    model.forward_with_intrinsic_trace(pair[0], 0.9995)?
                };
                if index >= WARM {
                    let peak = step
                        .logits
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let sum: f64 = step
                        .logits
                        .iter()
                        .map(|&x| (f64::from(x) - f64::from(peak)).exp())
                        .sum();
                    nll += sum.ln() + f64::from(peak) - f64::from(step.logits[pair[1]]);
                }
            }
            println!(
                "{passage}\t{condition}\t{TARGETS}\t{:.9}",
                nll / TARGETS as f64
            );
        }
    }
    Ok(())
}
