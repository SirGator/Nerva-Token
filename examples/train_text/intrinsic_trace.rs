use super::{TokenResult, load_exported_model, normalize};
use nerva_token::{SynapticReadGate, SynapticWriteGate};
use std::fs;

#[derive(Clone, Copy)]
enum Trace {
    Backbone,
    Intrinsic,
    Gated(SynapticWriteGate),
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [archive, book] = args else {
        return Err("expected --intrinsic-trace-book MODEL BOOK".into());
    };
    evaluate(
        archive,
        book,
        None,
        &[
            ("backbone", Trace::Backbone, false),
            ("intrinsic", Trace::Intrinsic, false),
            ("clear_at_boundary", Trace::Intrinsic, true),
        ],
    )
}

pub(super) fn run_gated(args: &[String]) -> TokenResult<()> {
    let [archive, book, c0, c1, c2, c3, read @ ..] = args else {
        return Err("expected --gated-trace-book MODEL BOOK W0 W1 W2 W3 [R0 R1 R2 R3 R4]".into());
    };
    let gate = SynapticWriteGate::new([c0.parse()?, c1.parse()?, c2.parse()?, c3.parse()?])?;
    evaluate(
        archive,
        book,
        read_gate(read)?,
        &[
            ("gated", Trace::Gated(gate), false),
            ("gated_clear", Trace::Gated(gate), true),
        ],
    )
}

fn read_gate(args: &[String]) -> TokenResult<Option<SynapticReadGate>> {
    match args {
        [] => Ok(None),
        [a, b, c, d, e] => Ok(Some(SynapticReadGate::new([
            a.parse()?,
            b.parse()?,
            c.parse()?,
            d.parse()?,
            e.parse()?,
        ])?)),
        _ => Err("expected either zero or five read coefficients".into()),
    }
}

fn evaluate(
    archive: &str,
    book: &str,
    read: Option<SynapticReadGate>,
    conditions: &[(&str, Trace, bool)],
) -> TokenResult<()> {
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
        for &(condition, trace, clear_at_boundary) in conditions {
            model.reset_state()?;
            model.clear_synaptic_trace();
            model.set_synaptic_read_gate(read);
            let mut nll = 0.0;
            for (index, pair) in window.windows(2).enumerate() {
                if index == WARM && clear_at_boundary {
                    model.clear_synaptic_trace();
                }
                let step = match trace {
                    Trace::Backbone => model.forward(pair[0])?,
                    Trace::Intrinsic => model.forward_with_intrinsic_trace(pair[0], 0.9995)?,
                    Trace::Gated(gate) => model.forward_with_gated_trace(pair[0], 0.9995, gate)?,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_read_gate_preserves_open_reads_and_checks_all_coefficients() -> TokenResult<()> {
        assert!(read_gate(&[])?.is_none());
        let mut args = ["0.5", "-1", "2", "-3", "4"].map(String::from);
        assert_eq!(
            read_gate(&args)?.unwrap().coefficients(),
            [0.5, -1.0, 2.0, -3.0, 4.0]
        );
        assert!(read_gate(&args[..4]).is_err());
        args[4] = "NaN".into();
        assert!(read_gate(&args).is_err());
        Ok(())
    }
}
