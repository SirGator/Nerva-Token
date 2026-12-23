use super::*;

fn gate_statistics(strengths: &mut [f32], retention: f32) -> [f64; 5] {
    strengths.sort_by(f32::total_cmp);
    let sum = strengths.iter().copied().map(f64::from).sum::<f64>();
    let loss = 1.0 - f64::from(retention);
    let log_gain = strengths.iter().copied()
        .map(|strength| (-f64::from(strength) * loss).ln_1p()).sum::<f64>();
    let mean = sum / strengths.len() as f64;
    let rank = |percent| f64::from(strengths[(strengths.len() - 1) * percent / 100]);
    [mean, rank(5), rank(50), rank(95), log_gain.exp()]
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, limit, documents @ ..] = args else {
        return Err("usage: train_text --probe-write-gate MODEL LIMIT DOCUMENT...".into());
    };
    if documents.is_empty() {
        return Err("write gate probe requires at least one document".into());
    }
    let limit = limit.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, readout) = load_declarative_model(path)?;
    let (gate, retention) = match &readout {
        DeclarativeReadout::GatedAssociative(readout) => (&readout.gate, readout.options.retention),
        DeclarativeReadout::AddressedAssociative(readout)
        | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => (
            readout.gate.as_ref().ok_or("archive has no trained write gate")?,
            readout.options.retention,
        ),
        _ => return Err("write gate probe requires a single gated associative readout".into()),
    };
    println!("document\ttokens\tretention\tgate_mean\tgate_p05\tgate_p50\tgate_p95\torthogonal_retention_product");
    for document in documents {
        let tokens = tokenizer.encode(&normalize(&fs::read_to_string(document)?))?;
        let count = tokens.len().min(limit);
        if count == 0 {
            return Err(format!("{document}: no tokens to score").into());
        }
        model.reset_state()?;
        let mut strengths = tokens[..count].iter().map(|&token| {
            gate.write_strength(&model.forward(token)?.features)
        }).collect::<TokenResult<Vec<_>>>()?;
        let [mean, p05, p50, p95, gain] = gate_statistics(&mut strengths, retention);
        println!("{document:?}\t{count}\t{retention}\t{mean:.9}\t{p05:.9}\t{p50:.9}\t{p95:.9}\t{gain:.9e}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_gate_has_constant_quantiles_and_geometric_gain() {
        let [mean, p05, p50, p95, product] = gate_statistics(&mut [0.5; 4], 0.5);
        assert_eq!([mean, p05, p50, p95], [0.5; 4]);
        assert!((product - 0.75_f64.powi(4)).abs() < 1e-14);
    }
}
