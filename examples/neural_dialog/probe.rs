//! Causal diagnostics on the *first differing token* of two answers.
//! The normal generation path never sees the answers or the interventions.
use super::*;

struct Branch {
    shared: Vec<usize>,
    expected: usize,
    foil: usize,
}

fn branch(t: &DialogTokenizer, expected: &str, foil: &str) -> TokenResult<Branch> {
    let a = t.encode(expected)?;
    let b = t.encode(foil)?;
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let expected = a.get(n).copied().unwrap_or(DialogTokenizer::END);
    let foil = b.get(n).copied().unwrap_or(DialogTokenizer::END);
    if expected == foil {
        return Err("diagnostic requires two different answers".into());
    }
    Ok(Branch {
        shared: a[..n].to_vec(),
        expected,
        foil,
    })
}

fn observe(
    stream: &mut NeuralTokenSession<'_>,
    prompt: &[usize],
    alternatives: &Branch,
    mode: &str,
) -> TokenResult<Vec<f32>> {
    stream.reset_sequence()?;
    for &id in prompt {
        stream.advance_token(id)?;
    }
    match mode {
        "intact" => (),
        "cells" => stream.clear_synaptic_trace()?,
        "traces" => stream.reset_activity_keep_trace()?,
        "empty" => stream.reset_sequence()?,
        _ => return Err("unknown intervention".into()),
    }
    stream.advance_token(DialogTokenizer::ANSWER)?;
    for &id in &alternatives.shared {
        stream.advance_token(id)?;
    }
    let scores = stream.observe()?.logits;
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite cell output".into());
    }
    Ok(scores)
}

fn ids(tokens: &[usize]) -> String {
    tokens
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn run(format: &Format, stream: &mut NeuralTokenSession<'_>) -> TokenResult<()> {
    let Format::Dialog(t) = format else {
        return Err("probe requires a dialogue checkpoint".into());
    };
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut columns = line.split('\t');
        let (Some(mode), Some(q), Some(a), Some(b), None) = (
            columns.next(),
            columns.next(),
            columns.next(),
            columns.next(),
            columns.next(),
        ) else {
            return Err("expected mode, hex prompt, hex answer and hex contrast".into());
        };
        let prompt = t.encode(&from_hex(q)?)?;
        let branch = branch(t, &from_hex(a)?, &from_hex(b)?)?;
        let scores = observe(stream, &prompt, &branch, mode)?;
        let top = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let x = scores[branch.expected];
        let y = scores[branch.foil];
        let rank = 1 + scores.iter().filter(|&&s| s > x).count();
        let log_z = scores
            .iter()
            .map(|&s| (f64::from(s) - f64::from(scores[top])).exp())
            .sum::<f64>()
            .ln()
            + f64::from(scores[top]);
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            ids(&prompt),
            ids(&branch.shared),
            branch.expected,
            branch.foil,
            top,
            rank,
            x,
            y,
            log_z
        )?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_common_prefix_can_enter_the_stream() -> TokenResult<()> {
        let t = DialogTokenizer::train([], 0)?;
        let b = branch(&t, "x + 1", "x + 2")?;
        assert_eq!(b.shared, t.encode("x + ")?);
        assert_eq!(b.expected, t.encode("1")?[0]);
        assert_eq!(b.foil, t.encode("2")?[0]);
        assert_eq!(branch(&t, "a", "ab")?.expected, DialogTokenizer::END);
        assert!(branch(&t, "a", "a").is_err());
        Ok(())
    }

    fn intervention_check(device: Option<usize>) -> TokenResult<()> {
        let t = DialogTokenizer::train([], 0)?;
        let size = t.tokenizer().vocab_size();
        let mut graph = nerva_token::NeuralTokenModel::from_size(
            2 * size + 64,
            size,
            6,
            nerva_token::NeuralTokenConfig::default(),
        )?;
        #[cfg(feature = "cuda")]
        let gpu = device.map(nerva::compute::CudaCompute::new).transpose()?;
        #[cfg(not(feature = "cuda"))]
        assert!(device.is_none());
        let mut session = match () {
            #[cfg(feature = "cuda")]
            _ if gpu.is_some() => graph.cuda_session(gpu.as_ref().unwrap(), rule()?)?,
            _ => graph.session(rule()?)?,
        };
        let b = branch(&t, "abc", "abd")?;
        let qa = t.encode("xx")?;
        let qb = t.encode("yz")?;
        let old = observe(&mut session, &qa, &b, "intact")?;
        let swapped = branch(&t, "abd", "abc")?;
        assert_eq!(old, observe(&mut session, &qa, &swapped, "intact")?);
        assert_eq!(
            observe(&mut session, &qa, &b, "empty")?,
            observe(&mut session, &qb, &b, "empty")?
        );
        assert_ne!(old, observe(&mut session, &qb, &b, "intact")?);
        for mode in ["cells", "traces"] {
            let first = observe(&mut session, &qa, &b, mode)?;
            assert_eq!(first, observe(&mut session, &qa, &b, mode)?);
        }
        Ok(())
    }

    #[test]
    fn probes_do_not_depend_on_the_order_of_the_answer_candidates() -> TokenResult<()> {
        intervention_check(None)
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_probes_observe_the_same_boundary() -> TokenResult<()> {
        intervention_check(Some(0))
    }
}
