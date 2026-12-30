//! Causal diagnostics on the first differing token or the whole answer.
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

fn start(
    stream: &mut NeuralTokenSession<'_>,
    prompt: &[usize],
    mode: &str,
    input_wait: u32,
) -> TokenResult<()> {
    stream.reset_sequence()?;
    // The answer marker is the final prompt event, so each content
    // token (including the last one) has a gap before its successor.
    for &id in prompt {
        stream.advance_token(id)?;
        for _ in 0..input_wait {
            stream.tick_without_input()?;
        }
    }
    match mode {
        "intact" => (),
        "cells" => stream.clear_synaptic_trace()?,
        "traces" => stream.reset_activity_keep_trace()?,
        "empty" => stream.reset_sequence()?,
        _ => return Err("unknown intervention".into()),
    }
    stream.advance_token(DialogTokenizer::ANSWER)
}

fn observe(
    stream: &mut NeuralTokenSession<'_>,
    prompt: &[usize],
    alternatives: &Branch,
    mode: &str,
    delays: Delays,
) -> TokenResult<Vec<f32>> {
    start(stream, prompt, mode, delays.input)?;
    delays.before_choice(stream, true)?;
    for &id in &alternatives.shared {
        stream.advance_token(id)?;
        delays.before_choice(stream, false)?;
    }
    let scores = stream.observe()?.logits;
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite cell output".into());
    }
    Ok(scores)
}

fn statistics(scores: &[f32], expected: usize) -> TokenResult<(usize, usize, f64)> {
    if expected >= scores.len() || scores.iter().any(|v| !v.is_finite()) {
        return Err("invalid output logits or target".into());
    }
    let top = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let rank = 1 + scores.iter().filter(|&&s| s > scores[expected]).count();
    let max = f64::from(scores[top]);
    let log_z = scores
        .iter()
        .map(|&s| (f64::from(s) - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    Ok((top, rank, log_z))
}

// Observe the next-token distribution before presenting the correct token.
// No branch may use a future answer token or carry state across examples.
fn score(
    stream: &mut NeuralTokenSession<'_>,
    mode: &str,
    prompt: &[usize],
    answer: &[usize],
    signals: bool,
    delays: Delays,
    out: &mut impl Write,
) -> TokenResult<()> {
    start(stream, prompt, mode, delays.input)?;
    write!(out, "{}", prompt.len() + 1)?;
    for (pos, &id) in answer.iter().chain([&DialogTokenizer::END]).enumerate() {
        delays.before_choice(stream, pos == 0)?;
        let step = stream.observe()?;
        let scores = &step.logits;
        let (top, rank, log_z) = statistics(scores, id)?;
        let nll = log_z - f64::from(scores[id]);
        let gap = scores[top] - scores[id];
        write!(out, "\t{id},{top},{rank},{nll},{gap}")?;
        if signals {
            write!(out, ",{},{}", step.features[id], step.features[top])?;
        }
        stream.advance_token(id)?;
    }
    writeln!(out)?;
    Ok(())
}

pub(super) fn teacher(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    signals: bool,
    delays: Delays,
) -> TokenResult<()> {
    let Format::Dialog(t) = format else {
        return Err("teacher requires a dialogue checkpoint".into());
    };
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut columns = line.split('\t');
        let (Some(mode), Some(q), Some(answer), None) = (
            columns.next(),
            columns.next(),
            columns.next(),
            columns.next(),
        ) else {
            return Err("expected mode, hex prompt and hex answer".into());
        };
        let prompt = t.encode(&from_hex(q)?)?;
        let answer = t.encode(&from_hex(answer)?)?;
        score(stream, mode, &prompt, &answer, signals, delays, &mut out)?;
    }
    out.flush()?;
    Ok(())
}

fn ids(tokens: &[usize]) -> String {
    tokens
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn run(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    delays: Delays,
) -> TokenResult<()> {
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
        let scores = observe(stream, &prompt, &branch, mode, delays)?;
        let (top, rank, log_z) = statistics(&scores, branch.expected)?;
        let x = scores[branch.expected];
        let y = scores[branch.foil];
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

// Compare the local derivative at one prompt with a specified displacement
// of its input drives. Only the common answer prefix is fed to the graph.
fn gradient_row(
    t: &DialogTokenizer,
    model: &mut NeuralTokenInference,
    rule: ActivityTrace,
    line: &str,
    out: &mut impl Write,
) -> TokenResult<()> {
    let fields = line.split('\t').collect::<Vec<_>>();
    let &[q, alt, a, b] = fields.as_slice() else {
        return Err("expected hex prompt, aligned alternative, answer and foil".into());
    };
    let br = branch(t, &from_hex(a)?, &from_hex(b)?)?;
    let mut inputs = t.prompt(&from_hex(q)?)?;
    let mut other = t.prompt(&from_hex(alt)?)?;
    let prompt = inputs.len();
    if prompt <= 1 || other.len() != prompt {
        return Err("need nonempty prompts with matching token counts".into());
    }
    inputs.extend_from_slice(&br.shared);
    other.extend_from_slice(&br.shared);
    let (report, rows) = model.final_sensitivities(rule, &inputs, br.expected, &other)?;
    write!(
        out,
        "{}\t{}\t{}\t{}",
        prompt,
        br.shared.len(),
        br.expected,
        report.loss
    )?;
    for ((id, contrast), g) in inputs.iter().zip(other).zip(rows) {
        write!(
            out,
            "\t{id},{contrast},{},{},{},{},{}",
            g.activity, g.trace, g.carried_slow, g.amplitude, g.toward_contrast
        )?;
    }
    writeln!(out)?;
    Ok(())
}

pub(super) fn gradient(
    format: &Format,
    model: &mut NeuralTokenInference,
    rule: ActivityTrace,
) -> TokenResult<()> {
    let Format::Dialog(t) = format else {
        return Err("expected dialogue vocabulary".into());
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        gradient_row(t, model, rule, &line?, &mut out)?;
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

    #[test]
    fn gradient_uses_aligned_prompts_and_shared_prefix_only() -> TokenResult<()> {
        let t = DialogTokenizer::train([], 0)?;
        let n = t.tokenizer().vocab_size();
        let m = nerva_token::NeuralTokenModel::from_size(2 * n + 64, n, 6, Default::default())?;
        let mut frozen = NeuralTokenInference::from_checkpoint(&m.inference_checkpoint()?)?;
        let mut out = Vec::new();
        gradient_row(&t, &mut frozen, rule()?, "6162\t6261\t3132\t3133", &mut out)?;
        let s = String::from_utf8(out)?;
        let fields = s.trim().split('\t').collect::<Vec<_>>();
        assert_eq!(&fields[0..3], &["3", "1", "52"]);
        assert!(fields[3].parse::<f32>()?.is_finite());
        assert_eq!(fields.len(), 8);
        for (row, ids) in fields[4..]
            .iter()
            .zip(["99,100,", "100,99,", "0,0,", "51,51,"])
        {
            assert!(row.starts_with(ids));
            assert_eq!(row.split(',').count(), 7);
        }
        assert!(fields[7].ends_with(",0"));
        for malformed in [
            "61\t6261\t31\t32",
            "zz\t61\t31\t32",
            "61\t62\t31\t31",
            "61\t62\t31",
        ] {
            assert!(gradient_row(&t, &mut frozen, rule()?, malformed, &mut Vec::new()).is_err());
        }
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
        let delays = Delays {
            input: 2,
            prompt: 0,
            response: 2,
            output: 1,
        };
        let qa = t.encode("xx")?;
        let qb = t.encode("yz")?;
        let old = observe(&mut session, &qa, &b, "intact", delays)?;
        let clock = session.ticks();
        session.reset_sequence()?;
        for (i, id) in t.prompt("xx")?.into_iter().enumerate() {
            if i > 0 {
                for _ in 0..delays.input {
                    session.tick_without_input()?;
                }
            }
            session.advance_token(id)?;
        }
        delays.before_choice(&mut session, true)?;
        for &id in &b.shared {
            session.advance_token(id)?;
            delays.before_choice(&mut session, false)?;
        }
        assert_eq!(clock, session.ticks());
        assert_eq!(old, session.observe()?.logits);
        let mut row = vec![];
        score(
            &mut session,
            "intact",
            &qa,
            &t.encode("abc")?,
            false,
            delays,
            &mut row,
        )?;
        let row = String::from_utf8(row)?;
        let cells = row.trim_end().split('\t').collect::<Vec<_>>();
        assert_eq!(cells.len(), 5);
        assert!(cells[4].starts_with("1,"));
        let (top, rank, log_z) = statistics(&old, b.expected)?;
        let expected = b.expected;
        assert_eq!(
            cells[3],
            format!(
                "{expected},{top},{rank},{},{}",
                log_z - f64::from(old[expected]),
                old[top] - old[expected]
            )
        );
        let mut other = vec![];
        score(
            &mut session,
            "intact",
            &qa,
            &t.encode("abde")?,
            false,
            delays,
            &mut other,
        )?;
        let other = String::from_utf8(other)?;
        assert!(other.split('\t').take(3).eq(cells[..3].iter().copied()));
        let mut blank = vec![];
        score(&mut session, "empty", &qb, &[], true, delays, &mut blank)?;
        let blank = String::from_utf8(blank)?;
        assert!(blank.starts_with("3\t1,"));
        let fields = blank.trim().split(',').collect::<Vec<_>>();
        assert_eq!(fields.len(), 7);
        let empty = observe(&mut session, &qb, &branch(&t, "", "x")?, "empty", delays)?;
        let temperature = nerva_token::NeuralTokenConfig::default().temperature;
        assert_eq!(fields[5].parse::<f32>()?, empty[1] * temperature);
        assert_eq!(
            fields[6].parse::<f32>()?,
            empty[fields[1].parse::<usize>()?] * temperature
        );
        let swapped = branch(&t, "abd", "abc")?;
        assert_eq!(old, observe(&mut session, &qa, &swapped, "intact", delays)?);
        assert_eq!(
            observe(&mut session, &qa, &b, "empty", delays)?,
            observe(&mut session, &qb, &b, "empty", delays)?
        );
        assert_ne!(old, observe(&mut session, &qb, &b, "intact", delays)?);
        for mode in ["cells", "traces"] {
            let first = observe(&mut session, &qa, &b, mode, delays)?;
            assert_eq!(first, observe(&mut session, &qa, &b, mode, delays)?);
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
