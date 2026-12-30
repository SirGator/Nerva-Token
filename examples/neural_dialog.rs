//! Train and run a direct neural graph on prompt/answer pairs.
use nerva_token::{
    ActivityTrace, DialogTokenizer, NeuralTokenCheckpoint, NeuralTokenInference,
    NeuralTokenSession, SharedInput, SynapticWriteGate, TokenResult, Tokenizer,
};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

#[path = "neural_dialog/background.rs"]
mod background;
#[path = "neural_dialog/chat.rs"]
mod chat;
#[path = "neural_dialog/contact_block.rs"]
mod contact_block;
#[path = "neural_dialog/corpus.rs"]
mod corpus;
#[path = "neural_dialog/feedback.rs"]
mod feedback;
#[path = "neural_dialog/history.rs"]
mod history;
#[path = "neural_dialog/input_pulse.rs"]
mod input_pulse;
#[path = "neural_dialog/population.rs"]
mod population;
#[path = "neural_dialog/probe.rs"]
mod probe;
#[cfg(feature = "cuda")]
#[path = "neural_dialog/profile.rs"]
mod profile;
#[path = "neural_dialog/separation.rs"]
mod separation;
#[path = "neural_dialog/timeline.rs"]
mod timeline;
#[path = "neural_dialog/train.rs"]
mod train;
#[path = "neural_dialog/transfer.rs"]
mod transfer;

#[path = "neural_dialog/writes.rs"]
mod writes;
use writes::Writes;

#[cfg(test)]
fn rule() -> TokenResult<ActivityTrace> {
    Writes::default().rule()
}

enum Format {
    Plain(Tokenizer),
    Dialog(DialogTokenizer),
}

/// Silent neural steps between input events, before the answer marker,
/// before the first decision and between decisions. No extra tokens.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Delays {
    input: u32,
    prompt: u32,
    response: u32,
    output: u32,
}

impl Delays {
    fn before_choice(self, stream: &mut NeuralTokenSession<'_>, first: bool) -> TokenResult<()> {
        for _ in 0..if first { self.response } else { self.output } {
            stream.tick_without_input()?;
        }
        Ok(())
    }
}

struct Reply {
    reason: &'static str,
    prefix: usize,
    ids: Vec<usize>,
    bytes: Vec<u8>,
}

impl Format {
    fn for_inference(mode: &str, vocab: Tokenizer) -> TokenResult<Self> {
        match mode {
            "chat" => match DialogTokenizer::from_tokenizer(vocab.clone()) {
                Ok(t) => Ok(Self::Dialog(t)),
                Err(_) => Ok(Self::Plain(vocab)),
            },
            "complete" if DialogTokenizer::from_tokenizer(vocab.clone()).is_ok() => {
                Err("this model uses dialogue events, use ask".into())
            }
            "complete" | "raw" | "timeline" | "separation" | "transfer" | "feedback"
            | "population" => Ok(Self::Plain(vocab)),
            _ => Ok(Self::Dialog(DialogTokenizer::from_tokenizer(vocab)?)),
        }
    }

    fn generate(
        &self,
        stream: &mut NeuralTokenSession<'_>,
        text: &str,
        limit: usize,
    ) -> TokenResult<Reply> {
        stream.reset_sequence()?;
        self.continue_with(stream, text, limit)
    }

    fn continue_with(
        &self,
        stream: &mut NeuralTokenSession<'_>,
        text: &str,
        limit: usize,
    ) -> TokenResult<Reply> {
        self.continue_timed(stream, text, limit, Delays::default())
    }

    fn generate_timed(
        &self,
        stream: &mut NeuralTokenSession<'_>,
        text: &str,
        limit: usize,
        delays: Delays,
    ) -> TokenResult<Reply> {
        if delays == Delays::default() {
            self.generate(stream, text, limit)
        } else {
            stream.reset_sequence()?;
            self.continue_timed(stream, text, limit, delays)
        }
    }

    fn continue_timed(
        &self,
        stream: &mut NeuralTokenSession<'_>,
        text: &str,
        limit: usize,
        delays: Delays,
    ) -> TokenResult<Reply> {
        if limit == 0 || text.is_empty() {
            return Err("a prompt and positive limit are required".into());
        }
        let input = match self {
            Self::Dialog(t) => t.prompt(text)?,
            Self::Plain(t) => match t.encode(text) {
                Ok(tokens) => tokens,
                Err(_) => {
                    return Ok(Reply {
                        reason: "unsupported",
                        prefix: 0,
                        ids: vec![],
                        bytes: vec![],
                    });
                }
            },
        };
        if delays.prompt != 0 && !matches!(self, Self::Dialog(_)) {
            return Err("a pre-event pause requires a dialogue model".into());
        }
        for (i, &id) in input.iter().enumerate() {
            if i > 0 {
                for _ in 0..delays.input {
                    stream.tick_without_input()?;
                }
            }
            if id == DialogTokenizer::ANSWER {
                for _ in 0..delays.prompt {
                    stream.tick_without_input()?;
                }
            }
            stream.advance_token(id)?;
        }
        self.reply(stream, input.len(), limit, delays)
    }

    /// Continue from a prompt already present on the live stream. The
    /// prefix length is reported for diagnostics, never fed to the model.
    fn reply(
        &self,
        stream: &mut NeuralTokenSession<'_>,
        prefix: usize,
        limit: usize,
        delays: Delays,
    ) -> TokenResult<Reply> {
        let mut ids = Vec::new();
        let mut reason = "length";
        for choice in 0..limit {
            delays.before_choice(stream, choice == 0)?;
            let id = stream.greedy_next()?;
            ids.push(id);
            if matches!(self, Self::Dialog(_)) && id <= DialogTokenizer::END {
                reason = if id == DialogTokenizer::END {
                    "stop"
                } else {
                    "invalid"
                };
                break;
            }
        }
        let bytes = match self {
            Self::Plain(t) => t.decode(&ids)?.into_bytes(),
            Self::Dialog(t) => {
                t.decode_bytes(&ids[..ids.len() - usize::from(reason != "length")])?
            }
        };
        if std::str::from_utf8(&bytes).is_err() {
            reason = "invalid";
        }
        Ok(Reply {
            reason,
            prefix,
            ids,
            bytes,
        })
    }
}

fn from_hex(raw: &str) -> TokenResult<String> {
    if !raw.len().is_multiple_of(2) || !raw.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("expected hex-encoded UTF-8".into());
    }
    let bytes = (0..raw.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&raw[i..i + 2], 16))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(String::from_utf8(bytes)?)
}

// Hex framing preserves embedded tabs, newlines and invalid model
// output. With carry, a blank line starts an independent conversation.
fn batch(
    format: &Format,
    stream: &mut NeuralTokenSession<'_>,
    delays: Delays,
    between: Option<u32>,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let mut live = false;
    for line in src.lines() {
        let line = line?;
        if between.is_some() && line.is_empty() {
            live = false;
            continue;
        }
        let (limit, raw) = line
            .split_once('\t')
            .ok_or("expected limit and hex prompt")?;
        let prompt = from_hex(raw)?;
        let limit = limit.parse()?;
        let reply = if let Some(ticks) = between.filter(|_| live) {
            for _ in 0..ticks {
                stream.tick_without_input()?;
            }
            format.continue_timed(stream, &prompt, limit, delays)?
        } else {
            format.generate_timed(stream, &prompt, limit, delays)?
        };
        write_reply(&mut out, &reply)?;
        live |= reply.reason != "unsupported";
    }
    Ok(())
}

fn write_reply(out: &mut impl Write, reply: &Reply) -> io::Result<()> {
    write!(
        out,
        "{}\t{}\t{}\t",
        reply.reason,
        reply.prefix,
        reply.ids.len()
    )?;
    for b in &reply.bytes {
        write!(out, "{b:02x}")?;
    }
    write!(out, "\t")?;
    for (i, id) in reply.ids.iter().enumerate() {
        if i > 0 {
            write!(out, ",")?;
        }
        write!(out, "{id}")?;
    }
    writeln!(out)?;
    out.flush()
}

fn input_offsets(choice: &str) -> TokenResult<SharedInput> {
    match choice {
        "bias" => Ok(SharedInput::Bias),
        "memory" => Ok(SharedInput::Memory),
        "both" => Ok(SharedInput::Both),
        _ => Err("expected bias, memory or both".into()),
    }
}

fn inference(path: &Path, mode: &str, args: &[String], device: Option<usize>) -> TokenResult<()> {
    let (stored, checkpoint, vocab) = Writes::read(BufReader::new(File::open(path)?))?;
    let (writes, args) = match args {
        [flag, values @ ..] if flag == "--writes" && matches!(mode, "history" | "activity") => {
            (Writes::parse(values)?, &args[..0])
        }
        [flag, x, rest @ ..]
            if flag == "--probe-write-scale"
                && matches!(mode, "raw" | "batch" | "population" | "population-dialog") =>
        {
            (stored.probe_scale(x)?, rest)
        }
        _ => (stored, args),
    };
    let trace = writes.rule()?;
    if mode == "input-pulse" {
        let (n, three) = match args {
            [n] => (n, false),
            [n, flag] if flag == "--three" => (n, true),
            _ => return Err("input-pulse requires QUIET [--three]".into()),
        };
        if device.is_some() {
            return Err("input-pulse is a CPU diagnostic".into());
        }
        let model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        return input_pulse::run(
            &model,
            n.parse()?,
            three,
            io::BufWriter::new(io::stdout().lock()),
        );
    }
    let format = Format::for_inference(mode, vocab)?;
    let (mut model, args) = match args {
        [flag, which, rest @ ..]
            if flag == "--block-contacts"
                && matches!(
                    mode,
                    "timeline" | "population" | "population-dialog" | "batch" | "raw"
                ) =>
        {
            (contact_block::branch(&checkpoint, which)?, rest)
        }
        [flag, kind, list, rest @ ..]
            if flag == "--probe-input" && matches!(mode, "raw" | "batch") =>
        {
            let ports = list
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<usize>, _>>()?;
            (
                NeuralTokenInference::from_checkpoint_probing_inputs(
                    &checkpoint,
                    input_offsets(kind)?,
                    &ports,
                )?,
                rest,
            )
        }
        [flag, retention, gain, coupling, rest @ ..]
            if mode == "teacher" && flag == "--diagnose-slow" =>
        {
            (
                NeuralTokenInference::from_checkpoint_probing_slow(
                    &checkpoint,
                    nerva::core::continuous::SlowState {
                        retention: retention.parse()?,
                        input_gain: gain.parse()?,
                        coupling: coupling.parse()?,
                    },
                )?,
                rest,
            )
        }
        _ => (NeuralTokenInference::from_checkpoint(&checkpoint)?, args),
    };
    drop(checkpoint);
    if matches!(mode, "population" | "population-dialog") {
        if device.is_some() || !args.is_empty() {
            return Err("population reads CPU requests from standard input".into());
        }
        return population::run(
            &format,
            &mut model,
            trace,
            io::stdin().lock(),
            io::BufWriter::new(io::stdout().lock()),
        );
    }
    if matches!(mode, "feedback" | "feedback-dialog") {
        if device.is_some() || !args.is_empty() {
            return Err("feedback reads CPU comparisons from standard input".into());
        }
        return feedback::run(
            &format,
            &mut model,
            trace,
            io::stdin().lock(),
            io::BufWriter::new(io::stdout().lock()),
        );
    }
    if mode == "separation" {
        if device.is_some() || !args.is_empty() {
            return Err("separation compares CPU trajectories from standard input".into());
        }
        return separation::run(&format, &mut model, trace);
    }
    if mode == "gradient" {
        if device.is_some() || !args.is_empty() {
            return Err("gradient reads independent CPU requests from standard input".into());
        }
        return probe::gradient(&format, &mut model, trace);
    }
    #[cfg(feature = "cuda")]
    let gpu = device.map(nerva::compute::CudaCompute::new).transpose()?;
    #[cfg(not(feature = "cuda"))]
    if device.is_some() {
        return Err("build with cuda for GPU inference".into());
    }
    let period = model.ticks_per_token();
    if mode == "activity" {
        if device.is_some() || !args.is_empty() {
            return Err("activity observes CPU trajectories from standard input".into());
        }
        return history::activity(&format, &mut model, period, trace);
    }
    let transfer = matches!(mode, "transfer" | "transfer-dialog")
        .then(|| transfer::Layout::new(&model))
        .transpose()?;
    let mut stream = match () {
        #[cfg(feature = "cuda")]
        _ if gpu.is_some() => model.cuda_session(gpu.as_ref().unwrap(), trace)?,
        _ => model.session(trace)?,
    };
    if let Some(layout) = transfer {
        return transfer::run(&format, &mut stream, layout, args);
    }
    let (args, output_wait) = match args {
        [rest @ .., flag, n]
            if flag == "--output-wait"
                && (matches!(mode, "chat" | "batch" | "raw" | "probe" | "teacher")
                    || (matches!(mode, "ask" | "complete") && rest.len() >= 2)) =>
        {
            (rest, n.parse::<u32>()?)
        }
        _ => (args, 0),
    };
    let (args, wait) = match args {
        [rest @ .., flag, n]
            if flag == "--response-wait"
                && (matches!(
                    mode,
                    "chat" | "batch" | "raw" | "timeline" | "probe" | "teacher"
                ) || (matches!(mode, "ask" | "complete") && rest.len() >= 2)) =>
        {
            (rest, n.parse::<u32>()?)
        }
        _ => (args, 0),
    };
    let (args, prompt_wait) = match args {
        [rest @ .., flag, n]
            if flag == "--prompt-wait"
                && (matches!(mode, "batch" | "chat") || (mode == "ask" && rest.len() == 2)) =>
        {
            (rest, n.parse::<u32>()?)
        }
        _ => (args, 0),
    };
    let (args, input_wait) = match args {
        [rest @ .., flag, n]
            if flag == "--input-wait"
                && (matches!(mode, "batch" | "raw" | "chat" | "probe" | "teacher")
                    || (matches!(mode, "ask" | "complete") && rest.len() == 2)) =>
        {
            (rest, n.parse::<u32>()?)
        }
        _ => (args, 0),
    };
    let delays = Delays {
        input: input_wait,
        prompt: prompt_wait,
        response: wait,
        output: output_wait,
    };
    if mode == "chat" {
        let [count] = args else {
            return Err("expected chat CHECKPOINT LIMIT".into());
        };
        return chat::run(
            &format,
            &mut stream,
            delays,
            count.parse()?,
            io::stdin().lock(),
            io::stdout().lock(),
            io::stderr().lock(),
        );
    }
    if matches!(mode, "ask" | "complete") {
        let [prompt, count] = args else {
            return Err("expected ask|complete CHECKPOINT PROMPT LIMIT".into());
        };
        let reply = format.generate_timed(&mut stream, prompt, count.parse()?, delays)?;
        if reply.reason == "unsupported" {
            return Err("prompt contains a character outside the trained alphabet".into());
        }
        let answer = String::from_utf8(reply.bytes)?;
        for c in answer.chars() {
            if c.is_control() && !matches!(c, '\n' | '\t') {
                print!("{}", c.escape_default());
            } else {
                print!("{c}");
            }
        }
        println!();
        if mode == "ask" && reply.reason != "stop" {
            eprintln!("finish={}", reply.reason);
        }
        return Ok(());
    }
    if mode == "teacher" {
        let signals = match args {
            [] => false,
            [s] if s == "--signals" => true,
            _ => return Err(
                "expected teacher CHECKPOINT [--diagnose-slow RETENTION GAIN COUPLING] [--signals]"
                    .into(),
            ),
        };
        return probe::teacher(&format, &mut stream, signals, delays);
    }
    if matches!(mode, "batch" | "raw") {
        let between = match args {
            [] => None,
            [flag] if flag == "--carry" => Some(0),
            [flag, gap, ticks] if flag == "--carry" && gap == "--between-turns" => {
                let n = ticks.parse::<u32>()?;
                if n == u32::MAX {
                    return Err("invalid inter-turn delay".into());
                }
                Some(n)
            }
            _ => {
                return Err(
                    "expected [--carry [--between-turns TICKS]] before timing options".into(),
                );
            }
        };
        return batch(
            &format,
            &mut stream,
            delays,
            between,
            io::stdin().lock(),
            io::stdout().lock(),
        );
    }
    if !args.is_empty() {
        return Err("batch mode reads requests from standard input".into());
    }
    if mode == "timeline" {
        return timeline::run(&format, &mut stream, wait);
    }
    if mode == "history" {
        return history::run(&format, &mut stream, period);
    }
    if mode == "probe" {
        return probe::run(&format, &mut stream, delays);
    }
    Err("unknown inference mode".into())
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (device, args) = match &args[..] {
        [flag, d, rest @ ..] if flag == "--device" => (Some(d.parse()?), rest),
        other => (None, other),
    };
    match args {
        [mode, source, dest] if mode == "freeze" && device.is_none() => {
            train::freeze(Path::new(source), Path::new(dest))
        }
        [mode, rest @ ..] if mode == "roles" && device.is_none() => train::roles::run(rest),
        [mode, rest @ ..] if mode == "corpus" && device.is_none() => corpus::run(rest),
        [mode, rest @ ..] if mode == "train" => train::run(rest, device),
        #[cfg(feature="cuda")]
        [mode, rest @ ..] if mode == "profile" => profile::profile(rest,device),
        [mode, path, rest @ ..]
            if matches!(
                mode.as_str(),
                "chat" | "ask" | "complete" | "raw" | "timeline" | "separation" | "transfer" | "transfer-dialog" | "feedback" | "feedback-dialog" | "population" | "population-dialog" | "input-pulse" | "batch" | "probe" | "teacher" | "history" | "activity" | "gradient"
            ) =>
        {
            inference(Path::new(path), mode, rest, device)
        }
        _ => Err("expected roles SEED PAIRS CELL DIR, corpus PAIRS MERGES [--separate-spaces|--alphabet SYMBOLS] [--lexicon INDICES] [--prompt-merges LIMITS] [--target-prefix LENGTHS] [--encode], freeze TRAINING.nvs OUTPUT.nvt or [--device ORDINAL] train|profile|chat|ask|complete|batch|raw|timeline|separation|transfer|transfer-dialog|feedback|feedback-dialog|population|population-dialog|input-pulse|probe|teacher|history|activity|gradient".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_wait_separates_repeated_letters_with_no_leading_or_trailing_pause() -> TokenResult<()>
    {
        for (f, n) in [
            (Format::Plain(Tokenizer::from_text("ABC12.?ß")), 8),
            (Format::Dialog(DialogTokenizer::train(["ABC 12?"], 0)?), 258),
        ] {
            let mut model =
                nerva_token::NeuralTokenModel::from_size(2 * n + 32, n, 17, Default::default())?;
            let mut stream = model.session(rule()?)?;
            let (ids, marker) = match &f {
                Format::Plain(t) => (t.encode("AAB")?, 0),
                Format::Dialog(t) => (t.prompt("AAB")?, 3),
            };
            assert_eq!(ids[0], ids[1]);
            let delays = Delays {
                input: 1,
                prompt: marker,
                response: 2,
                output: 1,
            };
            let actual = f.generate_timed(&mut stream, "AAB", 4, delays)?;
            let ticks = stream.ticks();
            let logits = stream.observe()?.logits.to_vec();
            stream.reset_sequence()?;
            for (i, &id) in ids.iter().enumerate() {
                if i > 0 {
                    stream.tick_without_input()?;
                }
                if i + 1 == ids.len() {
                    for _ in 0..marker {
                        stream.tick_without_input()?;
                    }
                }
                stream.advance_token(id)?;
            }
            let expected = f.reply(&mut stream, ids.len(), 4, delays)?;
            assert_eq!(actual.prefix, ids.len());
            assert_eq!(actual.ids, expected.ids);
            assert_eq!(stream.ticks(), ticks);
            assert_eq!(stream.observe()?.logits, logits);
        }
        Ok(())
    }

    #[test]
    fn carry_matches_continuous_free_generation_with_and_without_dialogue_tokens() -> TokenResult<()>
    {
        for (f, n) in [
            (Format::Plain(Tokenizer::from_text("ABC12.?ß")), 8),
            (Format::Dialog(DialogTokenizer::train(["ABC 12?"], 0)?), 258),
        ] {
            let mut model =
                nerva_token::NeuralTokenModel::from_size(2 * n + 32, n, 17, Default::default())?;
            let mut stream = model.session(rule()?)?;
            let delays = Delays {
                input: 1,
                prompt: 0,
                response: 2,
                output: 1,
            };
            let text = "3\t4142\n2\t4341\n";
            let mut observed = Vec::new();
            batch(
                &f,
                &mut stream,
                delays,
                Some(3),
                text.as_bytes(),
                &mut observed,
            )?;
            let ticks = stream.ticks();
            let logits = stream.observe()?.logits.to_vec();
            let mut expected = Vec::new();
            let first = f.generate_timed(&mut stream, "AB", 3, delays)?;
            write_reply(&mut expected, &first)?;
            for _ in 0..3 {
                stream.tick_without_input()?;
            }
            let second = f.continue_timed(&mut stream, "CA", 2, delays)?;
            write_reply(&mut expected, &second)?;
            assert_eq!(ticks, stream.ticks());
            assert_eq!(logits, stream.observe()?.logits);
            assert_eq!(observed, expected);
            let mut independent = Vec::new();
            let mut blank = Vec::new();
            batch(
                &f,
                &mut stream,
                delays,
                None,
                text.as_bytes(),
                &mut independent,
            )?;
            batch(
                &f,
                &mut stream,
                delays,
                Some(3),
                b"3\t4142\n\n2\t4341\n".as_slice(),
                &mut blank,
            )?;
            assert_eq!(independent, blank);
            assert!(stream.ticks() < ticks);
        }
        Ok(())
    }

    #[test]
    fn plain_text_and_dialogue_cannot_use_each_others_interactive_mode() {
        let plain = Tokenizer::from_text("ABC12.ß");
        let dialog = DialogTokenizer::train(["Zwei Wörter"], 3).unwrap();
        assert!(matches!(
            Format::for_inference("complete", plain.clone()),
            Ok(Format::Plain(_))
        ));
        assert!(Format::for_inference("ask", plain).is_err());
        assert!(Format::for_inference("complete", dialog.tokenizer().clone()).is_err());
        assert!(matches!(
            Format::for_inference("ask", dialog.tokenizer().clone()),
            Ok(Format::Dialog(_))
        ));
    }
}
