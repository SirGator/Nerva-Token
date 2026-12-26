//! H85–86. One full-vocabulary next-token head, with a single uninterrupted
//! causal stream from the first word through the last generated word.
use nerva_token::{
    ActivityTrace, EventStream, EventTrace, ForecastMode, ModelSize, SplitMix64, SynapticWriteGate,
    TokenModel, TokenResult,
};
use std::collections::BTreeSet;
#[path = "context_generation/capacity.rs"]
mod capacity;
#[path = "context_generation/joint.rs"]
mod joint;
#[path = "context_generation/quality.rs"]
mod quality;
#[path = "context_generation/selection.rs"]
mod selection;
#[path = "context_generation/width.rs"]
mod width;

const WORDS: &[&str] = &[
    "Es", "ist", "Winter", "Sommer", ".", "Der", "Hund", "Hahn", "Frosch", "wartet", "Jetzt",
    "bellt", "kräht", "quakt", "er", "Draußen", "schneit", "donnert", "es", "Ein", "Licht",
    "flackert", "Kind", "lacht", "Tor", "knarrt", "Ast", "knackt", "Rad", "rollt", "Bach",
    "rauscht", "Zweig", "wippt", "Schild", "wackelt",
];
const VALUES: usize = WORDS.len();
// Same regularized affine fit as H84, now scoring the whole vocabulary.
#[allow(dead_code)]
#[path = "key_value_recall/edge_readout.rs"]
mod readout;
use readout::Head;

const SEASONS: [&str; 2] = ["Winter", "Sommer"];
const ANIMALS: [&str; 3] = ["Hund", "Hahn", "Frosch"];
const LENGTH: usize = 7;

fn id(word: &str) -> usize {
    WORDS.iter().position(|&w| w == word).unwrap()
}

fn beginning(season: usize, animal: usize) -> [usize; 8] {
    [
        "Es",
        "ist",
        SEASONS[season],
        ".",
        "Der",
        ANIMALS[animal],
        "wartet",
        ".",
    ]
    .map(id)
}

// Labels for fitting and scoring. Generation receives no target.
fn target(season: usize, animal: usize) -> [usize; LENGTH] {
    [
        ["bellt", "kräht", "quakt"][animal],
        "er",
        ".",
        "Draußen",
        ["schneit", "donnert"][season],
        "es",
        ".",
    ]
    .map(id)
}

fn phrases() -> [[usize; 4]; 8] {
    [
        ["Licht", "flackert"],
        ["Kind", "lacht"],
        ["Tor", "knarrt"],
        ["Ast", "knackt"],
        ["Rad", "rollt"],
        ["Bach", "rauscht"],
        ["Zweig", "wippt"],
        ["Schild", "wackelt"],
    ]
    .map(|[noun, verb]| ["Ein", noun, verb, "."].map(id))
}

fn stories() -> Vec<Vec<usize>> {
    distinct_stories(72)
}

fn distinct_stories(count: usize) -> Vec<Vec<usize>> {
    let phrases = phrases();
    let mut random = SplitMix64::new(8500);
    let mut distinct = BTreeSet::new();
    let mut corpus = Vec::new();
    while corpus.len() < count {
        let mut words = Vec::new();
        for _ in 0..2 {
            let mut sentences = phrases;
            for k in (1..sentences.len()).rev() {
                sentences.swap(k, (random.next_u64() % (k as u64 + 1)) as usize);
            }
            words.extend(sentences.into_iter().flatten());
        }
        if distinct.insert(words[..16].to_vec()) {
            corpus.push(words);
        }
    }
    corpus
}

fn with_replacement() -> Vec<Vec<usize>> {
    draw(8510)
}

fn draw(seed: u64) -> Vec<Vec<usize>> {
    let phrases = phrases();
    let mut random = SplitMix64::new(seed);
    (0..24)
        .map(|_| {
            (0..16)
                .flat_map(|_| phrases[(random.next_u64() % 8) as usize])
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Arm {
    Fast,
    End,
    Static,
    Erase,
    Blank,
    Forecast(ForecastMode),
}

fn graph(seed: u64) -> TokenResult<TokenModel> {
    sized_graph(128, seed)
}

fn size(neurons: u64) -> ModelSize {
    ModelSize {
        neurons,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: 1040,
        vocabulary_size: VALUES as u64,
    }
}

fn sized_graph(neurons: u64, seed: u64) -> TokenResult<TokenModel> {
    Ok(TokenModel::from_size_with_seed(size(neurons), seed)?.into_model())
}

fn present(stream: &mut EventStream<'_>, word: usize) -> TokenResult<()> {
    stream.tick(Some(word))?;
    for _ in 1..4 {
        stream.tick(None)?;
    }
    Ok(())
}

fn fast(gate: SynapticWriteGate) -> ActivityTrace {
    ActivityTrace {
        gate,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    }
}

fn write_gate() -> TokenResult<SynapticWriteGate> {
    Ok(SynapticWriteGate::new([-0.5, 12., 9., 8.])?)
}

fn prompt<'a>(
    model: &'a mut TokenModel,
    arm: Arm,
    prefix: &[usize],
    story: &[usize],
) -> TokenResult<EventStream<'a>> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let gate = write_gate()?;
    let kernel = &[1.; 4];
    let mut stream = match arm {
        Arm::Static => model.event_stream(kernel, None)?,
        Arm::End => model.event_stream(
            kernel,
            Some(EventTrace {
                gate,
                retention: 1.,
                period: 4,
                scale: 0.5,
            }),
        )?,
        Arm::Forecast(mode) => model.predictive_activity_stream(kernel, fast(gate), mode)?,
        _ => model.activity_stream(kernel, fast(gate))?,
    };
    if arm != Arm::Blank {
        for &word in prefix {
            present(&mut stream, word)?;
        }
    }
    if arm == Arm::Erase {
        stream.clear_synaptic_trace();
    }
    for &word in story {
        present(&mut stream, word)?;
    }
    present(&mut stream, id("Jetzt"))?;
    Ok(stream)
}

struct Example {
    context: (usize, usize),
    outputs: Vec<f32>,
    next: usize,
}

// Each context starts from rest and the graph is fixed. Training responses
// can be reused across fits. The fit itself only sees the selected rows.
fn examples(model: &mut TokenModel, arm: Arm, corpus: &[Vec<usize>]) -> TokenResult<Vec<Example>> {
    let mut data = Vec::new();
    for gap in [0, 16, 64] {
        let count = if gap == 0 { 1 } else { corpus.len() };
        for story in &corpus[..count] {
            for s in 0..SEASONS.len() {
                for a in 0..ANIMALS.len() {
                    let mut stream = prompt(model, arm, &beginning(s, a), &story[..gap])?;
                    for (i, word) in target(s, a).into_iter().enumerate() {
                        data.push(Example {
                            context: (s, a),
                            outputs: stream.execution().outputs().to_vec(),
                            next: word,
                        });
                        if i + 1 < LENGTH {
                            present(&mut stream, word)?;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        data.len(),
        LENGTH * SEASONS.len() * ANIMALS.len() * (1 + 2 * corpus.len())
    );
    Ok(data)
}

#[derive(Clone, Copy, Debug)]
enum Fit {
    Full,
    Holdout(usize, usize),
    Reweighted(usize, usize),
}

impl Fit {
    fn weight(self, context: (usize, usize)) -> usize {
        match self {
            Fit::Full => 1,
            Fit::Holdout(s, a) => usize::from(context != (s, a)),
            Fit::Reweighted(s, a) => match (context.0 == s, context.1 == a) {
                (true, true) => 0,
                (true, false) => 3,
                (false, true) => 4,
                (false, false) => 1,
            },
        }
    }
}

fn train(data: &[Example], fit: Fit) -> TokenResult<Head> {
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for row in data {
        for _ in 0..fit.weight(row.context) {
            rows.push(row.outputs.clone());
            labels.push(row.next);
        }
    }
    Head::fit(&rows, &labels)
}

// No story labels, target sequence, allowed-word mask or position as input.
fn generate(stream: &mut EventStream<'_>, head: &Head) -> TokenResult<[usize; LENGTH]> {
    generate_with(stream, |row| head.predict(row))
}

fn generate_with(
    stream: &mut EventStream<'_>,
    predict: impl Fn(&[f32]) -> usize,
) -> TokenResult<[usize; LENGTH]> {
    let mut result = [0; LENGTH];
    for (i, word) in result.iter_mut().enumerate() {
        *word = predict(stream.execution().outputs());
        if i + 1 < LENGTH {
            present(stream, *word)?;
        }
    }
    Ok(result)
}

fn transfer(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let mut model = graph(seed)?;
    let drawn = with_replacement();
    println!("seed\tarm\tfiller\tfit\tstory\tseason\tanimal\tgenerated");
    for arm in [Arm::Fast, Arm::End] {
        evaluate(
            &mut model,
            arm,
            training,
            test,
            &drawn,
            &format!("{seed}\t{arm:?}"),
        )?;
    }
    Ok(())
}

fn evaluate(
    model: &mut TokenModel,
    arm: Arm,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
    drawn: &[Vec<usize>],
    columns: &str,
) -> TokenResult<()> {
    let data = examples(model, arm, training)?;
    let full = train(&data, Fit::Full)?;
    for (s, season) in SEASONS.iter().enumerate() {
        for (a, animal) in ANIMALS.iter().enumerate() {
            let holdout = train(&data, Fit::Holdout(s, a))?;
            let reweighted = train(&data, Fit::Reweighted(s, a))?;
            for (fit, head) in [
                ("Full", &full),
                ("Holdout", &holdout),
                ("Reweighted", &reweighted),
            ] {
                for (filler, texts) in [("Balanced", test), ("Drawn", drawn)] {
                    for (i, story) in texts.iter().enumerate() {
                        let mut stream = prompt(model, arm, &beginning(s, a), story)?;
                        let output = generate(&mut stream, head)?.map(|w| WORDS[w]).join(" ");
                        println!("{columns}\t{filler}\t{fit}\t{i}\t{season}\t{animal}\t{output}");
                    }
                }
            }
        }
    }
    Ok(())
}

// The baseline test split stays in place. Only extend the training split.
fn scale_split() -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut train = distinct_stories(168);
    let test = train.drain(48..72).collect();
    (train, test)
}

fn grid(seed: u64, width: u64, arm: &str) -> TokenResult<()> {
    let mode = match arm {
        "Fast" => ForecastMode::Observe,
        "Predict" => ForecastMode::Predict,
        "Mirror" => ForecastMode::Mirror,
        _ => return Err("expected Fast, Predict or Mirror".into()),
    };
    if !matches!(width, 128 | 256) {
        return Err("expected 128 or 256 neurons".into());
    }
    let mut model = sized_graph(width, seed)?;
    let (train, test) = scale_split();
    let drawn = with_replacement();
    println!("seed\tneurons\tstories\tarm\tfiller\tfit\tstory\tseason\tanimal\tgenerated");
    for count in [48, 144] {
        evaluate(
            &mut model,
            Arm::Forecast(mode),
            &train[..count],
            &test,
            &drawn,
            &format!("{seed}\t{width}\t{count}\t{arm}"),
        )?;
    }
    Ok(())
}

fn main() -> TokenResult<()> {
    const USAGE: &str = concat!(
        "expected SEED [--capacity [rotate] | --transfer | --grid WIDTH ARM | --joint PAIR | --width | --replica ",
        "| --organization PAIR | --selection [WIDTH] | --selection-dose | --quality WIDTH MODE PATH]"
    );
    let args: Vec<_> = std::env::args().skip(1).collect();
    let seed: u64 = args.first().ok_or(USAGE)?.parse()?;
    if let [_, flag, width, arm] = args.as_slice()
        && flag == "--grid"
    {
        return grid(seed, width.parse()?, arm);
    }
    if args[1..] == ["--capacity"] {
        return capacity::run(seed, false);
    }
    if args[1..] == ["--capacity", "rotate"] {
        return capacity::run(seed, true);
    }
    let corpus = stories();
    let (training, test) = corpus.split_at(48);
    if let [_, flag, width, mode, path] = args.as_slice()
        && flag == "--quality"
    {
        return quality::run(
            seed,
            width.parse()?,
            mode,
            std::path::Path::new(path),
            training,
            test,
        );
    }
    if args[1..] == ["--replica"] {
        return width::replicate(seed, training);
    }
    if args[1..] == ["--width"] {
        return width::run(seed, training, test);
    }
    if args[1..] == ["--selection-dose"] {
        return selection::dose(seed);
    }
    if args[1..] == ["--selection"] {
        return selection::run(seed);
    }
    if let [_, flag, width] = args.as_slice()
        && flag == "--selection"
    {
        return selection::sized(seed, width.parse()?);
    }
    if let [_, flag, pair] = args.as_slice()
        && flag == "--organization"
    {
        return joint::organization::run(seed, pair.parse()?);
    }
    if let [_, flag, pair] = args.as_slice()
        && flag == "--joint"
    {
        return joint::run(seed, pair.parse()?, training, test);
    }
    if args[1..] == ["--transfer"] {
        return transfer(seed, training, test);
    }
    if args.len() != 1 {
        return Err(USAGE.into());
    }
    let mut model = graph(seed)?;
    println!("seed\tarm\tgap\tstory\tseason\tanimal\tgenerated");
    for base in [Arm::Fast, Arm::End, Arm::Static] {
        let head = train(&examples(&mut model, base, training)?, Fit::Full)?;
        let variants: &[Arm] = match base {
            Arm::Fast => &[Arm::Fast, Arm::Erase, Arm::Blank],
            _ => std::slice::from_ref(&base),
        };
        for &arm in variants {
            for gap in [0, 16, 32, 64] {
                let count = if gap == 0 { 1 } else { test.len() };
                for (i, story) in test[..count].iter().enumerate() {
                    for (s, season) in SEASONS.iter().enumerate() {
                        for (a, animal) in ANIMALS.iter().enumerate() {
                            let mut stream =
                                prompt(&mut model, arm, &beginning(s, a), &story[..gap])?;
                            let generated =
                                generate(&mut stream, &head)?.map(|w| WORDS[w]).join(" ");
                            println!(
                                "{seed}\t{arm:?}\t{gap}\t{i}\t{season}\t{animal}\t{generated}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_training_keeps_the_h85_test_split_disjoint() {
        let (train, test) = scale_split();
        let prior = stories();
        assert_eq!(&prior[..48], &train[..48]);
        assert_eq!(&prior[48..], test);
        assert_eq!(train.len(), 144);
        assert_eq!(
            train
                .iter()
                .chain(&test)
                .map(|w| &w[..16])
                .collect::<BTreeSet<_>>()
                .len(),
            168
        );
        for words in with_replacement() {
            assert!(!train.contains(&words));
        }
    }

    #[test]
    fn balance_keeps_the_held_out_pair_absent() {
        for s in 0..2 {
            for a in 0..3 {
                let mut seasons = [0; 2];
                let mut animals = [0; 3];
                for (i, sw) in seasons.iter_mut().enumerate() {
                    for (j, aw) in animals.iter_mut().enumerate() {
                        let w = Fit::Reweighted(s, a).weight((i, j));
                        assert_eq!(w == 0, (s, a) == (i, j));
                        assert_eq!(Fit::Holdout(s, a).weight((i, j)), usize::from(w > 0));
                        *sw += w;
                        *aw += w;
                    }
                }
                assert_eq!(animals, [4; 3]);
                assert_eq!(seasons, [6; 2]);
            }
        }
    }

    #[test]
    fn context_changes_one_word_and_is_never_copied() {
        let cues = beginning(0, 0);
        let reference = target(0, 0);
        for (s, a, pos) in [(0, 1, 0), (0, 2, 0), (1, 0, 4)] {
            assert_eq!(
                beginning(s, a)
                    .iter()
                    .zip(cues)
                    .filter(|(x, y)| **x != *y)
                    .count(),
                1
            );
            let changed: Vec<_> = (0..LENGTH)
                .filter(|&i| reference[i] != target(s, a)[i])
                .collect();
            assert_eq!(changed, [pos]);
        }
        let corpus = stories();
        assert_eq!(corpus.len(), 72);
        assert_eq!(
            corpus
                .iter()
                .map(|x| &x[..16])
                .collect::<BTreeSet<_>>()
                .len(),
            72
        );
        for word in SEASONS.into_iter().chain(ANIMALS) {
            assert!(corpus.iter().all(|story| !story.contains(&id(word))));
            for s in 0..2 {
                for a in 0..3 {
                    assert!(!target(s, a).contains(&id(word)));
                }
            }
        }
        for story in &corpus {
            for block in story.chunks_exact(32) {
                assert_eq!(block.chunks_exact(4).collect::<BTreeSet<_>>().len(), 8);
            }
        }
    }

    #[test]
    fn drawn_fillers_keep_the_words_but_change_the_counts() {
        let corpus = stories();
        let drawn = with_replacement();
        assert_eq!(drawn.len(), 24);
        assert_eq!(drawn.iter().collect::<BTreeSet<_>>().len(), drawn.len());
        let phrases = phrases();
        let mut balanced = Vec::new();
        for (index, story) in drawn.into_iter().enumerate() {
            assert_eq!(story.len(), 64);
            assert!(!corpus.contains(&story));
            let mut counts = [0; 8];
            for sentence in story.chunks_exact(4) {
                let i = phrases.iter().position(|p| p == sentence).unwrap();
                counts[i] += 1;
            }
            if counts == [2; 8] {
                balanced.push(index);
            }
        }
        // Sampling with replacement can also yield a balanced multiset.
        // Keep this draw in the comparison.
        assert_eq!(balanced, [21]);
    }

    #[test]
    fn feedback_follows_the_predicted_word_even_when_wrong() -> TokenResult<()> {
        // Always emit a word that never occurs in the supervised continuations.
        let head = Head::fit(&[vec![0.; 128]], &[id("Tor")])?;
        let mut model = graph(12201)?;
        let corpus = stories();
        let start = beginning(0, 0);
        let story = &corpus[48][..16];
        let mut stream = prompt(&mut model, Arm::Fast, &start, story)?;
        let clock = stream.ticks();
        let words = generate(&mut stream, &head)?;
        assert_eq!(words, [id("Tor"); LENGTH]);
        assert_eq!(stream.ticks(), clock + 4 * (LENGTH as u64 - 1));
        let out = stream.execution().outputs().to_vec();
        let traces = stream.execution().synaptic_trace().to_vec();
        drop(stream);
        let mut check = prompt(&mut model, Arm::Fast, &start, story)?;
        for _ in 1..LENGTH {
            present(&mut check, id("Tor"))?;
        }
        assert_eq!(out, check.execution().outputs());
        assert_eq!(traces, check.execution().synaptic_trace());
        Ok(())
    }
}
