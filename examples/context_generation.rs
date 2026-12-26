//! H85. One full-vocabulary next-token head, with a single uninterrupted
//! causal stream from the first word through the last generated word.
use nerva_token::{
    ActivityTrace, EventStream, EventTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel,
    TokenResult,
};
use std::collections::BTreeSet;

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

// Only the teacher-forced training pass calls this function.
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

fn stories() -> Vec<Vec<usize>> {
    let phrases = [
        ["Licht", "flackert"],
        ["Kind", "lacht"],
        ["Tor", "knarrt"],
        ["Ast", "knackt"],
        ["Rad", "rollt"],
        ["Bach", "rauscht"],
        ["Zweig", "wippt"],
        ["Schild", "wackelt"],
    ]
    .map(|[noun, verb]| ["Ein", noun, verb, "."].map(id));
    let mut random = SplitMix64::new(8500);
    let mut distinct = BTreeSet::new();
    let mut corpus = Vec::new();
    while corpus.len() < 72 {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Arm {
    Fast,
    End,
    Static,
    Erase,
    Blank,
}

fn graph(seed: u64) -> TokenResult<TokenModel> {
    let size = ModelSize {
        neurons: 128,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: 1040,
        vocabulary_size: VALUES as u64,
    };
    Ok(TokenModel::from_size_with_seed(size, seed)?.into_model())
}

fn present(stream: &mut EventStream<'_>, word: usize) -> TokenResult<()> {
    stream.tick(Some(word))?;
    for _ in 1..4 {
        stream.tick(None)?;
    }
    Ok(())
}

fn prompt<'a>(
    model: &'a mut TokenModel,
    arm: Arm,
    prefix: &[usize],
    story: &[usize],
) -> TokenResult<EventStream<'a>> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let gate = SynapticWriteGate::new([-0.5, 12., 9., 8.])?;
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
        _ => model.activity_stream(
            kernel,
            ActivityTrace {
                gate,
                scale: 0.65,
                peak_retention: 0.5,
                release_fraction: 0.5,
                delayed: false,
                threshold: 1e-5,
            },
        )?,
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

fn train(model: &mut TokenModel, arm: Arm, corpus: &[Vec<usize>]) -> TokenResult<Head> {
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for gap in [0, 16, 64] {
        let count = if gap == 0 { 1 } else { corpus.len() };
        for story in &corpus[..count] {
            for s in 0..SEASONS.len() {
                for a in 0..ANIMALS.len() {
                    let mut stream = prompt(model, arm, &beginning(s, a), &story[..gap])?;
                    for (i, word) in target(s, a).into_iter().enumerate() {
                        rows.push(stream.execution().outputs().to_vec());
                        labels.push(word);
                        if i + 1 < LENGTH {
                            present(&mut stream, word)?;
                        }
                    }
                }
            }
        }
    }
    Head::fit(&rows, &labels)
}

// No story labels, target sequence, allowed-word mask or position as input.
fn generate(stream: &mut EventStream<'_>, head: &Head) -> TokenResult<[usize; LENGTH]> {
    let mut result = [0; LENGTH];
    for (i, word) in result.iter_mut().enumerate() {
        *word = head.predict(stream.execution().outputs());
        if i + 1 < LENGTH {
            present(stream, *word)?;
        }
    }
    Ok(result)
}

fn main() -> TokenResult<()> {
    let seed: u64 = std::env::args().nth(1).ok_or("expected seed")?.parse()?;
    let corpus = stories();
    let (training, test) = corpus.split_at(48);
    let mut model = graph(seed)?;
    println!("seed\tarm\tgap\tstory\tseason\tanimal\tgenerated");
    for base in [Arm::Fast, Arm::End, Arm::Static] {
        let head = train(&mut model, base, training)?;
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
