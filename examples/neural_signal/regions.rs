//! H103. Factorial contact counts and grammar tests after decoding.
use super::*;
use nerva::core::{Network, NeuronId};
use nerva_token::RegionalContacts;
use std::io::BufWriter;
use std::path::Path;

pub fn build(layout: &str, seed: u64) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
    let (input_to_core, core_to_output) = match layout {
        "seed" => return NeuralTokenModel::seed_graph(1000, VOCAB, 16, seed),
        "balanced" => (2160, 2160),
        "input" => (5400, 2160),
        "output" => (2160, 5400),
        "broad" => (5400, 5400),
        _ => return Err("unknown graph layout".into()),
    };
    NeuralTokenModel::regional_graph(
        1000,
        VOCAB,
        RegionalContacts {
            input_to_core,
            core_to_output,
            output_to_core: 2160,
            core_to_core: 16000 - input_to_core - core_to_output - 2160,
        },
        seed,
    )
}

pub(super) fn valid(output: &[usize], target: &[usize], words: &[String]) -> bool {
    output.len() == LEN - ANIMAL - 1
        && output[0] == target[ANIMAL + 1]
        && corpus::MIDDLE.iter().any(|sentence| {
            sentence
                .split_whitespace()
                .eq(output[1..7].iter().map(|&id| words[id].as_str()))
        })
        && corpus::LAST.contains(&words[output[7]].as_str())
        && output[8..] == target[VERB..]
}

/// All grammar checks happen after greedy feedback on the original ports.
pub fn audit(
    trial: &mut Trial,
    data: &Corpus,
    layout: &str,
    seed: u64,
    path: &Path,
    split: &str,
) -> TokenResult<()> {
    let full;
    let rows = if split == "validation" {
        &data.validation
    } else if split == "fresh" {
        &data.test
    } else {
        full = corpus::build(0, 0, 320);
        assert_eq!(data.vocab, full.vocab);
        assert_eq!(&full.test[..64], data.test);
        &full.test
    };
    let mut log = BufWriter::new(std::fs::File::create_new(path)?);
    let words = |ids: &[usize]| {
        ids.iter()
            .map(|&id| data.vocab[id].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    writeln!(
        log,
        "layout\tseed\tsplit\trow\tprompt\ttarget_verb\tcontinuation\tcorrect_verb\tvalid\texact"
    )?;
    for (index, row) in rows.iter().enumerate() {
        trial.model.reset_state()?;
        trial.model.clear_synaptic_trace();
        let mut session = trial.model.session(trial.trace)?;
        for &token in &row[..=ANIMAL] {
            session.push_token(token)?;
        }
        let mut output = Vec::new();
        for _ in ANIMAL + 1..LEN {
            let id = session.greedy_next()?;
            output.push(id);
            if id == corpus::EOS {
                break;
            }
        }
        let split = if split != "test" {
            split
        } else if index < 64 {
            "original"
        } else {
            "extra"
        };
        let verb = output.get(VERB - ANIMAL - 1) == Some(&row[VERB]);
        let ok = valid(&output, row, &data.vocab);
        let exact = output == row[ANIMAL + 1..];
        assert!(!exact || ok);
        assert!(!ok || verb);
        writeln!(
            log,
            "{layout}\t{seed}\t{split}\t{index}\t{}\t{}\t{}\t{}\t{}\t{}",
            words(&row[..=ANIMAL]),
            data.vocab[row[VERB]],
            words(&output),
            u8::from(verb),
            u8::from(ok),
            u8::from(exact)
        )?;
    }
    log.flush()?;
    Ok(())
}

#[test]
fn accepts_new_middle_but_rejects_splices_incomplete_endings_and_wrong_animals() {
    let c = corpus::build(256, 64, 320);
    for row in &c.test {
        assert!(valid(&row[11..], row, &c.vocab));
        assert!(!valid(&row[11..22], row, &c.vocab));
    }
    let mut variant = c.test[0][11..].to_vec();
    let other = c.test.iter().find(|r| r[12..18] != variant[1..7]).unwrap();
    variant[1..7].copy_from_slice(&other[12..18]);
    assert!(valid(&variant, &c.test[0], &c.vocab));
    assert!(!valid(&variant, &c.test[1], &c.vocab));
    variant[2] = corpus::EOS;
    assert!(!valid(&variant, &c.test[0], &c.vocab));
}
