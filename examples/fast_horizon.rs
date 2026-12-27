//! H95. Isolate the gradient of one delayed animal verb on the H94 graph.
#[path = "fast_language/corpus.rs"]
mod corpus;

use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::num::NonZeroUsize;

const CUE: usize = 10;
const REPEATS: [usize; 4] = [0, 1, 4, 16];

fn sequence(story: &[usize], repeats: usize) -> Vec<usize> {
    let mut tokens = story[..12].to_vec();
    for _ in 0..repeats {
        tokens.extend_from_slice(&story[12..18]);
    }
    tokens.extend_from_slice(&story[18..20]);
    tokens
}

// H95 follow-up. Every available middle sentence once, retaining the
// original last sentence and changing only the previous 90 filler tokens.
fn mixed_sequence(story: &[usize], data: &corpus::Corpus) -> Vec<usize> {
    let mut tokens = story[..12].to_vec();
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(&story[12..18]);
    for row in data.validation.iter().chain(&data.test).chain(&data.train) {
        if seen.insert(&row[12..18]) {
            tokens.extend_from_slice(&row[12..18]);
        }
    }
    assert_eq!(seen.len(), 16);
    tokens.extend_from_slice(&story[12..20]);
    tokens
}

fn measure(
    model: &mut TokenModel,
    rule: ActivityTrace,
    corpus: &corpus::Corpus,
    seed: u64,
    update: usize,
) -> TokenResult<()> {
    for story in 56..64 {
        let row = &corpus.test[story];
        let cases = REPEATS.map(|n| ("", sequence(row, n)));
        for (suffix, tokens) in cases
            .into_iter()
            .chain([("Mixed", mixed_sequence(row, corpus))])
        {
            let final_input = tokens.len() - 2;
            let gap = final_input - CUE;
            assert_eq!(tokens.iter().filter(|&&id| id == tokens[CUE]).count(), 1);
            for (arm, scale) in [("Fast", rule.scale), ("NoWrite", 0.)] {
                let mut profile = Vec::new();
                let report = model.observe_final_activity_gradient(
                    ActivityTrace { scale, ..rule },
                    &tokens,
                    |i, h, s, e| {
                        if i >= CUE {
                            profile.push((final_input - i, h, s, e));
                        }
                    },
                )?;
                let loss = report.loss;
                let embedding = profile[0].3;
                for (lag, h, s, _) in profile {
                    println!(
                        "{seed}\t{update}\t{arm}{suffix}\t{story}\t{gap}\t{lag}\t{loss}\t{h:e}\t{s:e}\t{embedding:e}"
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() -> TokenResult<()> {
    let seed: u64 = std::env::args().nth(1).ok_or("expected SEED")?.parse()?;
    let data = corpus::build(256, 64, 64);
    let shape = ModelSize {
        neurons: 1000,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let mut model = TokenModel::from_size_with_width_scaled_head(
        shape,
        seed,
        1e-4,
        0.003 * 64. / 250.,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    println!("seed\tupdate\tarm\tstory\tgap\tlag\tverb_nll\tdh\tds\tcue_embedding");
    measure(&mut model, rule, &data, seed, 0)?;
    let mut indices: Vec<_> = (0..256).collect();
    let mut rng = SplitMix64::new(94100);
    for epoch in 0..2 {
        for i in (1..indices.len()).rev() {
            indices.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        for (i, batch) in indices.chunks_exact(4).enumerate() {
            let words: Vec<_> = batch.iter().map(|&j| data.train[j].clone()).collect();
            let report = model.train_activity_language(rule, &words)?;
            eprintln!("{seed}\t{}\t{:.9}", epoch * 64 + i + 1, report.loss);
        }
    }
    measure(&mut model, rule, &data, seed, 128)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_intervening_sentence_changes_with_gap() {
        let data = corpus::build(256, 64, 64);
        for words in &data.test[56..] {
            assert_eq!(sequence(words, 1), words[..20]);
            let mixed = mixed_sequence(words, &data);
            assert_eq!(mixed.len(), 110);
            assert_eq!(&mixed[..12], &words[..12]);
            assert_eq!(&mixed[102..], &words[12..20]);
            for n in REPEATS {
                let ids = sequence(words, n);
                assert_eq!(&ids[..12], &words[..12]);
                assert_eq!(&ids[ids.len() - 2..], &words[18..20]);
                assert_eq!(ids.len() - 2 - CUE, 2 + 6 * n);
            }
        }
    }
}
