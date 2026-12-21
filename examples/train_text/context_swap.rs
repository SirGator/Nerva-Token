use super::{EvaluationReadout, normalize};
use nerva_token::{DeclarativeReadout, TokenModel, TokenResult};
use std::collections::BTreeMap;
use std::fs;

const MAX_PREFIX: usize = 48;
const TAIL: usize = 2;
const TARGET: usize = 16;
const MAX_PAIRS: usize = 64;

const BLOCK: usize = 96;

fn matched_pairs(tokens: &[usize]) -> Vec<(usize, usize)> {
    let mut unmatched: BTreeMap<&[usize], Vec<(usize, usize)>> = BTreeMap::new();
    let mut used = vec![false; tokens.len() / BLOCK];
    let mut pairs = Vec::new();
    for block in 0..used.len() {
        let start = block * BLOCK;
        let cuts = start + MAX_PREFIX..=start + BLOCK - TARGET;
        let matched = cuts.clone().find_map(|cut| {
            let tail = &tokens[cut - TAIL..cut];
            unmatched.get(tail)?.iter().copied()
                .find(|&(previous, _)| !used[previous])
                .map(|(previous, first)| (previous, first, cut))
        });
        if let Some((previous, first, cut)) = matched {
            used[previous] = true;
            pairs.push((first, cut));
        } else {
            for cut in cuts {
                unmatched.entry(&tokens[cut - TAIL..cut]).or_default().push((block, cut));
            }
        }
    }
    if pairs.len() <= MAX_PAIRS {
        return pairs;
    }
    (0..MAX_PAIRS)
        .map(|index| pairs[index * pairs.len() / MAX_PAIRS])
        .collect()
}

fn score(
    model: &mut TokenModel,
    readout: &DeclarativeReadout,
    prompt: &[usize],
    target: &[usize],
) -> TokenResult<f32> {
    let mut sequence = prompt.to_vec();
    sequence.extend_from_slice(target);
    let (report, _) = model.evaluate_declarative_suffix(&sequence, prompt.len() - 1, readout.clone())?;
    if report.tokens != target.len() {
        return Err("scored token count does not match the context-swap target".into());
    }
    Ok(report.loss)
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, args @ ..] = args else {
        return Err("usage: train_text --score-context-swaps MODEL [--archived-readout|--archived-backbone] DOCUMENT...".into());
    };
    let (selection, documents) = EvaluationReadout::parse(args);
    if documents.is_empty() {
        return Err("provide at least one context-swap document".into());
    }
    let (mut model, tokenizer, readout) = selection.load(path)?;
    println!("document\ttarget_cut\tother_cut\tprefix_tokens\tmatched_tail\ttarget_tokens\ttrue_loss\tswapped_loss");
    for path in documents {
        let text = normalize(&fs::read_to_string(path)?);
        let tokens = tokenizer.encode(&text)?;
        let pairs = matched_pairs(&tokens);
        if pairs.is_empty() {
            return Err(format!("{path}: no disjoint windows with matching final tokens").into());
        }
        for (left, right) in pairs {
            for (target_cut, other_cut) in [(left, right), (right, left)] {
                for prefix in [24, MAX_PREFIX] {
                    let actual = &tokens[target_cut - prefix..target_cut];
                    let swapped = &tokens[other_cut - prefix..other_cut];
                    for target_tokens in [4, TARGET] {
                        let target = &tokens[target_cut..target_cut + target_tokens];
                        let true_loss = score(&mut model, &readout, actual, target)?;
                        let swapped_loss = score(&mut model, &readout, swapped, target)?;
                        println!("{path:?}\t{target_cut}\t{other_cut}\t{prefix}\t{TAIL}\t{target_tokens}\t{true_loss:.9}\t{swapped_loss:.9}");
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
    fn pairs_are_disjoint_and_match_the_last_tokens() {
        let mut tokens = Vec::new();
        for index in 0..4 {
            tokens.extend(vec![index; BLOCK]);
            let cut = index * BLOCK + MAX_PREFIX;
            tokens[cut - 2..cut].copy_from_slice(&[7, index % 2]);
        }
        let pairs = matched_pairs(&tokens);
        assert_eq!(pairs, vec![(48, 240), (144, 336)]);
        for (left, right) in pairs {
            assert!(left + TARGET <= right - MAX_PREFIX);
            assert_eq!(tokens[left - TAIL..left], tokens[right - TAIL..right]);
            assert_ne!(tokens[left - 3], tokens[right - 3]);
        }
    }
}
