//! H95. Change the number of predictive dependencies, not the sequence budget.
use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::num::NonZeroUsize;

const VOCAB: [&str; 18] = [
    "<s>", "</s>", "Rot", "Blau", "zieht", ",", "und", ".", "Nun", "ruft", "Mia", "Jan", "Leo",
    "Ben", "Anna", "Emil", "Ada", "Paul",
];
const CUE: [usize; 3] = [3, 6, 9];
const CALL: [usize; 3] = [14, 17, 20];
const TRAIN: [usize; 3] = [0, 1, 2];
const VALIDATION: [usize; 3] = [0, 2, 6];
const TEST: [usize; 3] = [0, 3, 5];

fn corpus(names: [usize; 3], dense: bool) -> Vec<Vec<usize>> {
    let mut rows = Vec::new();
    for scene in 0..8 {
        let [a, b, c] = names.map(|offset| 10 + (scene + offset) % 8);
        for bits in 0..8 {
            let mut words = vec![
                0, a, 4, 0, 5, b, 0, 6, c, 0, 7, 8, 9, a, 0, 5, b, 0, 6, c, 0, 7, 1,
            ];
            for extra in 0..if names == TRAIN { 4 } else { 1 } {
                for slot in 0..3 {
                    words[CUE[slot]] = 2 + ((bits >> slot) & 1);
                    // The high bit of extra is always zero. The third mapping is
                    // equally reliable under both training distributions.
                    let calls = if dense { bits } else { bits ^ extra };
                    words[CALL[slot]] = 2 + ((calls >> slot) & 1);
                }
                rows.push(words.clone());
            }
        }
    }
    rows
}

fn evaluate(
    model: &mut TokenModel,
    rule: ActivityTrace,
    rows: &[Vec<usize>],
    label: &str,
) -> TokenResult<()> {
    let mut output = Vec::new();
    let scores =
        model.evaluate_activity_language_observed(rule, rows, |position, target, step| {
            if let Some(slot) = CALL.iter().position(|&i| i == position) {
                let logits = &step.logits;
                let best = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let margin = logits[target] - logits[5 - target];
                output.push((slot, target, best, margin));
            }
        })?;
    assert_eq!(output.len(), 3 * rows.len());
    assert_eq!(scores.tokens, 22 * rows.len());
    assert!(scores.loss.is_finite());
    for (i, (slot, target, best, margin)) in output.into_iter().enumerate() {
        let scene = i / 24;
        let bits = i / 3 % 8;
        assert_eq!(slot, i % 3);
        assert_eq!(target, rows[i / 3][CUE[slot]]);
        println!(
            "{label}\t{}\t{scene}\t{bits}\t{slot}\t{}\t{}\t{margin}",
            scores.loss, VOCAB[target], VOCAB[best]
        );
    }
    Ok(())
}

fn run(seed: u64, neurons: u64, dense: bool) -> TokenResult<()> {
    let mut model = TokenModel::from_size_with_width_scaled_head(
        ModelSize {
            neurons,
            layers: 4,
            degree: 16,
            steps: 4,
            context_length: 23,
            vocabulary_size: VOCAB.len() as u64,
        },
        seed,
        1e-4,
        0.003 * 64. / (neurons / 4) as f32,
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
    let arm = if dense { "Dense" } else { "Sparse" };
    let label = format!("{neurons}\t{seed}\t{arm}");
    let test = corpus(TEST, true);
    let mut train = corpus(TRAIN, dense);
    let mut rng = SplitMix64::new(95100);
    evaluate(&mut model, rule, &test, &format!("{label}\tstart"))?;
    let mut targets = 0;
    for epoch in 1..=16 {
        for k in (1..train.len()).rev() {
            train.swap(k, (rng.next_u64() % (k as u64 + 1)) as usize);
        }
        for batch in train.as_chunks::<4>().0 {
            let step = model.train_activity_language(rule, batch)?;
            assert!(step.loss.is_finite());
            targets += step.tokens;
        }
        if epoch == 4 {
            evaluate(
                &mut model,
                rule,
                &corpus(VALIDATION, true),
                &format!("{label}\tvalidation"),
            )?;
        }
    }
    assert_eq!(targets, 90112);
    evaluate(&mut model, rule, &test, &format!("{label}\ttest"))?;
    evaluate(
        &mut model,
        ActivityTrace { scale: 0., ..rule },
        &test,
        &format!("{label}\tno_write"),
    )
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [width, seed, arm] = args.as_slice() else {
        return Err("expected WIDTH SEED Sparse|Dense".into());
    };
    let dense = match arm.as_str() {
        "Sparse" => false,
        "Dense" => true,
        _ => return Err("expected Sparse or Dense".into()),
    };
    println!("neurons\tseed\tarm\tphase\tnll\tscene\tbits\tslot\ttarget\tprediction\tmargin");
    run(seed.parse()?, width.parse()?, dense)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn short_windows_and_budget_match_exactly() {
        let sparse = corpus(TRAIN, false);
        let dense = corpus(TRAIN, true);
        assert_eq!(sparse.len(), 256);
        assert_eq!(dense.len(), 256);
        assert_eq!(sparse.iter().collect::<BTreeSet<_>>().len(), 256);
        assert_eq!(dense.iter().collect::<BTreeSet<_>>().len(), 64);
        for size in 1..=12 {
            let counts = |rows: &[Vec<usize>]| {
                let mut hist = BTreeMap::new();
                for window in rows.iter().flat_map(|w| w.windows(size)) {
                    *hist.entry(window.to_vec()).or_insert(0) += 1;
                }
                hist
            };
            assert_eq!(counts(&sparse) == counts(&dense), size <= 11);
        }
        for (x, y) in sparse.iter().zip(&dense) {
            assert_eq!(x[20], x[9]);
            assert_eq!(x[20], y[20]);
            assert_eq!(&x[..14], &y[..14]);
        }
        for group in sparse.chunks_exact(4) {
            assert_eq!(
                group
                    .iter()
                    .map(|r| (r[14], r[17]))
                    .collect::<BTreeSet<_>>()
                    .len(),
                4
            );
        }
    }

    #[test]
    fn independent_casts_and_true_counterfactuals() {
        let mut casts = BTreeSet::new();
        for split in [TRAIN, VALIDATION, TEST] {
            let data = corpus(split, true);
            for group in data.chunks_exact(data.len() / 8) {
                let r = &group[0];
                assert!(casts.insert((r[1], r[5], r[8])));
                for bits in 0..8 {
                    let step = group.len() / 8;
                    for slot in 0..3 {
                        let left = &group[bits * step];
                        let right = &group[(bits ^ (1 << slot)) * step];
                        let diff: Vec<_> = (0..23).filter(|&i| left[i] != right[i]).collect();
                        assert_eq!(diff, [CUE[slot], CALL[slot]]);
                        assert_eq!(left[CUE[slot]], left[CALL[slot]]);
                    }
                }
            }
        }
        assert_eq!(casts.len(), 24);
    }
}
