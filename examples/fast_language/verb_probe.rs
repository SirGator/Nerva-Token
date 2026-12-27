//! Fit a separate eight-class readout on the H94 verb target.
#[allow(dead_code)]
#[path = "../key_value_recall/edge_readout.rs"]
mod readout;

use nerva_token::{ActivityTrace, TokenModel, TokenResult};

const VALUES: usize = 8;
pub(super) const VERB_POSITION: usize = 19;

pub(super) struct Predictions {
    pub features: usize,
    /// Pairs of actual token IDs in target, predicted order.
    pub cases: Vec<(usize, usize)>,
}

struct Responses {
    outputs: Vec<f32>,
    native: Vec<f32>,
}

fn collect(
    model: &mut TokenModel,
    rule: ActivityTrace,
    sequences: &[Vec<usize>],
    native_rows: &[usize],
    normalize_native: bool,
) -> TokenResult<Vec<Responses>> {
    sequences
        .iter()
        .map(|tokens| {
            model.reset_state()?;
            model.clear_synaptic_trace();
            let mut stream = model.activity_stream(&[1.; 4], rule)?;
            for &word in &tokens[..VERB_POSITION] {
                stream.tick(Some(word))?;
                for _ in 1..4 {
                    stream.tick(None)?;
                }
            }
            let outputs = stream.execution().outputs().to_vec();
            let native = if normalize_native {
                stream.observe()?.features
            } else {
                native_rows.iter().map(|&i| outputs[i]).collect()
            };
            Ok(Responses { outputs, native })
        })
        .collect()
}

pub(super) fn fit_and_predict(
    model: &mut TokenModel,
    rule: ActivityTrace,
    training: &[Vec<usize>],
    evaluation: &[Vec<usize>],
    normalize_native: bool,
) -> TokenResult<[Predictions; 2]> {
    let mut verbs: Vec<_> = training.iter().map(|seq| seq[VERB_POSITION]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    if verbs.len() != VALUES {
        return Err("training split must define eight verbs".into());
    }
    let labels: Vec<_> = training
        .iter()
        .map(|seq| verbs.binary_search(&seq[VERB_POSITION]).unwrap())
        .collect();
    let ids = model.execution().neuron_ids();
    let native: Vec<_> = model
        .readout_ids()
        .iter()
        .map(|id| ids.binary_search(id).unwrap())
        .collect();
    let responses = |rows: Vec<Responses>| -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        rows.into_iter()
            .map(|row| (row.native, row.outputs))
            .unzip()
    };
    let (native_train, training) =
        responses(collect(model, rule, training, &native, normalize_native)?);
    let (native_test, test) =
        responses(collect(model, rule, evaluation, &native, normalize_native)?);

    let fit = |train: &[Vec<f32>], test_features: &[Vec<f32>]| -> TokenResult<Predictions> {
        let head = readout::Head::fit(train, &labels)?;
        let cases = test_features
            .iter()
            .zip(evaluation)
            .map(|(row, sequence)| (sequence[VERB_POSITION], verbs[head.predict(row)]))
            .collect();
        Ok(Predictions {
            features: train[0].len(),
            cases,
        })
    };
    Ok([fit(&native_train, &native_test)?, fit(&training, &test)?])
}
