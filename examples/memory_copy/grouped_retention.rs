//! Delayed autoregressive recall with a controlled change to slow time constants.

use super::{
    COPY_WIDTH, TRAIN_ROWS, VALIDATION_ROWS, VOCABULARY, parameter_count, shuffled_copy_sequences,
};
use nerva::core::continuous::SlowState;
use nerva_token::{
    DeclarativeReadout, ModelSize, SequenceReport, SlowRetentionGroup, TokenModel, TokenResult,
};
use std::time::Instant;

const SEEDS: [u64; 3] = [7, 29, 71];
const DELAYS: [usize; 4] = [0, 16, 64, 256];
const UPDATES: usize = 20;
const INITIAL: SlowState = SlowState {
    retention: 0.995,
    input_gain: 0.1,
    coupling: 0.4,
};

#[derive(Default)]
pub(super) struct Score {
    pub(super) exact: usize,
    pub(super) first_correct: usize,
    pub(super) generated_correct: usize,
    pub(super) teacher_forced_correct: usize,
    pub(super) swapped_exact: usize,
    pub(super) first_loss: f64,
    pub(super) swap_margin: f64,
}

pub(super) fn score(
    model: &mut TokenModel,
    data: &[Vec<usize>],
    prompt_len: usize,
    readout: &DeclarativeReadout,
) -> TokenResult<Score> {
    score_with(
        model,
        data,
        prompt_len,
        |model, prompt| model.greedy_declarative(prompt, COPY_WIDTH, readout.clone()),
        |model, sequence| {
            model.evaluate_declarative_suffix(sequence, prompt_len - 1, readout.clone())
        },
    )
}

pub(super) fn score_with(
    model: &mut TokenModel,
    data: &[Vec<usize>],
    prompt_len: usize,
    mut generate: impl FnMut(&mut TokenModel, &[usize]) -> TokenResult<Vec<usize>>,
    mut evaluate: impl FnMut(&mut TokenModel, &[usize]) -> TokenResult<(SequenceReport, usize)>,
) -> TokenResult<Score> {
    let mut result = Score::default();
    for (index, sequence) in data.iter().enumerate() {
        let target = &sequence[prompt_len..];
        let donor = data
            .iter()
            .cycle()
            .skip(index + 1)
            .take(data.len() - 1)
            .find(|other| other[prompt_len] != target[0])
            .ok_or("each split needs a donor with a different first target")?;
        let mut swapped = sequence[..=prompt_len].to_vec();
        swapped[..target.len()].copy_from_slice(&donor[..target.len()]);
        let output = generate(model, &sequence[..prompt_len])?;
        let counterfactual = generate(model, &swapped[..prompt_len])?;
        result.exact += usize::from(output[prompt_len..] == *target);
        result.first_correct += usize::from(output[prompt_len] == target[0]);
        result.generated_correct += output[prompt_len..]
            .iter()
            .zip(target)
            .filter(|(predicted, expected)| predicted == expected)
            .count();
        result.swapped_exact += usize::from(counterfactual[prompt_len..] == donor[prompt_len..]);
        let (_, conditioned_correct) = evaluate(model, sequence)?;
        result.teacher_forced_correct += conditioned_correct;
        let (original, correct) = evaluate(model, &sequence[..=prompt_len])?;
        let (replaced, replaced_correct) = evaluate(model, &swapped)?;
        if original.tokens != 1 || replaced.tokens != 1 {
            return Err("a prefix contrast must score exactly one prediction".into());
        }
        if correct != usize::from(output[prompt_len] == target[0])
            || replaced_correct != usize::from(counterfactual[prompt_len] == target[0])
        {
            return Err("autoregressive continuation and suffix scoring disagree".into());
        }
        result.first_loss += f64::from(original.loss);
        result.swap_margin += f64::from(replaced.loss) - f64::from(original.loss);
    }
    Ok(result)
}

pub(super) fn run() -> TokenResult<()> {
    println!(
        "delay,seed,groups,updates,coefficients,state_floats,train_targets,train_seconds,split,examples,exact,first_correct,generated_correct,teacher_forced_correct,swapped_exact,first_loss,swap_margin,min_retention,max_retention"
    );
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, unseen) = data.split_at(TRAIN_ROWS);
        let (validation, test) = unseen.split_at(VALIDATION_ROWS);
        let prompt_len = COPY_WIDTH + delay + 1;
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 2,
            context_length: data[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        for seed in SEEDS {
            let mut baseline = TokenModel::from_size_with_seed(size, seed)?.into_model();
            baseline.use_backbone_slow_state(INITIAL)?;
            let start = baseline.training_checkpoint()?;
            for count in [1, 4] {
                let mut model = TokenModel::from_checkpoint(&start)?;
                let groups = SlowRetentionGroup::interleaved(
                    model.execution().neuron_ids(),
                    &vec![0.0; count],
                )?;
                model.use_slow_retention_groups(groups)?;
                let began = Instant::now();
                let mut train_targets = 0;
                for _ in 0..UPDATES {
                    train_targets += model
                        .train_batch_supervised_suffix(train, prompt_len - 1)?
                        .tokens;
                }
                let train_seconds = began.elapsed().as_secs_f64();
                if train_targets != UPDATES * TRAIN_ROWS * COPY_WIDTH {
                    return Err("a recall arm trained on an unexpected number of targets".into());
                }
                let retentions = model
                    .slow_retention_groups()
                    .iter()
                    .map(|group| INITIAL.retention + group.offset);
                let min = retentions.clone().fold(f32::INFINITY, f32::min);
                let max = retentions.fold(f32::NEG_INFINITY, f32::max);
                let coefficients = parameter_count(&model, count + 2);
                let state_floats = 2 * model.execution().neuron_ids().len();
                for (split, cases) in [("validation", validation), ("test", test)] {
                    let result =
                        score(&mut model, cases, prompt_len, &DeclarativeReadout::Backbone)?;
                    let cases = cases.len();
                    let (exact, first, swapped) =
                        (result.exact, result.first_correct, result.swapped_exact);
                    let generated = result.generated_correct;
                    let teacher_forced = result.teacher_forced_correct;
                    let loss = result.first_loss / cases as f64;
                    let margin = result.swap_margin / cases as f64;
                    println!(
                        "{delay},{seed},{count},{UPDATES},{coefficients},{state_floats},{train_targets},{train_seconds:.6},{split},{cases},{exact},{first},{generated},{teacher_forced},{swapped},{loss:.9},{margin:.9},{min:.9},{max:.9}",
                    );
                }
            }
        }
    }
    Ok(())
}
