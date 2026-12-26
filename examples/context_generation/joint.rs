//! H86 D. Variable projection with the exact same affine readout as H85.
//! Every fold starts with a new model. No evaluation story enters a fit.
use super::*;

#[path = "organization.rs"]
pub(crate) mod organization;

struct Trial {
    input: Vec<usize>,
    labels: [usize; LENGTH],
    weight: usize,
}

fn trials(training: &[Vec<usize>], omitted: (usize, usize)) -> Vec<Trial> {
    let fit = Fit::Reweighted(omitted.0, omitted.1);
    let mut result = Vec::new();
    for gap in [0, 16, 64] {
        let count = if gap == 0 { 1 } else { training.len() };
        for story in &training[..count] {
            for s in 0..SEASONS.len() {
                for a in 0..ANIMALS.len() {
                    let weight = fit.weight((s, a));
                    if weight == 0 {
                        continue;
                    }
                    let labels = target(s, a);
                    let mut input = beginning(s, a).to_vec();
                    input.extend_from_slice(&story[..gap]);
                    input.push(id("Jetzt"));
                    input.extend_from_slice(&labels[..LENGTH - 1]);
                    result.push(Trial {
                        input,
                        labels,
                        weight,
                    });
                }
            }
        }
    }
    result
}

struct Solution {
    head: Head,
    loss: f64,
    gradients: Vec<Vec<Vec<f32>>>,
}

fn solve(model: &mut TokenModel, trials: &[Trial]) -> TokenResult<Solution> {
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    let rule = fast(write_gate()?);
    for trial in trials {
        model.reset_state()?;
        model.clear_synaptic_trace();
        let mut stream = model.activity_stream(&[1.; 4], rule)?;
        let offset = trial.input.len() - LENGTH;
        for (i, &word) in trial.input.iter().enumerate() {
            present(&mut stream, word)?;
            if i >= offset {
                for _ in 0..trial.weight {
                    rows.push(stream.execution().outputs().to_vec());
                    labels.push(trial.labels[i - offset]);
                }
            }
        }
    }
    let head = Head::fit(&rows, &labels)?;
    let (loss, weighted) = head.fitted_loss_gradient(&rows, &labels)?;
    // Each copy contributed to the fitted means, scales and objective. Fold
    // the corresponding adjoints back onto its unique source tick.
    let mut adjoints = weighted.into_iter();
    let gradients = trials
        .iter()
        .map(|trial| {
            (0..LENGTH)
                .map(|_| {
                    let mut row = adjoints.next().unwrap();
                    for _ in 1..trial.weight {
                        for (sum, value) in row.iter_mut().zip(adjoints.next().unwrap()) {
                            *sum += value;
                        }
                    }
                    row
                })
                .collect()
        })
        .collect();
    assert!(adjoints.next().is_none());
    Ok(Solution {
        head,
        loss,
        gradients,
    })
}

pub(super) fn run(
    seed: u64,
    pair: usize,
    training: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    if pair >= SEASONS.len() * ANIMALS.len() {
        return Err("expected omitted pair index in 0..6".into());
    }
    let omitted = (pair / ANIMALS.len(), pair % ANIMALS.len());
    let prefix = format!("{seed}\t{}\t{}", SEASONS[omitted.0], ANIMALS[omitted.1]);
    let data = trials(training, omitted);
    let inputs: Vec<_> = data.iter().map(|r| r.input.clone()).collect();
    let mut model =
        TokenModel::from_size_with_learning_rates(size(128), seed, 1e-4, 1e-3)?.into_model();
    let rule = fast(write_gate()?);
    let drawn = with_replacement();
    println!(
        "seed\tomit_season\tomit_animal\tstep\tloss\tfiller\tstory\tseason\tanimal\tgenerated"
    );
    for step in 0..=3 {
        let solution = solve(&mut model, &data)?;
        if step == 0 || step == 3 {
            for (filler, texts) in [("Balanced", test), ("Drawn", drawn.as_slice())] {
                for (i, story) in texts.iter().enumerate() {
                    for (s, season) in SEASONS.iter().enumerate() {
                        for (a, animal) in ANIMALS.iter().enumerate() {
                            let mut stream =
                                prompt(&mut model, Arm::Fast, &beginning(s, a), story)?;
                            let words = generate(&mut stream, &solution.head)?
                                .map(|w| WORDS[w])
                                .join(" ");
                            println!(
                                "{prefix}\t{step}\t{}\t{filler}\t{i}\t{season}\t{animal}\t{words}",
                                solution.loss
                            );
                        }
                    }
                }
            }
        }
        if step < 3 {
            model.train_activity_batch(rule, &inputs, &solution.gradients)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folds_exclude_the_target_and_align_the_next_token_suffix() {
        let corpus = stories();
        for s in 0..SEASONS.len() {
            for a in 0..ANIMALS.len() {
                let rows = trials(&corpus[..48], (s, a));
                assert_eq!(rows.len(), 485);
                assert_eq!(rows.iter().map(|r| r.weight * LENGTH).sum::<usize>(), 8148);
                for r in rows {
                    assert_ne!(r.input[..8], beginning(s, a));
                    assert_eq!(r.input[r.input.len() - LENGTH], id("Jetzt"));
                    assert_eq!(
                        r.input[r.input.len() - LENGTH + 1..],
                        r.labels[..LENGTH - 1]
                    );
                }
            }
        }
    }
    #[test]
    fn reweighted_solution_agrees_with_the_original_head() -> TokenResult<()> {
        let mut m = graph(12201)?;
        let corpus = stories();
        let training = &corpus[..1];
        let head = train(
            &examples(&mut m, Arm::Fast, training)?,
            Fit::Reweighted(0, 0),
        )?;
        let data = trials(training, (0, 0));
        let solved = solve(&mut m, &data)?;
        let stream = prompt(&mut m, Arm::Fast, &beginning(0, 0), &corpus[48])?;
        let x = stream.execution().outputs();
        assert_eq!(head.scores(x), solved.head.scores(x));
        assert_eq!(solved.gradients.len(), data.len());
        assert!(solved.gradients.iter().all(|trial| trial.len() == LENGTH));
        Ok(())
    }
}
