use super::*;
use nerva::{
    framework::mechanism::{AssociationProjectionShape, PlanDocument, PortCotangent},
    training::{PlanFactories, PlanParameters},
};
use nerva_token::SplitMix64;
use std::collections::BTreeMap;

const EVENTS: usize = 2 * COPY_WIDTH + 1;

fn prepare(sequences: &[Vec<usize>], overwrite: bool) -> Vec<Vec<usize>> {
    if !overwrite {
        return sequences.to_vec();
    }
    let mut prepared = Vec::new();
    for queries in sequences.as_chunks::<COPY_WIDTH>().0 {
        for offset in 1..VALUES {
            for original in queries {
                let mut sequence = original.clone();
                let new_value = (sequence[1] + offset) % VALUES;
                if sequence[FIRST_TARGET] == sequence[0] {
                    sequence[FIRST_TARGET + 1] = new_value;
                }
                sequence.push(new_value);
                prepared.push(sequence);
            }
        }
    }
    prepared
}

fn events(sequence: &[usize], overwrite: bool) -> Vec<AssociationEvent> {
    let mut events = association_events(sequence);
    if overwrite {
        events.splice(
            EVENTS - 1..EVENTS - 1,
            [
                AssociationEvent::Key(one_hot(COPY_WIDTH, sequence[0] - VALUES)),
                AssociationEvent::Value(one_hot(VALUES, sequence[FIRST_TARGET + 2])),
            ],
        );
    }
    events
}

pub(super) fn run(
    train: &[Vec<usize>],
    validation: &[Vec<usize>],
    test: &[Vec<usize>],
    reverse: &[Vec<usize>],
    overwrite: bool,
) -> TokenResult<()> {
    let keys = NonZeroUsize::new(COPY_WIDTH).unwrap();
    let values = NonZeroUsize::new(VALUES).unwrap();
    let document = PlanDocument::V1(PlanSpec::Sequence(
        ["projection", "events", "memory"]
            .map(|slot| PlanSpec::Call(slot.into()))
            .into(),
    ));
    let optimizer = Sgd::new(0.3)?;
    let train = prepare(train, overwrite);
    let validation = prepare(validation, overwrite);
    let test = prepare(test, overwrite);
    let reverse = prepare(reverse, overwrite);
    let event_count = EVENTS + if overwrite { 2 } else { 0 };
    let header = "seed,key_width,parameters,state_scalars,split,mse,correct,tokens,paired_correct,paired_total,retention";
    let configurations: &[(usize, AssociativeWriteRule)] = if overwrite {
        println!(
            "{header},rule,overwritten_correct,overwritten_total,untouched_correct,untouched_total"
        );
        &[
            (4, AssociativeWriteRule::Additive),
            (4, AssociativeWriteRule::Delta),
        ]
    } else {
        println!("{header}");
        &[
            (1, AssociativeWriteRule::Delta),
            (2, AssociativeWriteRule::Delta),
            (4, AssociativeWriteRule::Delta),
        ]
    };
    for &(width, rule) in configurations {
        let rank = NonZeroUsize::new(width).unwrap();
        let mut factories = PlanFactories::<AssociationEventError>::default();
        factories.add_setup(move |registry| {
            AssociationEvents::new(rank, values).register(registry, "events".into())
        });
        factories.register_association_projection(
            "projection",
            AssociationProjectionShape {
                input: keys,
                output: rank,
            },
            AssociationProjectionShape {
                input: values,
                output: values,
            },
        )?;
        factories.register_associative_memory("memory", rank, values, rule)?;
        for seed in [11, 37, 91] {
            let mut rng = SplitMix64::new(seed);
            let mut parameters = PlanParameters::default();
            for (name, count) in [("key", width * COPY_WIDTH), ("value", VALUES * VALUES)] {
                for index in 0..count {
                    parameters.register(
                        "projection",
                        format!("{name}.{index}"),
                        rng.range(-0.5, 0.5),
                        -3.0..=3.0,
                    )?;
                }
            }
            parameters.register("memory", "retention", 0.9, 0.0..=1.0)?;
            for _ in 0..EPOCHS {
                for batch in train.chunks(BATCH) {
                    let generation = factories.materialize(&document, &parameters)?;
                    let plan = generation
                        .compile::<AssociationEvent, Vec<f32>>(ExecutionMode::Research, 3)?;
                    let mut session = plan.session()?;
                    let mut gradients = Vec::new();
                    for example in batch {
                        session.reset()?;
                        let (output, tape) =
                            session.record_sequence(events(example, overwrite), event_count)?;
                        let target = example[FIRST_TARGET + 1];
                        let derivative = output[event_count - 1]
                            .iter()
                            .enumerate()
                            .map(|(index, &prediction)| {
                                let error = prediction - f32::from(index == target);
                                2.0 * error / (VALUES * batch.len()) as f32
                            })
                            .collect::<Vec<_>>();
                        let mut seeds: Vec<_> = (0..event_count - 1).map(|_| None).collect();
                        seeds.push(Some(PortCotangent::new(derivative)));
                        gradients.extend(tape.backward(seeds, BTreeMap::new())?.steps);
                    }
                    parameters = optimizer.update_plan_parameters(&parameters, &gradients)?;
                }
            }
            let generation = factories.materialize(&document, &parameters)?;
            let plan = generation
                .compile::<AssociationEvent, Vec<f32>>(ExecutionMode::TokenInference, 3)?;
            let mut session = plan.session()?;
            let retention = parameters.value("memory", "retention").unwrap();
            let count = width * COPY_WIDTH + VALUES * VALUES + 1;
            let state = width * VALUES;
            for (split, sequences) in [
                ("validation", &validation),
                ("test", &test),
                ("test-reversed", &reverse),
            ] {
                let mut hits = Vec::with_capacity(sequences.len());
                let mut squared_error = 0.0;
                let mut overwritten_correct = 0;
                let mut overwritten_total = 0;
                for example in sequences {
                    session.reset()?;
                    let mut output = None;
                    for event in events(example, overwrite) {
                        output = Some(session.run(event)?);
                    }
                    let output = output.expect("query is always present");
                    let target = example[FIRST_TARGET + 1];
                    let predicted = (0..VALUES)
                        .max_by(|&a, &b| output[a].total_cmp(&output[b]))
                        .unwrap();
                    hits.push(predicted == target);
                    if overwrite && example[FIRST_TARGET] == example[0] {
                        overwritten_correct += usize::from(predicted == target);
                        overwritten_total += 1;
                    }
                    for (index, &prediction) in output.iter().enumerate() {
                        squared_error +=
                            (f64::from(prediction) - f64::from(index == target)).powi(2);
                    }
                }
                let (paired, total) = contrastive_pairs(sequences, &hits);
                let correct = hits.iter().filter(|&&hit| hit).count();
                let mse = squared_error / (VALUES * sequences.len()) as f64;
                let row = format!(
                    "{seed},{width},{count},{state},{split},{mse},{correct},{},{paired},{total},{retention}",
                    sequences.len(),
                );
                if overwrite {
                    let untouched_correct = correct - overwritten_correct;
                    let untouched_total = sequences.len() - overwritten_total;
                    println!(
                        "{row},{rule:?},{overwritten_correct},{overwritten_total},{untouched_correct},{untouched_total}"
                    );
                } else {
                    println!("{row}");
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
    fn overwrite_changes_only_the_target_of_the_written_key() {
        let examples = queries(&[vec![0, 1, 2, 0]], false);
        let prepared = prepare(&examples, true);
        assert_eq!(prepared.len(), (VALUES - 1) * examples.len());
        for (index, prepared) in prepared.iter().enumerate() {
            let original_index =
                index / ((VALUES - 1) * COPY_WIDTH) * COPY_WIDTH + index % COPY_WIDTH;
            let original = &examples[original_index];
            assert_eq!(original[..=FIRST_TARGET], prepared[..=FIRST_TARGET]);
            let changed = prepared[FIRST_TARGET] == prepared[0];
            assert_eq!(
                original[FIRST_TARGET + 1] != prepared[FIRST_TARGET + 1],
                changed
            );
            assert_ne!(original[1], prepared[FIRST_TARGET + 2]);
            let writes = events(prepared, true);
            assert!(matches!(&writes[EVENTS - 1], AssociationEvent::Key(key)
                if *key == one_hot(COPY_WIDTH, original[0] - VALUES)));
            assert!(matches!(&writes[EVENTS], AssociationEvent::Value(value)
                if *value == one_hot(VALUES, prepared[FIRST_TARGET + 2])));
            assert!(matches!(&writes[EVENTS + 1], AssociationEvent::Query(_)));
        }
    }
}
