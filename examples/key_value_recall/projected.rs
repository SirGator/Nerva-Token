use super::*;
use nerva::{
    framework::mechanism::{AssociationProjectionShape, PlanDocument, PortCotangent},
    training::{PlanFactories, PlanParameters},
};
use nerva_token::SplitMix64;
use std::collections::BTreeMap;

const EVENTS: usize = 2 * COPY_WIDTH + 1;

pub(super) fn run(
    train: &[Vec<usize>],
    validation: &[Vec<usize>],
    test: &[Vec<usize>],
    reverse: &[Vec<usize>],
) -> TokenResult<()> {
    let keys = NonZeroUsize::new(COPY_WIDTH).unwrap();
    let values = NonZeroUsize::new(VALUES).unwrap();
    let document = PlanDocument::V1(PlanSpec::Sequence(
        ["projection", "events", "memory"]
            .map(|slot| PlanSpec::Call(slot.into()))
            .into(),
    ));
    let optimizer = Sgd::new(0.3)?;
    println!(
        "seed,key_width,parameters,state_scalars,split,mse,correct,tokens,paired_correct,paired_total,retention"
    );
    for width in [1, 2, 4] {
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
        factories.register_associative_memory(
            "memory",
            rank,
            values,
            AssociativeWriteRule::Delta,
        )?;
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
                            session.record_sequence(association_events(example), EVENTS)?;
                        let target = example[FIRST_TARGET + 1];
                        let derivative = output[EVENTS - 1]
                            .iter()
                            .enumerate()
                            .map(|(index, &prediction)| {
                                let error = prediction - f32::from(index == target);
                                2.0 * error / (VALUES * batch.len()) as f32
                            })
                            .collect::<Vec<_>>();
                        let mut seeds: Vec<_> = (0..EVENTS - 1).map(|_| None).collect();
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
                ("validation", validation),
                ("test", test),
                ("test-reversed", reverse),
            ] {
                let mut hits = Vec::with_capacity(sequences.len());
                let mut squared_error = 0.0;
                for example in sequences {
                    session.reset()?;
                    let mut output = None;
                    for event in association_events(example) {
                        output = Some(session.run(event)?);
                    }
                    let output = output.expect("query is always present");
                    let target = example[FIRST_TARGET + 1];
                    let predicted = (0..VALUES)
                        .max_by(|&a, &b| output[a].total_cmp(&output[b]))
                        .unwrap();
                    hits.push(predicted == target);
                    for (index, &prediction) in output.iter().enumerate() {
                        squared_error +=
                            (f64::from(prediction) - f64::from(index == target)).powi(2);
                    }
                }
                let (paired, total) = contrastive_pairs(sequences, &hits);
                let correct = hits.iter().filter(|&&hit| hit).count();
                let mse = squared_error / (VALUES * sequences.len()) as f64;
                println!(
                    "{seed},{width},{count},{state},{split},{mse},{correct},{},{paired},{total},{retention}",
                    sequences.len()
                );
            }
        }
    }
    Ok(())
}
