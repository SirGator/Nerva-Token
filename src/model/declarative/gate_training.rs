use super::{DeclarativeReadout, TokenModel};
use crate::{MultiScaleReadout, SequenceReport, TokenResult, memory::mix_features};
use nerva::{
    framework::mechanism::{
        ExecutionMode, FusionError, GateBranches, Mechanism, PlanDocument, PlanSpec, PortCotangent,
        RmsGate, RmsGateInput,
    },
    training::{PlanFactories, PlanParameters, Sgd},
};
use std::{collections::BTreeMap, num::NonZeroUsize, ops::RangeInclusive};

const GATE: &str = "gate";

/// Bounds and optimizer for fitting a Token soft RMS gate on fixed features.
#[derive(Clone, Debug)]
pub struct RmsGateTraining {
    pub center_bounds: RangeInclusive<f32>,
    pub width_bounds: RangeInclusive<f32>,
    pub optimizer: Sgd,
    pub segment_size: NonZeroUsize,
}

impl TokenModel {
    /// Take one SGD step on the mean suffix cross-entropy of a soft RMS gate.
    /// The low branch is the backbone feature, and the high branch mixes it
    /// with the configured multiscale memory. The model and memory settings
    /// are frozen. The returned report describes the loss before the update.
    pub fn train_declarative_memory_gate(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        memory: &MultiScaleReadout,
        gate: RmsGate,
        training: &RmsGateTraining,
    ) -> TokenResult<(SequenceReport, RmsGate)> {
        if self.inference || self.quantized.is_some() {
            return Err(
                "gate training requires a training model with an unquantized readout".into(),
            );
        }
        let mut tokens = 0usize;
        for sequence in sequences {
            self.validate_prediction_suffix(sequence, first_supervised_prediction)?;
            tokens = tokens
                .checked_add(sequence.len() - 1 - first_supervised_prediction)
                .ok_or("gate training token count overflows")?;
        }
        if tokens == 0 {
            return Err("gate training requires at least one sequence".into());
        }
        if *training.center_bounds.start() < 0.0 || *training.width_bounds.start() <= 0.0 {
            return Err("gate bounds require a non-negative center and positive width".into());
        }

        let mut parameters = PlanParameters::default();
        parameters.register(
            GATE,
            "center",
            gate.center(),
            training.center_bounds.clone(),
        )?;
        parameters.register(GATE, "width", gate.width(), training.width_bounds.clone())?;
        let mut factories = PlanFactories::<FusionError>::default();
        factories.register_rms_gate(GATE)?;
        let document = PlanDocument::V1(PlanSpec::Call(GATE.into()));
        let generation = factories.materialize(&document, &parameters)?;
        let gate_plan = generation.compile::<RmsGateInput, Vec<f32>>(ExecutionMode::Research, 1)?;
        let mut loss = 0.0;
        let mut contributions = Vec::new();

        self.with_declarative_plan(DeclarativeReadout::Backbone, |model, backbone| {
            let storage = memory.build(model.width)?;
            for sequence in sequences {
                let mut session = backbone.session().map_err(|error| error.to_string())?;
                let mut state = storage.initial_state()?;
                let mut inputs = Vec::with_capacity(sequence.len() - 1);
                for &token in &sequence[..sequence.len() - 1] {
                    let features = session
                        .run(model.token_input(token)?)
                        .map_err(|error| error.to_string())?;
                    let (output, next) = storage.transition(&features, &state)?;
                    state = next;
                    let mut high = features.as_ref().clone();
                    mix_features(&mut high, &output, memory.mix, storage.retentions().len());
                    inputs.push(RmsGateInput {
                        signal: features.as_ref().clone(),
                        branches: GateBranches([features.as_ref().clone(), high]),
                    });
                }
                let (outputs, recorded) = gate_plan.session()?.record_checkpointed_sequence(
                    inputs,
                    sequence.len() - 1,
                    training.segment_size,
                )?;
                let mut seeds = Vec::with_capacity(outputs.len());
                seeds.resize_with(first_supervised_prediction, || None);
                for (features, &target) in outputs
                    .iter()
                    .zip(&sequence[1..])
                    .skip(first_supervised_prediction)
                {
                    let logits = model.readout_logits(features)?;
                    loss += crate::model::cross_entropy(&logits, target);
                    let mut delta = crate::model::softmax(&logits);
                    delta[target] -= 1.0;
                    let mut seed = model.head_feature_seed(&delta);
                    for value in &mut seed {
                        *value /= tokens as f32;
                    }
                    seeds.push(Some(PortCotangent::new(seed)));
                }
                contributions.extend(recorded.backward(seeds, BTreeMap::new())?.steps);
            }
            Ok(())
        })?;
        let updated = training
            .optimizer
            .update_plan_parameters(&parameters, &contributions)?;
        let gate = RmsGate::new(
            updated
                .value(GATE, "center")
                .ok_or("missing trained gate center")?,
            updated
                .value(GATE, "width")
                .ok_or("missing trained gate width")?,
        )?;
        Ok((
            SequenceReport {
                tokens,
                loss: loss / tokens as f32,
                spikes: 0,
            },
            gate,
        ))
    }
}
