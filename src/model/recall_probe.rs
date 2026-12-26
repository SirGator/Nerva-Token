//! Counterfactual reads of an addressed context from one common prefix.
//! Only the diagnostic forks are duplicated. The graph parameters stay frozen.

use super::{IterativeExecution, SequenceModel, SignalChannel, TokenModel};
use crate::{
    AddressedAssociativeReadout, AssociativeAddresses, SplitMix64, TokenResult,
    memory::{associative_input, mix_associative_features},
};
use nerva::{
    framework::mechanism::{
        AssociativeState, GatedAssociativeInput, GatedAssociativeMemory, Mechanism,
    },
    runtime::iterative::ContinuousExecutionTemplate,
};
use std::ops::Range;

/// The full run and its matched interventions. Reset clears all graph activity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecallCondition {
    Full,
    Reset,
    ClearMatrix,
    ClearBoth,
    ResetNoInhibition,
    ResetExcitatoryControl,
    ReadOnly,
    ResetReadOnly,
    Hold,
    ResetHold,
    DecayOnly,
    ResetDecayOnly,
    UnitRetention,
    ResetUnitRetention,
}

/// Predictions in the order of the requested query tokens, before scoring.
pub struct RecallScores {
    pub condition: RecallCondition,
    pub logits: Vec<Vec<f32>>,
}

impl RecallScores {
    /// Score a target after the probe has generated all query predictions.
    pub fn score(&self, index: usize, target: usize) -> TokenResult<(usize, f32)> {
        let logits = self.logits.get(index).ok_or("missing query")?;
        if target >= logits.len() || logits.iter().any(|v| !v.is_finite()) {
            return Err("invalid query logits or target".into());
        }
        Ok((
            crate::generation::argmax(logits),
            super::cross_entropy(logits, target),
        ))
    }
}

/// CPU diagnostic for a deterministic continuous model with linear addresses.
/// Each query starts independently at the same prefix boundary.
pub struct RecallProbe<'a> {
    model: SequenceModel<'a>,
    readout: &'a AddressedAssociativeReadout,
    intact: ContinuousExecutionTemplate,
    no_inhibition: ContinuousExecutionTemplate,
    excitatory_control: ContinuousExecutionTemplate,
    memory: GatedAssociativeMemory,
    unit_retention: GatedAssociativeMemory,
    removed: usize,
}

fn silence(
    template: &ContinuousExecutionTemplate,
    ids: &[nerva::core::SynapseId],
) -> TokenResult<ContinuousExecutionTemplate> {
    let mut lane = template.spawn(0)?;
    let network = lane.network_mut();
    for &id in ids {
        network
            .synapse_mut(id)
            .ok_or("missing intervention edge")?
            .set_enabled(false);
    }
    lane.refresh_edges()?;
    Ok(lane.continuous_template()?)
}

impl<'a> RecallProbe<'a> {
    pub fn new(
        model: &'a mut TokenModel,
        readout: &'a AddressedAssociativeReadout,
    ) -> TokenResult<Self> {
        if model
            .execution
            .continuous_params()
            .is_none_or(|p| p.noise.is_some())
        {
            return Err("recall interventions require deterministic continuous dynamics".into());
        }
        if !matches!(readout.addresses, AssociativeAddresses::Linear { .. }) {
            return Err("the probe requires a linear address projection".into());
        }
        let width = model.config.readout_width;
        if let Some(gate) = &readout.gate {
            gate.validate(width)?;
        }
        let build = |options: crate::AssociativeReadout| {
            options
                .build_with_addresses(width, &readout.addresses)
                .map(GatedAssociativeMemory)
        };
        let memory = build(readout.options)?;
        let unit_retention = build(crate::AssociativeReadout {
            retention: 1.0,
            ..readout.options
        })?;

        let (model, execution) = model.sequence_parts();
        let intact = execution.continuous_template()?;
        let edges = execution.edges();
        let enabled = |channel| {
            (0..edges.len())
                .filter(|&i| edges.enabled()[i] && edges.channels()[i] == channel)
                .map(|i| edges.synapse_ids()[i])
                .collect::<Vec<_>>()
        };
        let inhibitory = enabled(SignalChannel::Inhibitory);
        let mut excitatory = enabled(SignalChannel::Excitatory);
        if inhibitory.is_empty() || inhibitory.len() > excitatory.len() {
            return Err("a matched nonempty excitatory control is required".into());
        }
        let mut rng = SplitMix64::new(7001);
        for i in (1..excitatory.len()).rev() {
            excitatory.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let removed = inhibitory.len();
        Ok(Self {
            model,
            readout,
            no_inhibition: silence(&intact, &inhibitory)?,
            excitatory_control: silence(&intact, &excitatory[..removed])?,
            intact,
            memory,
            unit_retention,
            removed,
        })
    }

    /// Number of edges silenced in either query intervention.
    pub fn removed_edges(&self) -> usize {
        self.removed
    }

    fn features(&self, lane: &mut IterativeExecution, token: usize) -> TokenResult<Vec<f32>> {
        lane.run_inference(&self.model.token_input(token)?)?;
        let raw = self.model.gather_readout(std::iter::once(lane.outputs()));
        self.model.normalize_readout_rows(&raw)
    }

    fn input(
        &self,
        features: &[f32],
        previous: Option<&[f32]>,
    ) -> TokenResult<GatedAssociativeInput> {
        let mut projection = associative_input(features, &self.readout.addresses, true)?;
        if let Some(previous) = previous {
            let AssociativeAddresses::Linear { key, .. } = &self.readout.addresses else {
                unreachable!("validated projection")
            };
            projection.replace_write_key(key, previous)?;
        }
        projection.input.strength = self
            .readout
            .gate
            .as_ref()
            .map(|gate| gate.strength(features));
        Ok(projection.input)
    }

    /// Only the specified half-open filler range is modified by Hold, DecayOnly
    /// and UnitRetention. The marker after the filler is always processed.
    pub fn evaluate(
        &self,
        prefix: &[usize],
        previous_key: &[bool],
        filler: Range<usize>,
        queries: &[usize],
    ) -> TokenResult<Vec<RecallScores>> {
        if prefix.is_empty()
            || queries.is_empty()
            || previous_key.len() != prefix.len()
            || previous_key[0]
            || filler.start > filler.end
            || filler.end > prefix.len()
        {
            return Err("invalid prefix, key selection, filler interval or query list".into());
        }
        let mut lane = self.intact.spawn(0)?;
        let empty = self.memory.initial_state()?;
        let mut full = empty.clone();
        let mut hold = empty.clone();
        let mut decay = empty.clone();
        let mut unit = empty.clone();
        let mut previous = Vec::new();
        for (index, &token) in prefix.iter().enumerate() {
            let features = self.features(&mut lane, token)?;
            let mut input = self.input(&features, previous_key[index].then_some(&previous))?;
            previous = features;
            full = self.memory.advance_without_read(&input, &full)?;
            if index < filler.start {
                hold = full.clone();
                decay = full.clone();
                unit = full.clone();
            } else if filler.contains(&index) {
                unit = self.unit_retention.advance_without_read(&input, &unit)?;
                // Zero key eliminates the update's outer product but leaves
                // the interpolation between identity and retention untouched.
                input
                    .association
                    .write
                    .as_mut()
                    .expect("projected write")
                    .key
                    .fill(0.0);
                decay = self.memory.advance_without_read(&input, &decay)?;
            } else {
                hold = self.memory.advance_without_read(&input, &hold)?;
                decay = self.memory.advance_without_read(&input, &decay)?;
                unit = self.memory.advance_without_read(&input, &unit)?;
            }
        }
        let boundary = lane.continuous_replay_point()?;
        let mut scores = std::collections::BTreeMap::new();
        for &query in queries {
            let mut record = |condition,
                              features: &[f32],
                              state: &AssociativeState,
                              read_only|
             -> TokenResult<()> {
                let mut input = self.input(features, None)?;
                if read_only {
                    input.association.write = None;
                    input.strength = None;
                }
                let (context, _) = self.memory.transition(&input, state)?;
                let mut mixed = features.to_vec();
                mix_associative_features(&mut mixed, &context, self.readout.options.mix);
                let logits = self.model.readout_logits(&mixed)?;
                scores
                    .entry(condition)
                    .or_insert_with(Vec::new)
                    .push(logits);
                Ok(())
            };
            use RecallCondition::*;
            let active = self.features(&mut self.intact.spawn_from_replay(&boundary)?, query)?;
            let reset = self.features(&mut self.intact.spawn(0)?, query)?;
            for (normal, cleared, state) in [
                (Full, Reset, &full),
                (ClearMatrix, ClearBoth, &empty),
                (Hold, ResetHold, &hold),
                (DecayOnly, ResetDecayOnly, &decay),
                (UnitRetention, ResetUnitRetention, &unit),
            ] {
                record(normal, &active, state, false)?;
                record(cleared, &reset, state, false)?;
            }
            record(ReadOnly, &active, &full, true)?;
            record(ResetReadOnly, &reset, &full, true)?;
            let disinhibited = self.features(&mut self.no_inhibition.spawn(0)?, query)?;
            let control = self.features(&mut self.excitatory_control.spawn(0)?, query)?;
            record(ResetNoInhibition, &disinhibited, &full, false)?;
            record(ResetExcitatoryControl, &control, &full, false)?;
        }
        Ok(scores
            .into_iter()
            .map(|(condition, logits)| RecallScores { condition, logits })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AssociativeReadout, AssociativeWriteGate, AssociativeWriteRule, ModelSize};
    use nerva::framework::mechanism::{AssociationProjectionShape, LinearAssociationProjection};
    use std::num::NonZeroUsize;

    fn setup() -> TokenResult<(TokenModel, AddressedAssociativeReadout)> {
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: 16,
            vocabulary_size: 12,
        };
        let model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        let width = NonZeroUsize::new(model.config.readout_width).unwrap();
        let shape = AssociationProjectionShape {
            input: width,
            output: width,
        };
        let projection = |shift| {
            LinearAssociationProjection::new(
                shape,
                (0..width.get().pow(2))
                    .map(|index| {
                        f32::from(
                            (index / width.get() + shift) % width.get() == index % width.get(),
                        )
                    })
                    .collect(),
            )
        };
        let readout = AddressedAssociativeReadout {
            options: AssociativeReadout {
                retention: 0.8,
                mix: 0.6,
                write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            addresses: AssociativeAddresses::Linear {
                key: projection(0_usize)?,
                query: Some(projection(1_usize)?),
            },
            gate: Some(AssociativeWriteGate {
                weights: vec![0.2; width.get()],
                bias: -0.5,
            }),
        };
        Ok((model, readout))
    }

    #[test]
    fn full_query_matches_session_and_zero_delay_controls() -> TokenResult<()> {
        use RecallCondition::*;
        let (mut model, readout) = setup()?;
        let prefix = [3, 0, 4, 1, 7];
        let prior = [false, true, false, true, false];
        let probe = RecallProbe::new(&mut model, &readout)?;
        assert!(probe.removed_edges() > 0);
        let scores = probe.evaluate(&prefix, &prior, 4..4, &[8, 9, 8])?;
        let row = |condition| {
            &scores
                .iter()
                .find(|r| r.condition == condition)
                .unwrap()
                .logits
        };
        assert_eq!(scores.len(), 14);
        for result in &scores {
            assert_eq!(result.logits[0], result.logits[2]);
        }
        for control in [Hold, DecayOnly, UnitRetention] {
            assert_eq!(row(Full), row(control));
        }
        for control in [ResetHold, ResetDecayOnly, ResetUnitRetention] {
            assert_eq!(row(Reset), row(control));
        }
        assert_ne!(row(Reset), row(ClearBoth));
        assert_ne!(row(Full), row(ClearMatrix));
        let mut select = prior.to_vec();
        select.push(false);
        for (index, query) in [8, 9].into_iter().enumerate() {
            let mut session = model.addressed_associative_memory_session(readout.clone())?;
            let mut sequence = prefix.to_vec();
            sequence.extend([query, 1]);
            let (report, _) = session.score_suffix_with_previous_write_features(
                &sequence,
                prefix.len(),
                &select,
            )?;
            assert_eq!(
                report.loss,
                super::super::cross_entropy(&row(Full)[index], 1)
            );
            session.reset()?;
            assert_eq!(session.forward(query)?.logits, row(ClearBoth)[index]);
        }
        Ok(())
    }

    #[test]
    fn reset_keeps_only_matrix_and_hold_matches_an_omitted_write() -> TokenResult<()> {
        use RecallCondition::*;
        let (mut model, readout) = setup()?;
        let prefix = [3, 0, 4, 1, 7];
        let probe = RecallProbe::new(&mut model, &readout)?;
        let scores = probe.evaluate(&prefix, &[false; 5], 2..3, &[8])?;
        let row = |condition| {
            &scores
                .iter()
                .find(|r| r.condition == condition)
                .unwrap()
                .logits[0]
        };
        let mut session = model.addressed_associative_memory_session(readout.clone())?;
        for token in prefix {
            session.forward(token)?;
        }
        session.reset_backbone()?;
        assert_eq!(session.forward(8)?.logits, *row(Reset));
        let mut mask = [true; 12];
        mask[4] = false;
        let mut masked = model.masked_associative_memory_session(readout, &mask)?;
        for token in prefix {
            masked.forward(token)?;
        }
        assert_eq!(masked.forward(8)?.logits, *row(Hold));
        assert_ne!(row(DecayOnly), row(Hold));
        assert_ne!(row(Full), row(UnitRetention));
        Ok(())
    }
}
