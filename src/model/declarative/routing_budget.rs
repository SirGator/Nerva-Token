use super::TokenModel;
use crate::{RoutingBudgetReport, TokenResult};
use std::num::NonZeroUsize;
use std::time::Instant;

impl TokenModel {
    /// Set the incoming amplitude budget for subsequent training and exported inference.
    pub fn use_training_routing_budget(&mut self, budget: Option<NonZeroUsize>) -> TokenResult<()> {
        if self.inference || self.quantized.is_some() {
            return Err("training routing requires a trainable model".into());
        }
        self.config.routing.incoming_budget = budget;
        self.routing.incoming_budget = budget;
        self.execution.set_incoming_budget(budget);
        Ok(())
    }

    /// Time normal CPU inference and count amplitude aggregations in a separate replay.
    /// A missing budget uses the model's archived routing configuration.
    pub fn probe_routing_budget(
        &mut self,
        windows: &[Vec<usize>],
        budget: Option<NonZeroUsize>,
    ) -> TokenResult<RoutingBudgetReport> {
        if !self.inference
            || self.execution.continuous_params().is_none_or(|params| params.noise.is_some())
            || windows.is_empty()
        {
            return Err("routing diagnostics require a deterministic continuous inference model and windows".into());
        }
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return Err("routing replay diagnostics currently require the CPU backend".into());
        }
        for window in windows {
            self.validate_sequence(window)?;
        }
        let previous = self.execution.config().routing.incoming_budget;
        self.execution.set_incoming_budget(budget.or(previous));
        let result = (|| {
            self.evaluate(&windows[0])?;
            let start = Instant::now();
            let mut targets = 0;
            let mut loss = 0.0;
            for window in windows {
                let score = self.evaluate(window)?;
                loss += f64::from(score.loss) * score.tokens as f64;
                targets += score.tokens;
            }
            let elapsed = start.elapsed();
            let mut steps = 0_u64;
            let mut aggregated_edges = 0_u64;
            for window in windows {
                self.reset_state()?;
                for &token in &window[..window.len() - 1] {
                    let (model, execution) = self.sequence_parts();
                    let run = execution.run(&model.token_input(token)?)?;
                    steps += u64::from(run.steps);
                    for step in run.step_reports {
                        aggregated_edges += u64::try_from(step.aggregated_edges)?;
                    }
                }
            }
            Ok(RoutingBudgetReport {
                targets,
                loss: loss / targets as f64,
                elapsed,
                steps,
                aggregated_edges,
            })
        })();
        self.execution.set_incoming_budget(previous);
        result
    }
}

impl TokenModel {
    /// Build two fixed topologies with equal incoming limits from a trainable checkpoint.
    /// The first ranks by amplitude and the second by gate selection frequency.
    pub fn static_routing_candidates(
        &self,
        calibration: &[Vec<usize>],
        budget: NonZeroUsize,
    ) -> TokenResult<(Self, Self)> {
        use nerva::{runtime::iterative::StructuralPlan, training::ParameterBuffers};
        if self.inference || self.quantized.is_some() || calibration.is_empty()
            || self.execution.continuous_params().is_none_or(|params| params.noise.is_some())
        {
            return Err("static routing calibration requires a deterministic trainable model and windows".into());
        }
        for window in calibration {
            self.validate_sequence(window)?;
        }
        let checkpoint = self.training_checkpoint()?;
        let mut calibration_model = Self::from_checkpoint(&checkpoint)?;
        calibration_model.use_training_routing_budget(Some(budget))?;
        let mut selected = vec![0_u64; calibration_model.execution.edges().len()];
        for window in calibration {
            calibration_model.reset_state()?;
            for &token in &window[..window.len() - 1] {
                let (model, execution) = calibration_model.sequence_parts();
                let run = execution.run(&model.token_input(token)?)?;
                for step in run.step_reports {
                    for (count, gate) in selected.iter_mut().zip(step.gates) {
                        *count += u64::from(gate > 0.0);
                    }
                }
            }
        }
        let edges = self.execution.edges();
        let mut incoming = vec![Vec::new(); edges.rows()];
        for (index, (&target, &channel)) in edges.targets().iter().zip(edges.channels()).enumerate() {
            if channel.carries_amplitude() {
                incoming[target as usize].push(index);
            }
        }
        let build = |frequency: bool| -> TokenResult<Self> {
            let mut retained = vec![false; edges.len()];
            let amplitudes = edges.amplitudes();
            let ids = edges.synapse_ids();
            for row in &incoming {
                let mut enabled: Vec<_> = row.iter().copied().filter(|&edge| edges.enabled()[edge]).collect();
                enabled.sort_unstable_by(|&a, &b| {
                    let usage = if frequency { selected[b].cmp(&selected[a]) } else { std::cmp::Ordering::Equal };
                    usage.then_with(|| amplitudes[b].abs().total_cmp(&amplitudes[a].abs()))
                        .then_with(|| ids[a].cmp(&ids[b]))
                });
                for edge in enabled.into_iter().take(budget.get()) {
                    retained[edge] = true;
                }
            }
            let removed_synapses = ids.iter().enumerate()
                .filter(|&(edge, _)| edges.channels()[edge].carries_amplitude() && !retained[edge])
                .map(|(_, &id)| id).collect();
            let plan = StructuralPlan { removed_synapses, ..StructuralPlan::default() };
            let mut model = Self::from_checkpoint(&checkpoint)?;
            plan.apply(&mut model.execution)?;
            model.use_training_routing_budget(None)?;
            model.template = crate::model::RebuildTemplate::Complete(model.execution.network().clone());
            let parameters = ParameterBuffers::from_execution(
                model.execution.network(), model.execution.edges(), &model.routing,
            )?;
            model.graph_optimizer.align(&parameters);
            Ok(model)
        };
        Ok((build(false)?, build(true)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_routing_preserves_source_and_restores_both_pruned_topologies() -> TokenResult<()> {
        let size = crate::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        let original = model.execution().edges().len();
        let (amplitude, usage) = model.static_routing_candidates(&[vec![1, 2, 1, 3]], NonZeroUsize::MIN)?;
        assert_eq!(model.execution().edges().len(), original);
        for candidate in [amplitude, usage] {
            assert!(candidate.execution().edges().len() < original);
            assert_eq!(candidate.execution().config().routing.incoming_budget, None);
            for edge in candidate.execution().network().synapses() {
                let previous = model.execution().network().synapse(edge.id()).unwrap();
                assert_eq!(edge.weight(), previous.weight());
            }
            let restored = TokenModel::from_checkpoint(&candidate.training_checkpoint()?)?;
            assert_eq!(restored.execution().edges().synapse_ids(), candidate.execution().edges().synapse_ids());
        }
        Ok(())
    }

    #[test]
    fn training_budget_survives_optimizer_rebuild_and_checkpoint_restore() -> TokenResult<()> {
        let size = crate::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        model.use_training_routing_budget(Some(NonZeroUsize::MIN))?;
        let report = model.train_batch_supervised_suffix(&[vec![1, 2, 1, 3]], 0)?;
        assert_eq!(report.tokens, 3);
        assert_eq!(model.execution().config().routing.incoming_budget, Some(NonZeroUsize::MIN));
        let checkpoint = model.training_checkpoint()?;
        let mut restored = TokenModel::from_checkpoint(&checkpoint)?;
        assert_eq!(restored.execution().config().routing.incoming_budget, Some(NonZeroUsize::MIN));
        restored.enter_inference();
        assert!(restored.use_training_routing_budget(None).is_err());
        Ok(())
    }

    #[test]
    fn budget_reduces_actual_aggregations_and_restores_archived_routing() -> TokenResult<()> {
        let size = crate::ModelSize {
            neurons: 16, layers: 4, degree: 4, steps: 2, context_length: 6, vocabulary_size: 4,
        };
        let mut model = TokenModel::from_size_with_seed(size, 37)?.into_model();
        model.enter_inference();
        let windows = [vec![1, 2, 1, 3]];
        let baseline = model.probe_routing_budget(&windows, None)?;
        let limited = model.probe_routing_budget(&windows, Some(NonZeroUsize::MIN))?;
        let restored = model.probe_routing_budget(&windows, None)?;
        assert_eq!(baseline.steps, limited.steps);
        assert!(limited.aggregated_edges < baseline.aggregated_edges);
        assert_eq!(baseline.aggregated_edges, restored.aggregated_edges);
        assert_eq!(baseline.loss, restored.loss);
        Ok(())
    }
}
