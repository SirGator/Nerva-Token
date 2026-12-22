use super::TokenModel;
use crate::{RoutingBudgetReport, TokenResult};
use std::num::NonZeroUsize;
use std::time::Instant;

impl TokenModel {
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

#[cfg(test)]
mod tests {
    use super::*;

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
