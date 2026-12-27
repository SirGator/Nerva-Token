//! Reuse the current topology for direct batches with no structural edit.
use super::*;

impl TokenModel {
    pub(super) fn commit_direct_batch(
        &mut self,
        batch: &Batch,
        params: &ParameterBuffers,
        rate: f32,
        plastic: &[bool],
    ) -> TokenResult<()> {
        let edges = self.execution.edges();
        let mut fixed = vec![0f32; edges.rows()];
        let mut adjustable = vec![0f32; edges.rows()];
        let mut magnitudes = Vec::with_capacity(edges.len());
        // Accumulate in stable edge order, exactly as in clamp_incoming_weights
        // after ParameterBuffers::write_back_plastic on a rebuilt graph.
        for (i, &weight) in params.weights().iter().enumerate() {
            let row = edges.targets()[i] as usize;
            let value = if plastic[i] {
                let w = weight.clamp(self.config.min_weight, self.config.max_weight);
                adjustable[row] += w;
                w
            } else {
                if edges.enabled()[i] && edges.channels()[i].carries_amplitude() {
                    fixed[row] += weight;
                }
                weight
            };
            magnitudes.push(Weight::new(value)?);
        }
        for (i, magnitude) in magnitudes.iter_mut().enumerate() {
            if plastic[i] {
                let target = edges.targets()[i] as usize;
                let available = (self.weight_budget - fixed[target]).max(0.);
                if adjustable[target] > available {
                    *magnitude = Weight::new(magnitude.get() * available / adjustable[target])?;
                }
            }
        }
        let cells = self.updated_continuous_params(
            self.execution
                .continuous_params()
                .ok_or("missing continuous parameters")?,
            batch,
            rate,
        )?;
        let clip = self.config.gradient_clip;
        let biases = updated_offsets(
            self.execution.continuous_bias_offsets(),
            edges.neuron_ids(),
            &batch.bias_rows,
            rate,
            clip,
        );
        let memories = updated_offsets(
            self.execution.continuous_memory_offsets(),
            edges.neuron_ids(),
            &batch.memory_rows,
            rate,
            clip,
        );
        self.execution.commit_continuous_batch(
            params.synapse_ids(),
            &magnitudes,
            cells,
            biases,
            memories,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_steps_match_graph_rebuild_with_fixed_and_disabled_edges() -> TokenResult<()> {
        for local in [false, true] {
            let make = || -> TokenResult<TokenModel> {
                let (mut graph, inputs, outputs) = NeuralTokenModel::seed_graph(64, 8, 8, 90)?;
                for (i, s) in graph.synapses_mut().enumerate() {
                    if i % 17 == 0 {
                        s.set_plastic(false);
                    }
                    if i % 23 == 0 {
                        s.set_enabled(false);
                    }
                }
                let mut m = NeuralTokenModel::from_network(
                    graph,
                    inputs,
                    outputs,
                    NeuralTokenConfig {
                        learning_rate: 0.1,
                        ..Default::default()
                    },
                )?;
                if local {
                    m.enable_trainable_cell_biases()?;
                    m.set_trainable_cell_memory(|id| 0.2 + (id.get() % 3) as f32 * 0.08)?;
                }
                Ok(m.inner)
            };
            let mut fast = make()?;
            let mut rebuilt = make()?;
            let plan = StructuralPlan::default();
            let mut random = SplitMix64::new(14507);
            for step in 0..12 {
                let mut batch = Batch::new(fast.execution.edges().len(), 0, 64);
                for g in batch.graph.edge_weights_mut() {
                    *g = if step == 0 {
                        -1.0
                    } else {
                        random.range(-1., 1.)
                    };
                }
                for v in batch.memory_rows.iter_mut().chain(&mut batch.bias_rows) {
                    *v = random.range(-1., 1.);
                }
                batch.memory = random.range(-1., 1.);
                batch.bias = random.range(-1., 1.);
                let plastic = fast.prepare_optimizer_batch(&mut batch, 4, false)?;
                let factor = [1., 0.5, 0.2][step / 4];
                fast.apply(&batch, &plan, factor, false, &plastic, 0.)?;
                // Zero routing gradients preserve every scalar and force the
                // general graph path, including the original projection.
                rebuilt.apply(&batch, &plan, factor, true, &plastic, 0.)?;
                assert_eq!(fast.execution.network(), rebuilt.execution.network());
                assert_eq!(fast.execution.edges(), rebuilt.execution.edges());
                assert_eq!(fast.execution.state(), rebuilt.execution.state());
                assert_eq!(fast.routing, rebuilt.routing);
                assert_eq!(
                    fast.execution.continuous_params(),
                    rebuilt.execution.continuous_params()
                );
                assert_eq!(
                    fast.execution.continuous_bias_offsets(),
                    rebuilt.execution.continuous_bias_offsets()
                );
                assert_eq!(
                    fast.execution.continuous_memory_offsets(),
                    rebuilt.execution.continuous_memory_offsets()
                );
                assert_eq!(fast.graph_optimizer, rebuilt.graph_optimizer);
            }
            let weights = fast.execution.edges().amplitudes().to_vec();
            let optimizer = fast.graph_optimizer.clone();
            let mut fail = Batch::new(weights.len(), 0, 64);
            fail.memory = f32::NAN;
            let mask = fast.prepare_optimizer_batch(&mut fail, 1, false)?;
            assert!(fast.apply(&fail, &plan, 1., false, &mask, 0.).is_err());
            assert_eq!(weights, fast.execution.edges().amplitudes());
            assert_eq!(optimizer, fast.graph_optimizer);
        }
        Ok(())
    }
}
