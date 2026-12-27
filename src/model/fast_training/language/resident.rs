//! Sparse direct batches using the shared CUDA activity recorder. The objective,
//! phase scheduler, parameter bounds and optimizer are the normal language path.
use super::*;
use nerva::compute::cuda::CudaActivityInput;
use nerva::learning::ActivityReleaseConfig;

impl NeuralTokenModel {
    /// Train equal-length independent sequences with resident CUDA trajectories.
    /// This explicit batch operation leaves the inference backend unchanged.
    /// Fixed topology only. State transitions, releases, trace replay and
    /// derivatives run on the GPU. Softmax and optimizer steps run on the CPU.
    pub fn train_activity_language_cuda_batch(
        &mut self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
    ) -> TokenResult<SequenceReport> {
        self.inner
            .train_activity_language_impl(
                rule,
                sequences,
                None,
                None,
                LanguageUpdate {
                    device: Some(device),
                    ..LanguageUpdate::default()
                },
            )
            .map(|(report, _)| report)
    }
}

impl TokenModel {
    pub(super) fn accumulate_cuda_batch(
        &mut self,
        device: &CudaCompute,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        batch: &mut Batch,
        report: &mut SequenceReport,
    ) -> TokenResult<()> {
        // validate_language_sequences already checked every token and length.
        let periods = sequences[0].len() - 1;
        if !self.is_direct() || sequences.iter().any(|seq| seq.len() != periods + 1) {
            return Err("resident CUDA needs direct ports and equal sequence lengths".into());
        }
        let drives: Vec<_> = sequences
            .iter()
            .flat_map(|seq| &seq[..periods])
            .map(|&token| Some(self.input_ids[token]))
            .collect();
        let recording = device.record_activity(
            &self.execution,
            CudaActivityInput {
                periods,
                ticks_per_period: K,
                drives: &drives,
                amplitude: self.embedding_scale,
                observe: &self.readout_ids,
                release: ActivityReleaseConfig::new(
                    rule.peak_retention,
                    rule.threshold,
                    rule.release_fraction,
                    rule.delayed,
                )?,
                gate: rule.gate,
                write_scale: rule.scale,
            },
        )?;
        let rows = self.execution.edges().rows();
        let vocab = self.vocab_size;
        let readout = self.sequence_parts().0;
        let mut seeds = Vec::with_capacity(recording.observations().len());
        for (features, &target) in recording
            .observations()
            .chunks_exact(vocab)
            .zip(sequences.iter().flat_map(|seq| &seq[1..]))
        {
            let logits = readout.readout_logits(features)?;
            let delta = readout.accumulate_weighted_head_bias_gradient(
                batch,
                report,
                &logits,
                target,
                (K, 0, rows),
                1.,
            );
            seeds.extend(readout.backward_readout_rows(&[], delta)?);
        }
        let result = recording.backward(&seeds)?;
        batch
            .graph
            .edge_weights_mut()
            .copy_from_slice(&result.weights);
        if self.execution.continuous_memory_offsets().is_empty() {
            batch.memory = result.memories.iter().sum();
        } else {
            batch.memory_rows = result.memories;
        }
        batch.bias = result.biases.iter().sum();
        if !self.execution.continuous_bias_offsets().is_empty() {
            batch.bias_rows = result.biases;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Fixed inputs and deterministic controls. Compare resulting model state,
    // including the optimizer that would be used when resuming the checkpoint.
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn resident_cuda_direct_updates_match_cpu_and_preserve_host_invariants() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        let mut worst = 0f32;
        for individual in [false, true] {
            let mut cpu = NeuralTokenModel::from_size(1024, 135, 16, NeuralTokenConfig::default())?;
            if individual {
                cpu.enable_trainable_cell_biases()?;
                cpu.set_trainable_cell_memory(|id| if id.get() % 2 == 0 { 0.24 } else { 0.36 })?;
            }
            let mut gpu = NeuralTokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
            let ports = (cpu.input_ids().to_vec(), cpu.output_ids().to_vec());
            for bad in [
                vec![],
                vec![vec![0, 1], vec![2, 3, 4]],
                vec![vec![0, 135]],
                vec![vec![0]],
            ] {
                assert!(
                    gpu.train_activity_language_cuda_batch(&device, rule, &bad)
                        .is_err()
                );
                assert_eq!(gpu.inner.graph_optimizer.steps(), 0);
            }
            for round in 0..5 {
                let seq: Vec<_> = (0..4)
                    .map(|row| {
                        (0..23)
                            .map(|i| (round * 13 + row * 23 + i * 11) % 135)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let a = cpu.train_activity_language(rule, &seq)?;
                let b = gpu.train_activity_language_cuda_batch(&device, rule, &seq)?;
                assert_eq!(a.tokens, 88);
                assert_eq!((a.tokens, a.spikes), (b.tokens, b.spikes));
                let collect = |model: &mut NeuralTokenModel, loss: f32| -> TokenResult<Vec<f32>> {
                    let lane = model.execution();
                    let p = lane.continuous_params().unwrap();
                    let mut values = vec![loss, p.bias, p.memory];
                    values.extend(lane.edges().amplitudes());
                    values.extend(lane.continuous_bias_offsets().values());
                    values.extend(lane.continuous_memory_offsets().values());
                    values.extend(model.inner.graph_optimizer.first_moments());
                    values.extend(model.inner.graph_optimizer.second_moments());
                    model.evaluate_activity_language_observed(rule, &seq[..1], |_, _, step| {
                        values.extend(&step.logits)
                    })?;
                    Ok(values)
                };
                let (left, right) = (collect(&mut cpu, a.loss)?, collect(&mut gpu, b.loss)?);
                assert_eq!(left.len(), right.len());
                for (i, (x, y)) in left.into_iter().zip(right).enumerate() {
                    let delta = (x - y).abs();
                    assert!(
                        delta <= 2e-5,
                        "individual={individual} round={round} index={i} delta={delta}"
                    );
                    worst = worst.max(delta);
                }
                assert_eq!(gpu.inner.host_optimizer.steps(), 0);
                assert_eq!(gpu.inner.host_parameters(), 0);
                assert_eq!(gpu.input_ids(), ports.0);
                assert_eq!(gpu.output_ids(), ports.1);
                assert_eq!(
                    gpu.inner.graph_optimizer.steps(),
                    cpu.inner.graph_optimizer.steps()
                );
                assert!(gpu.inner.cuda.is_none());
            }
        }
        println!("Maximum CPU/resident CUDA difference {worst:.9}");
        Ok(())
    }
}
