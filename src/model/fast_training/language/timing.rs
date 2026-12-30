//! Timing belongs to the external stimulus. No extra input neuron, class,
//! loss, state reset, or copy of an earlier stimulus represents silence.
use super::*;

/// A row of `gaps` gives the number of unforced ticks after each drive
/// period and **before** its observation. Empty timing keeps the ordinary
/// optimized fixed-period representation on both backends.
#[derive(Clone, Copy, Default)]
pub(super) struct Timing<'a> {
    pub padding: usize,
    onset: usize,
    pub gaps: Option<&'a [Vec<usize>]>,
}

impl<'a> Timing<'a> {
    pub fn regular(padding: usize) -> Self {
        Self {
            padding,
            onset: 0,
            gaps: None,
        }
    }

    pub(super) fn paused(
        sequences: &[Vec<usize>],
        StimulusTiming { onset, gaps }: StimulusTiming<'a>,
        period: usize,
    ) -> TokenResult<Self> {
        if gaps.len() != sequences.len() {
            return Err("expected one pause schedule per input sequence".into());
        }
        let mut active = onset != 0;
        for (row, seq) in gaps.iter().zip(sequences) {
            if seq.len().checked_sub(1) != Some(row.len()) {
                return Err("expected one pause after each input period".into());
            }
            let initial = FastTape::checked_ticks(row.len(), period)?
                .checked_add(onset)
                .ok_or("onset exceeds the activity tape index range")?;
            let ticks = row
                .iter()
                .try_fold(initial, |t, g| t.checked_add(*g))
                .filter(|&t| t < NO_WRITE as usize)
                .ok_or("pause exceeds the activity tape index range")?;
            active |= ticks != initial;
        }
        Ok(Self {
            padding: 0,
            onset,
            gaps: active.then_some(gaps),
        })
    }

    pub fn gap(self, b: usize, t: usize) -> usize {
        self.gaps.map_or(0, |gaps| gaps[b][t])
    }

    /// Elapsed ticks since the last observed target (or sequence start).
    /// The initial silence belongs to the first such interval only.
    pub fn duration(self, b: usize, t: usize, period: usize) -> usize {
        period + self.gap(b, t) + if t == 0 { self.onset } else { 0 }
    }

    /// The common drive convention is shared with `NeuralTokenSession`.
    pub fn drives(
        self,
        b: usize,
        input: &'a [usize],
        period: usize,
    ) -> impl Iterator<Item = Option<usize>> + 'a {
        std::iter::repeat_n(None, self.onset).chain(input.iter().enumerate().flat_map(
            move |(t, &token)| {
                std::iter::repeat_n(Some(token), period)
                    .chain(std::iter::repeat_n(None, self.gap(b, t)))
            },
        ))
    }

    /// The normal backend groups an entire stimulus into one slot. A
    /// variable-duration recording exposes tick slots, including unforced
    /// ticks, so the loss seeds land at their actual times.
    pub fn slots(self, b: usize, inputs: usize, period: usize) -> usize {
        self.gaps.map_or(inputs, |gaps| {
            self.onset + inputs * period + gaps[b].iter().sum::<usize>()
        })
    }

    /// Growth uses elapsed physical time, excluding GPU batch padding.
    /// Timed recordings already count initial silence in their tick slots.
    #[cfg(feature = "cuda")]
    pub fn recorded_ticks(self, sequences: &[Vec<usize>], period: usize) -> TokenResult<u64> {
        let ticks_per_slot = if self.gaps.is_some() { 1 } else { period };
        let mut total = 0u64;
        for (index, seq) in sequences.iter().enumerate() {
            let count = self.slots(index, seq.len() - 1, period);
            total = u64::try_from(count)?
                .checked_mul(ticks_per_slot as u64)
                .and_then(|n| total.checked_add(n))
                .ok_or("device trajectory step count overflow")?;
        }
        Ok(total)
    }

    #[cfg(feature = "cuda")]
    pub fn subset(self, from: usize, to: usize) -> Self {
        Self {
            padding: self.padding,
            onset: self.onset,
            gaps: self.gaps.map(|gaps| &gaps[from..to]),
        }
    }
}

impl NeuralTokenModel {
    /// Train direct outputs with a variable number of unforced ticks after
    /// each input token. `gaps[b][i]` is the delay after input i, before
    /// scoring target i+1. There must be exactly `sequence.len()-1` delays
    /// per example. A gap of zero retains the normal observation instant.
    ///
    /// The forward trajectory, local learning, development clock, and
    /// backward pass include every tick. `SequenceReport::tokens` counts
    /// only the original target positions. With variable timing the CUDA
    /// tape records output features at tick resolution.
    pub fn train_activity_language_paused(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        gaps: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_activity_language_paused_with_limits(rule, sequences, gaps, config, 0, None)
    }

    /// Apply the regular GPU padding and shared slow-state drift options
    /// to the same timed recordings. Padding is measured in drive periods.
    pub fn train_activity_language_paused_with_limits(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        gaps: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        self.train_activity_language_timed(
            rule,
            sequences,
            StimulusTiming { onset: 0, gaps },
            config,
            max_padding,
            slow_drift_limit,
        )
    }

    /// As in [`Self::train_activity_language_paused_with_limits`], with
    /// optional silent evolution from reset before the first stimulus.
    /// This clock is shared by the CPU and CUDA implementations.
    pub fn train_activity_language_timed(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        clock: StimulusTiming<'_>,
        config: NeuralBatchConfig<'_>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan)> {
        let mut timing = Timing::paused(sequences, clock, self.inner.fast_drive().period)?;
        timing.padding = max_padding;
        self.train_direct_batch(rule, sequences, config, None, timing, slow_drift_limit)
    }
}

#[cfg(test)]
mod tests {
    mod responses;

    use super::*;
    use crate::{NeuralTokenConfig, SynapticWriteGate};
    use nerva::{
        core::{continuous::SlowState, gated::UpdateGate},
        training::{TransitionConfig, TransitionReason},
    };

    const TICKS: usize = 49; // 8 stimuli of length 4 and 17 unforced ticks
    fn example() -> ([Vec<usize>; 3], [Vec<usize>; 3], [Vec<u32>; 3]) {
        (
            [vec![0, 1, 6, 2], vec![3, 4, 0, 1], vec![1, 5, 0]],
            [vec![0, 6, 0], vec![1, 2, 2], vec![5, 1]],
            [vec![0, 0, 2], vec![1, 2, 1], vec![0, 2]],
        )
    }

    fn trace() -> TokenResult<ActivityTrace> {
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., -6., -12.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    fn model(period: u32) -> TokenResult<NeuralTokenModel> {
        let options = NeuralTokenConfig::default();
        let (mut graph, inputs, mut outputs) =
            NeuralTokenModel::seed_graph(64, 8, 7, options.seed)?;
        // For the independent single-tick oracle only, isolate the unused
        // drive 7. Its activation has zero influence on all output neurons.
        let cut = graph
            .synapses()
            .filter(|s| s.pre() == inputs[7] || s.post() == inputs[7])
            .map(|s| s.id())
            .collect::<Vec<_>>();
        for id in cut {
            graph.remove_synapse(id)?;
        }
        outputs.reverse();
        let mut m =
            NeuralTokenModel::from_network_with_period(graph, inputs, outputs, options, period)?;
        m.initialize_update_gate(UpdateGate {
            recurrent: -1.,
            input: 4.,
            bias: -0.5,
        })?;
        m.initialize_slow_state(SlowState {
            retention: 0.93,
            input_gain: 0.07,
            coupling: -0.75,
        })?;
        m.enable_trainable_cell_biases()?;
        m.set_trainable_cell_memory(|_| 0.3)?;
        m.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
        Ok(m)
    }

    fn state(m: &NeuralTokenModel) -> Vec<f32> {
        let graph = m.execution();
        let params = graph.continuous_params().unwrap();
        let g = params.gate.unwrap();
        let s = params.slow.unwrap();
        let mut result = vec![
            g.bias,
            g.input,
            g.recurrent,
            s.retention,
            s.input_gain,
            s.coupling,
        ];
        result.extend(graph.edges().amplitudes());
        result.extend(graph.continuous_bias_offsets().values());
        result.extend(graph.continuous_memory_offsets().values());
        result.extend(m.inner.graph_optimizer.first_moments());
        result.extend(m.inner.graph_optimizer.second_moments());
        result
    }

    #[test]
    fn paused_forward_and_gradients_match_generation_and_single_tick_training() -> TokenResult<()> {
        for onset in [0, 1, 7] {
            check_timed_oracle(onset)?;
        }
        Ok(())
    }

    fn check_timed_oracle(onset: usize) -> TokenResult<()> {
        let (seq, gaps, weights) = example();
        let rule = trace()?;
        let mut m = model(4)?;
        let mut oracle = model(1)?;
        let mut expanded = Vec::new();
        let mut mask = Vec::new();
        let mut expected = 0.;
        let mut session = m.session(rule)?;
        let mut total = 0;
        for (i, s) in seq.iter().enumerate() {
            session.reset_sequence()?;
            // Port 7 is isolated in the oracle's test graph. All other
            // cells experience precisely the same tick as under silence.
            let mut ids = vec![7; onset];
            let mut loss = vec![0; onset];
            for _ in 0..onset {
                session.tick_without_input()?;
            }
            for (j, pair) in s.windows(2).enumerate() {
                session.advance_token(pair[0])?;
                ids.extend([pair[0]; 4]);
                for _ in 0..gaps[i][j] {
                    session.tick_without_input()?;
                    ids.push(7);
                }
                assert_eq!(session.ticks(), ids.len() as u64);
                let logits = session.observe()?.logits;
                expected += cross_entropy(&logits, pair[1]) * weights[i][j] as f32;
                loss.resize(ids.len(), 0);
                *loss.last_mut().unwrap() = weights[i][j];
            }
            total += ids.len();
            ids.push(*s.last().unwrap());
            expanded.push(ids);
            mask.push(loss);
        }
        assert_eq!(total, TICKS + onset * seq.len());
        drop(session);
        let (report, _) = m.train_activity_language_timed(
            rule,
            &seq,
            StimulusTiming { onset, gaps: &gaps },
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            0,
            None,
        )?;
        let comparison = oracle.train_activity_language_weighted(rule, &expanded, &mask)?;
        assert_eq!((report.tokens, comparison.tokens), (8, total));
        assert!((report.loss - expected / 8.).abs() < 1e-6);
        assert_eq!(report.loss, comparison.loss);
        assert_eq!(m.inner.host_parameters(), 0);
        assert_eq!(m.inner.graph_optimizer.steps(), 1);
        assert!(
            m.inner
                .graph_optimizer
                .first_moments()
                .iter()
                .any(|g| *g != 0.)
        );
        assert!(state(&m) == state(&oracle));
        let phase = m
            .observe_training_quality(
                -report.loss,
                PhaseBudgets {
                    updates: (total * 64) as u64,
                    ..Default::default()
                },
            )?
            .unwrap();
        assert_eq!(phase.reason, TransitionReason::BudgetReached);
        Ok(())
    }

    #[test]
    fn malformed_schedules_fail_before_update_and_zero_is_exact() -> TokenResult<()> {
        let (seq, gaps, _) = example();
        let rule = trace()?;
        let mut m = model(4)?;
        let mut regular = model(4)?;
        for onset in [usize::MAX, NO_WRITE as usize, NO_WRITE as usize - 13] {
            assert!(
                m.train_activity_language_timed(
                    rule,
                    &seq,
                    StimulusTiming { onset, gaps: &gaps },
                    Default::default(),
                    0,
                    None
                )
                .is_err()
            );
        }
        for row in [
            vec![],
            vec![3, 4],
            vec![1, 0, 0, 2],
            vec![0, usize::MAX, 0],
            vec![NO_WRITE as usize - 12, 0, 0],
        ] {
            let mut bad = gaps.clone();
            bad[1] = row;
            assert!(
                m.train_activity_language_paused(rule, &seq, &bad, Default::default())
                    .is_err()
            );
        }
        assert!(
            m.train_activity_language_paused(rule, &seq, &gaps[..2], Default::default())
                .is_err()
        );
        assert_eq!(m.inner.graph_optimizer.steps(), 0);
        assert!(state(&m) == state(&regular));
        let gaps = gaps.map(|v| vec![0; v.len()]);
        let (report, _) =
            m.train_activity_language_paused(rule, &seq, &gaps, Default::default())?;
        let other = regular.train_activity_language(rule, &seq)?;
        assert_eq!(report.loss, other.loss);
        assert!(state(&m) == state(&regular));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_dates_growth_after_all_real_ticks_in_each_sequence() -> TokenResult<()> {
        let device = CudaCompute::new(0)?;
        let (seq, gaps, weights) = example();
        let train = |device, padding, onset| -> TokenResult<_> {
            let mut m = model(4)?;
            let (_, plan) = m.train_activity_language_timed(
                trace()?,
                &seq,
                StimulusTiming { onset, gaps: &gaps },
                NeuralBatchConfig {
                    device,
                    weights: Some(&weights),
                    growth: Some(GradientGrowth {
                        minimum_descent: 0.,
                        max_neurons: 65,
                        initial_weight: Weight::new(0.02)?,
                    }),
                    ..Default::default()
                },
                padding,
                None,
            )?;
            assert_eq!(plan.neurons.len(), 1);
            Ok(plan)
        };
        for onset in [0, 3] {
            let cpu = train(None, 0, onset)?;
            for padding in [0, 12] {
                assert_eq!(cpu, train(Some(&device), padding, onset)?);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn device_skips_padding_but_keeps_all_unforced_ticks() -> TokenResult<()> {
        use nerva::development::ActivityFormationConfig;
        let device = CudaCompute::new(0)?.with_activity_index_reuse();
        let (seq, gaps, weights) = example();
        for onset in [0, 3] {
            let total = TICKS + onset * seq.len();
            let train = |device| -> TokenResult<_> {
                let mut m = model(4)?;
                let mut formation = ActivityFormation::from_candidates(
                    m.execution(),
                    m.output_ids()
                        .iter()
                        .flat_map(|&out| (16..64).map(move |src| (NeuronId(src), out))),
                    ActivityFormationConfig {
                        radius: 100.,
                        candidates_per_target: 48,
                        min_samples: 2,
                        min_covariance: 1e-12,
                        max_new_synapses: 4,
                        initial_weight: Weight::new(0.04)?,
                        delay_us: 1,
                    },
                )?
                .centered_per_recording();
                let (r, _) = m.train_activity_language_timed(
                    trace()?,
                    &seq,
                    StimulusTiming { onset, gaps: &gaps },
                    NeuralBatchConfig {
                        device,
                        weights: Some(&weights),
                        formation: Some(&mut formation),
                        local: Some(LocalOja {
                            learning_rate: 0.03,
                        }),
                        ..Default::default()
                    },
                    0,
                    None,
                )?;
                assert_eq!(formation.samples(), total);
                assert_eq!(r.tokens, 8);
                let mut snapshot = state(&m);
                snapshot.push(r.loss);
                let count = m.form_activity_synapses(&mut formation)?;
                assert!(count > 0);
                let phase = m
                    .observe_training_quality(
                        -r.loss,
                        PhaseBudgets {
                            updates: (total * 64) as u64,
                            ..Default::default()
                        },
                    )?
                    .unwrap();
                assert_eq!(phase.reason, TransitionReason::BudgetReached);
                Ok((count, snapshot))
            };
            let (count, cpu) = train(None)?;
            let (formed, gpu) = train(Some(&device))?;
            assert_eq!(count, formed);
            assert_eq!(cpu.len(), gpu.len());
            let mut worst = 0f32;
            for (&a, b) in cpu.iter().zip(gpu) {
                assert!(a.is_finite() && b.is_finite());
                worst = worst.max((a - b).abs());
            }
            eprintln!("maximum CPU/CUDA paused batch difference {worst}");
            assert!(worst < 2e-5);
        }
        Ok(())
    }
}
