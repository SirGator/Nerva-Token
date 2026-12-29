//! Behaviour of the token model as a whole: determinism, training, generation.

use nerva_token::{greedy, sample, TokenConfig, TokenModel, TokenResult, Tokenizer};

const CORPUS: &[&str] = &["nerva denkt in zyklen. ", "nerva lernt mit gradienten. "];

/// Vocabulary and encoded training sequences of the test corpus.
fn corpus() -> TokenResult<(Tokenizer, Vec<Vec<usize>>)> {
    let tokenizer = Tokenizer::from_text(&CORPUS.concat());
    let sequences = CORPUS
        .iter()
        .map(|line| tokenizer.encode(line))
        .collect::<TokenResult<_>>()?;
    Ok((tokenizer, sequences))
}

/// Mean loss of every sequence, weighted by its number of predictions.
fn mean_loss(model: &mut TokenModel, sequences: &[Vec<usize>]) -> TokenResult<f32> {
    let mut loss = 0.0_f32;
    let mut tokens = 0;
    for sequence in sequences {
        let report = model.evaluate(sequence)?;
        loss += report.loss * report.tokens as f32;
        tokens += report.tokens;
    }
    Ok(loss / tokens as f32)
}

#[test]
fn the_same_seed_replays_the_same_forward_pass() -> TokenResult<()> {
    let mut left = TokenModel::new(6, TokenConfig::default())?;
    let mut right = TokenModel::new(6, TokenConfig::default())?;

    let first = left.forward(2)?;
    let second = right.forward(2)?;

    assert_eq!(first.logits, second.logits);
    assert_eq!(first.features, second.features);
    assert_eq!(first.steps, TokenConfig::default().steps);
    Ok(())
}

#[test]
fn a_reset_state_forgets_the_previous_token() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let fresh = model.forward(1)?.logits;

    model.reset_state()?;
    model.forward(4)?;
    model.reset_state()?;
    let replayed = model.forward(1)?.logits;

    assert_eq!(fresh, replayed);
    Ok(())
}

#[test]
fn training_reduces_the_loss_of_a_tiny_corpus() -> TokenResult<()> {
    let (tokenizer, sequences) = corpus()?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;

    let before = mean_loss(&mut model, &sequences)?;
    for _ in 0..200 {
        model.train_batch(&sequences)?;
    }
    let after = mean_loss(&mut model, &sequences)?;

    assert!(
        after < before - 0.5,
        "training should clearly reduce the loss, got {before:.4} -> {after:.4}"
    );
    Ok(())
}

#[test]
fn training_stays_inside_the_weight_budget() -> TokenResult<()> {
    let (tokenizer, sequences) = corpus()?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let budget = model.weight_budget();

    for _ in 0..50 {
        model.train_batch(&sequences)?;
    }

    assert!(
        model.largest_incoming_weight_sum()? <= budget * 1.0001,
        "the incoming weight sum must stay inside the budget {budget}"
    );
    Ok(())
}

#[test]
fn generation_stays_inside_the_vocabulary() -> TokenResult<()> {
    let (tokenizer, _) = corpus()?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let prompt = tokenizer.encode("nerva ")?;

    let greedy_tokens = greedy(&mut model, &prompt, 12)?;
    let sampled_tokens = sample(&mut model, &prompt, 12, 0.8)?;

    for tokens in [&greedy_tokens, &sampled_tokens] {
        assert_eq!(tokens.len(), prompt.len() + 12);
        assert_eq!(&tokens[..prompt.len()], &prompt[..]);
        assert!(tokens.iter().all(|token| *token < tokenizer.vocab_size()));
        tokenizer.decode(tokens)?;
    }
    Ok(())
}

#[test]
fn sampling_replays_the_same_tokens_for_the_same_seed() -> TokenResult<()> {
    let (tokenizer, _) = corpus()?;
    let prompt = tokenizer.encode("nerva ")?;
    let mut left = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let mut right = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;

    let first = sample(&mut left, &prompt, 10, 0.8)?;
    let second = sample(&mut right, &prompt, 10, 0.8)?;

    assert_eq!(first, second);
    Ok(())
}

#[test]
fn invalid_input_is_rejected() -> TokenResult<()> {
    let mut model = TokenModel::new(4, TokenConfig::default())?;

    assert!(model.forward(4).is_err());
    assert!(model.evaluate(&[0]).is_err());
    assert!(model.train_batch(&[]).is_err());
    assert!(greedy(&mut model, &[], 1).is_err());
    assert!(sample(&mut model, &[0], 1, 0.0).is_err());
    assert!(sample(&mut model, &[0], 1, f32::NAN).is_err());
    assert!(TokenModel::new(0, TokenConfig::default()).is_err());
    Ok(())
}

#[test]
fn a_configuration_without_width_or_steps_is_rejected() {
    let without_width = TokenConfig {
        hidden_width: 0,
        ..TokenConfig::default()
    };
    let without_steps = TokenConfig {
        steps: 0,
        ..TokenConfig::default()
    };
    let without_scale = TokenConfig {
        readout_scale: 0.0,
        ..TokenConfig::default()
    };
    let without_drive = TokenConfig {
        drive_target: 0.0,
        ..TokenConfig::default()
    };
    let without_calibration = TokenConfig {
        calibration_tokens: 0,
        ..TokenConfig::default()
    };
    let above_threshold = TokenConfig {
        input_target: 20.0,
        ..TokenConfig::default()
    };

    assert!(without_width.validate().is_err());
    assert!(without_steps.validate().is_err());
    assert!(without_scale.validate().is_err());
    assert!(without_drive.validate().is_err());
    assert!(without_calibration.validate().is_err());
    assert!(above_threshold.validate().is_err());
}

#[test]
fn the_calibration_hits_its_targets() -> TokenResult<()> {
    let config = TokenConfig::default();
    let model = TokenModel::new(8, config.clone())?;
    let measurement = model.measurement();

    assert!(
        (measurement.drive - config.drive_target).abs() <= 0.25 * config.drive_target,
        "drive {} should be close to {}",
        measurement.drive,
        config.drive_target
    );
    assert!(
        (measurement.input_deviation - config.input_target).abs() <= 0.25 * config.input_target,
        "input deviation {} should be close to {}",
        measurement.input_deviation,
        config.input_target
    );
    assert_eq!(measurement.spikes, 0);
    Ok(())
}

#[test]
fn a_bounded_fan_out_reduces_the_edge_count() -> TokenResult<()> {
    let dense = TokenModel::new(8, TokenConfig::default())?;
    let sparse = TokenModel::new(
        8,
        TokenConfig {
            connections_per_neuron: Some(2),
            ..TokenConfig::default()
        },
    )?;

    assert!(sparse.execution().edges().len() < dense.execution().edges().len());
    assert_eq!(sparse.measurement().spikes, 0);
    Ok(())
}

#[test]
fn the_drive_target_holds_when_the_model_grows() -> TokenResult<()> {
    let small = TokenModel::new(8, TokenConfig::default())?;
    let large = TokenModel::new(
        8,
        TokenConfig {
            hidden_width: 24,
            connections_per_neuron: Some(8),
            ..TokenConfig::default()
        },
    )?;

    assert!(large.execution().edges().rows() > small.execution().edges().rows());
    for model in [&small, &large] {
        let target = model.config().drive_target;
        let measurement = model.measurement();
        assert!(
            (measurement.drive - target).abs() <= 0.25 * target,
            "drive {} should stay close to {} at every size",
            measurement.drive,
            target
        );
        assert_eq!(measurement.spikes, 0);
    }
    Ok(())
}

#[test]
fn continuous_backbone_trains_cell_parameters() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let initial = ContinuousParams { memory: 0.25, ..ContinuousParams::default() };
    model.use_continuous_backbone(initial)?;
    let report = model.train_batch(&[vec![1, 2, 3, 1, 4]])?;
    let updated = model.execution().continuous_params().unwrap();
    assert!(report.loss.is_finite());
    assert_eq!(report.spikes, 0);
    assert_ne!(updated.memory, initial.memory);
    assert_ne!(updated.bias, initial.bias);
    assert_eq!(model.forward(2)?.steps, TokenConfig::default().steps);
    assert_eq!(model.forward(3)?.steps, TokenConfig::default().steps);
    Ok(())
}

#[test]
fn continuous_checkpoint_replays_the_next_training_batch() -> TokenResult<()> {
    use nerva::core::{continuous::{ContinuousParams, SlowState}, gated::UpdateGate, stochastic::{AdditiveNoise, NoiseDistribution}};

    let budget = std::num::NonZeroUsize::new(12).unwrap();
    let config = TokenConfig {
        routing: TokenConfig::default().routing.with_incoming_budget(budget),
        min_weight: 0.05,
        train_routing: true,
        ..TokenConfig::default()
    };
    let tokens = [1, 2, 3, 1, 4];
    let mut original = TokenModel::new(6, config.clone())?;
    let initial_gate = UpdateGate { recurrent: 0.1, input: 0.2, bias: -0.2 };
    let initial_slow = SlowState { retention: 0.75, input_gain: 0.4, coupling: 0.2 };
    let noise = AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.02 };
    original.use_continuous_backbone(ContinuousParams {
        memory: 0.25,
        gate: Some(initial_gate),
        slow: Some(initial_slow),
        noise: Some(noise),
        ..ContinuousParams::default()
    })?;
    original.train_sequence(&tokens)?;
    let updated_gate = original.execution().continuous_params().unwrap().gate.unwrap();
    assert_ne!(updated_gate.recurrent, initial_gate.recurrent);
    assert_ne!(updated_gate.input, initial_gate.input);
    assert_ne!(updated_gate.bias, initial_gate.bias);
    original.next_random();
    let updated_slow = original.execution().continuous_params().unwrap().slow.unwrap();
    assert_ne!(updated_slow.retention, initial_slow.retention);
    assert_ne!(updated_slow.input_gain, initial_slow.input_gain);
    assert_ne!(updated_slow.coupling, initial_slow.coupling);
    let updated_noise = original.execution().continuous_params().unwrap().noise.unwrap();
    assert_ne!(updated_noise.deviation, noise.deviation);
    let checkpoint = original.training_checkpoint()?;

    let mut restored = TokenModel::new(6, config.clone())?;
    restored.restore_training_checkpoint(&checkpoint)?;
    assert_eq!(restored.next_random(), original.next_random());
    assert_eq!(
        restored.train_sequence(&tokens)?.loss,
        original.train_sequence(&tokens)?.loss,
    );
    assert_eq!(restored.execution().continuous_params(), original.execution().continuous_params());
    assert_eq!(restored.forward(2)?.logits, original.forward(2)?.logits);
    let execution = restored.execution();
    let mut active = vec![0; execution.neuron_ids().len()];
    for (&gate, &target) in execution.gates().iter().zip(execution.edges().targets()) {
        if gate > 0.0 {
            active[target as usize] += 1;
        }
    }
    assert!(active.iter().all(|count| *count <= budget.get()));
    assert!(execution.edges().len() > active.iter().sum::<usize>());

    let mut incompatible = TokenModel::new(7, config)?;
    let before = incompatible.evaluate(&tokens)?.loss;
    assert!(incompatible.restore_training_checkpoint(&checkpoint).is_err());
    assert_eq!(incompatible.evaluate(&tokens)?.loss, before);
    Ok(())
}

#[test]
fn gradient_growth_survives_training_and_checkpoint_restore() -> TokenResult<()> {
    use nerva::{
        core::continuous::ContinuousParams,
        primitives::Weight,
        training::GradientGrowth,
    };

    let config = TokenConfig::default();
    let mut original = TokenModel::new(6, config.clone())?;
    original.use_continuous_backbone(ContinuousParams::default())?;
    let neurons = original.execution().network().neuron_count();
    let synapses = original.execution().network().synapse_count();
    let growth = GradientGrowth {
        minimum_descent: 0.0,
        max_neurons: neurons + 1,
        initial_weight: Weight::new(0.01)?,
    };
    let batch = [vec![1, 2, 3, 1, 4]];
    original.train_batch_with_growth(&batch, growth)?;
    assert_eq!(original.execution().network().neuron_count(), neurons + 1);
    assert_eq!(original.execution().network().synapse_count(), synapses + 2);

    let mut restored = TokenModel::new(6, config)?;
    restored.restore_training_checkpoint(&original.training_checkpoint()?)?;
    assert_eq!(restored.execution().neuron_ids(), original.execution().neuron_ids());
    assert_eq!(
        restored.train_batch_with_growth(&batch, growth)?.loss,
        original.train_batch(&batch)?.loss,
    );
    assert_eq!(restored.execution().network().neuron_count(), neurons + 1);
    assert_eq!(restored.forward(2)?.logits, original.forward(2)?.logits);
    Ok(())
}

#[test]
fn pruning_and_regrowth_never_reuse_removed_identities() -> TokenResult<()> {
    use nerva::{
        core::continuous::ContinuousParams,
        primitives::Weight,
        training::{GradientGrowth, GradientPruning},
    };

    let config = TokenConfig::default();
    let mut model = TokenModel::new(6, config.clone())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let neurons = model.execution().network().neuron_count();
    let growth = GradientGrowth {
        minimum_descent: 0.0,
        max_neurons: neurons + 1,
        initial_weight: Weight::new(1e-6)?,
    };
    let pruning = GradientPruning {
        max_weight: Weight::new(1e-5)?,
        max_importance: f32::MAX,
        max_removals: 2,
    };
    let batch = [vec![1, 2, 3, 1, 4]];
    model.train_batch_with_growth(&batch, growth)?;
    let removed_neuron = *model.execution().neuron_ids().last().unwrap();
    let removed_synapse = *model.execution().edges().synapse_ids().last().unwrap();
    let inputs = model.input_ids().to_vec();
    let readouts = model.readout_ids().to_vec();

    model.train_batch_with_structure(&batch, None, Some(pruning))?;
    assert_eq!(model.execution().network().neuron_count(), neurons);
    assert!(model.execution().network().neuron(removed_neuron).is_none());
    assert!(model.execution().network().synapse(removed_synapse).is_none());

    let mut restored = TokenModel::new(6, config)?;
    restored.restore_training_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(
        restored.train_batch_with_growth(&batch, growth)?.loss,
        model.train_batch_with_growth(&batch, growth)?.loss,
    );
    assert!(*restored.execution().neuron_ids().last().unwrap() > removed_neuron);
    assert!(*restored.execution().edges().synapse_ids().last().unwrap() > removed_synapse);
    assert_eq!(restored.input_ids(), inputs);
    assert_eq!(restored.readout_ids(), readouts);
    assert_eq!(restored.forward(2)?.logits, model.forward(2)?.logits);
    Ok(())
}

#[test]
fn phases_gate_structure_and_survive_checkpoint_restore() -> TokenResult<()> {
    use nerva::{
        core::continuous::ContinuousParams,
        primitives::Weight,
        training::{
            GradientGrowth, GradientPruning, PhaseBudgets, PhaseScheduler, TrainingPhase,
            TransitionConfig, TransitionReason,
        },
    };

    let config = TokenConfig { train_routing: true, ..TokenConfig::default() };
    let mut model = TokenModel::new(6, config.clone())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.use_phase_scheduler(PhaseScheduler::new(TransitionConfig {
        max_consolidation_evaluations: 2,
        ..TransitionConfig::default()
    })?);
    let initial_neurons = model.execution().network().neuron_count();
    let growth = GradientGrowth {
        minimum_descent: 0.0,
        max_neurons: initial_neurons + 3,
        initial_weight: Weight::new(1e-6)?,
    };
    let pruning = GradientPruning {
        max_weight: Weight::new(1e-5)?,
        max_importance: f32::MAX,
        max_removals: 4,
    };
    let batch = [vec![1, 2, 3, 1, 4]];

    model.train_batch_with_growth(&batch, growth)?;
    assert_eq!(model.execution().network().neuron_count(), initial_neurons + 1);
    let expected_updates = (initial_neurons * (batch[0].len() - 1) * config.steps as usize) as u64;
    let transition = model.observe_training_quality(
        -2.0,
        PhaseBudgets { updates: expected_updates, ..PhaseBudgets::default() },
    )?.unwrap();
    assert_eq!(transition.reason, TransitionReason::BudgetReached);
    assert_eq!(transition.to, TrainingPhase::Consolidation);

    model.train_batch_with_structure(&batch, Some(growth), Some(pruning))?;
    assert_eq!(model.execution().network().neuron_count(), initial_neurons);
    assert!(model.observe_training_quality(-1.9, PhaseBudgets::default())?.is_none());

    let mut restored = TokenModel::new(6, config)?;
    restored.restore_training_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(restored.phase_scheduler(), model.phase_scheduler());
    let transition = restored.observe_training_quality(-1.8, PhaseBudgets::default())?.unwrap();
    assert_eq!(transition.to, TrainingPhase::FineTuning);
    assert_eq!(restored.phase_settings().unwrap().learning_rate_factor, 0.2);

    let nodes = restored.execution().neuron_ids().to_vec();
    let synapses = restored.execution().edges().synapse_ids().to_vec();
    let routing = restored.execution().config().routing;
    restored.train_batch_with_structure(&batch, Some(growth), Some(pruning))?;
    assert_eq!(restored.execution().neuron_ids(), nodes);
    assert_eq!(restored.execution().edges().synapse_ids(), synapses);
    assert_eq!(restored.execution().config().routing, routing);

    restored.enter_inference();
    assert_eq!(restored.phase_settings().unwrap().learning_rate_factor, 0.0);
    let before = restored.execution().network().clone();
    assert!(restored.train_batch(&batch).is_err());
    let gates_before = restored.execution().gates().to_vec();
    restored.forward(1)?;
    assert_ne!(restored.execution().gates(), gates_before);
    assert_eq!(restored.execution().network(), &before);
    Ok(())
}

#[test]
fn scheduled_learning_rate_scales_continuous_updates() -> TokenResult<()> {
    use nerva::{
        core::continuous::ContinuousParams,
        training::{PhaseScheduler, TrainingPhase, TransitionConfig},
    };

    let config = TokenConfig { backbone_learning_rate: 0.1, ..TokenConfig::default() };
    let initial = ContinuousParams { memory: 0.25, ..ContinuousParams::default() };
    let mut full = TokenModel::new(6, config.clone())?;
    full.use_continuous_backbone(initial)?;
    let mut reduced = TokenModel::new(6, config)?;
    reduced.restore_training_checkpoint(&full.training_checkpoint()?)?;
    let mut scheduler = PhaseScheduler::new(TransitionConfig::default())?;
    scheduler.start_in(TrainingPhase::Consolidation);
    reduced.use_phase_scheduler(scheduler);

    let tokens = [1, 2, 3, 1, 4];
    assert_eq!(full.train_sequence(&tokens)?.loss, reduced.train_sequence(&tokens)?.loss);
    let full_delta = full.execution().continuous_params().unwrap().bias - initial.bias;
    let reduced_delta = reduced.execution().continuous_params().unwrap().bias - initial.bias;
    assert_ne!(full_delta, 0.0);
    assert!((reduced_delta - full_delta * 0.5).abs() < 1e-8);
    Ok(())
}

#[test]
fn continuous_calibration_realizes_gain_and_replays_its_scales() -> TokenResult<()> {
    use nerva::{core::continuous::ContinuousParams, runtime::iterative::stability::continuous_bounds};

    let config = TokenConfig::default();
    let mut model = TokenModel::new(6, config.clone())?;
    let initial_weights = model.largest_incoming_weight_sum()?;
    let params = ContinuousParams { memory: 0.2, ..ContinuousParams::default() };
    let target = 0.2 + (f64::from(initial_weights) * 0.5).min(0.4);
    let bounds = model.calibrate_continuous_backbone(params, 0.45, target)?;
    let actual = bounds.contraction_factor.unwrap();
    assert!(actual <= target);
    assert!((actual - target).abs() < 1e-5);
    assert!(model.largest_incoming_weight_sum()? < initial_weights);
    assert_eq!(continuous_bounds(model.execution(), 0.45)?, bounds);
    assert_eq!(model.readout_scale(), model.measurement().feature_rms);
    assert!(model.readout_scale() > 0.0);
    assert_eq!(model.measurement().spikes, 0);

    let checkpoint = model.training_checkpoint()?;
    let mut restored = TokenModel::new(6, config)?;
    restored.restore_training_checkpoint(&checkpoint)?;
    assert_eq!(model.embedding_scale(), restored.embedding_scale());
    assert_eq!(model.weight_budget(), restored.weight_budget());
    assert_eq!(model.forward(2)?.logits, restored.forward(2)?.logits);

    assert!(model.calibrate_continuous_backbone(params, 0.45, 0.1).is_err());
    assert_eq!(model.forward(3)?.logits, restored.forward(3)?.logits);
    Ok(())
}

#[test]
fn backbone_cost_matches_roadmap_and_counts_live_edges() -> TokenResult<()> {
    use nerva_token::ModelSize;

    let cost = ModelSize {
        neurons: 1_000_000,
        layers: 4,
        degree: 64,
        steps: 4,
        context_length: 2048,
        vocabulary_size: 32_000,
    }.backbone_cost().unwrap();
    assert_eq!(cost.synapse_weights, 64_000_000);
    assert_eq!(cost.edge_visits_per_token, 256_000_000);
    assert_eq!(cost.fp32_weight_bytes, 256_000_000);
    assert_eq!(cost.fp16_weight_bytes, 128_000_000);

    let model = TokenModel::new(6, TokenConfig::default())?;
    let actual = model.backbone_cost().unwrap();
    assert_eq!(actual.synapse_weights, model.execution().edges().len() as u128);
    assert_eq!(actual.neuron_updates_per_token,
        model.execution().neuron_ids().len() as u128 * u128::from(model.config().steps));
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn token_continuous_training_matches_cuda_across_rebuild_and_restore() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let config = TokenConfig::default();
    let mut cpu = TokenModel::new(6, config.clone())?;
    let mut gpu = TokenModel::new(6, config)?;
    let params = ContinuousParams { memory: 0.3, ..ContinuousParams::default() };
    cpu.use_continuous_backbone(params)?;
    gpu.use_cuda(0)?;
    gpu.restore_training_checkpoint(&cpu.training_checkpoint()?)?;

    let batch = [vec![1, 2, 3, 1, 4], vec![4, 1, 3]];
    let workers = std::num::NonZeroUsize::new(2).unwrap();
    for _ in 0..2 {
        let reference = cpu.train_batch_parallel(&batch, workers, None, None)?;
        let device = gpu.train_batch_parallel(&batch, workers, None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        assert_eq!((reference.tokens, reference.spikes), (device.tokens, device.spikes));
        let cpu_step = cpu.forward(2)?;
        let gpu_step = gpu.forward(2)?;
        for (&reference, &device) in cpu_step.logits.iter().zip(&gpu_step.logits) {
            assert!((reference - device).abs() < 2e-5);
        }
    }
    let cpu_reports = cpu.evaluate_batch_packed(&batch)?;
    let gpu_reports = gpu.evaluate_batch_packed(&batch)?;
    for (cpu, gpu) in cpu_reports.into_iter().zip(gpu_reports) {
        assert_eq!(cpu.tokens, gpu.tokens);
        assert!((cpu.loss - gpu.loss).abs() < 2e-5);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn medium_sized_cuda_head_training_matches_cpu() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;
    use std::num::NonZeroUsize;

    let config = TokenConfig {
        readout_width: 603,
        connections_per_neuron: Some(4),
        ..TokenConfig::default()
    };
    let mut cpu = TokenModel::new(4096, config)?;
    cpu.use_continuous_backbone(ContinuousParams::default())?;
    let mut gpu = TokenModel::from_checkpoint(&cpu.training_checkpoint()?)?;
    gpu.use_cuda(0)?;

    let batch = [
        (0..=80).collect::<Vec<_>>(),
        (32..=80).collect::<Vec<_>>(),
    ];
    let workers = NonZeroUsize::new(2).unwrap();
    for _ in 0..2 {
        let reference = cpu.train_batch_through_sequence_parallel(&batch, workers, None, None)?;
        let device = gpu.train_batch_through_sequence_parallel(&batch, workers, None, None)?;
        assert_eq!((reference.tokens, device.tokens), (128, 128));
        assert!((reference.loss - device.loss).abs() < 2e-5);
    }
    let uneven = [(0..=131).collect::<Vec<_>>(), (32..=111).collect::<Vec<_>>()];
    let window = NonZeroUsize::new(64).unwrap();
    let reference = cpu.train_batch_truncated(&uneven, window, Some(workers), None, None)?;
    let device = gpu.train_batch_truncated(&uneven, window, Some(workers), None, None)?;
    assert_eq!((reference.tokens, device.tokens), (210, 210));
    assert!((reference.loss - device.loss).abs() < 2e-5);

    let reference = cpu.evaluate_batch_packed(&batch)?;
    let device = gpu.evaluate_batch_packed(&batch)?;
    for (reference, device) in reference.into_iter().zip(device) {
        assert_eq!(reference.tokens, device.tokens);
        assert!((reference.loss - device.loss).abs() < 2e-5);
    }
    Ok(())
}

#[test]
fn parallel_batches_replay_across_worker_counts_and_checkpoint_restore() -> TokenResult<()> {
    use std::num::NonZeroUsize;

    use nerva::core::{
        continuous::ContinuousParams,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    let config = TokenConfig::default();
    let mut one = TokenModel::new(6, config.clone())?;
    let mut many = TokenModel::new(6, config)?;
    one.use_continuous_backbone(ContinuousParams {
        memory: 0.3,
        noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.03 }),
        ..ContinuousParams::default()
    })?;
    many.restore_training_checkpoint(&one.training_checkpoint()?)?;
    let workers = NonZeroUsize::new(2).unwrap();
    let batch = [vec![1, 2, 1, 3], vec![4, 1], vec![5, 1, 3, 0, 2]];
    let initial_stream = one.execution().noise_stream_state();
    for _ in 0..2 {
        let first = one.train_batch_parallel(&batch, NonZeroUsize::MIN, None, None)?;
        let second = many.train_batch_parallel(&batch, workers, None, None)?;
        assert_eq!(first, second);
        assert_eq!(first.tokens, 8);
        assert_eq!(one.execution().continuous_params(), many.execution().continuous_params());
        assert_eq!(one.execution().noise_stream_state(), many.execution().noise_stream_state());
        assert_eq!(one.forward(2)?.logits, many.forward(2)?.logits);
    }
    assert_ne!(one.execution().noise_stream_state(), initial_stream);

    let stream = one.execution().noise_stream_state();
    assert!(one.train_batch_parallel(&[vec![1, 2], vec![1, 9]], workers, None, None).is_err());
    assert_eq!(one.execution().noise_stream_state(), stream);
    assert_eq!(one.forward(3)?.logits, many.forward(3)?.logits);
    Ok(())
}

#[test]
fn parallel_spiking_batches_match_serial_training_after_a_live_forward() -> TokenResult<()> {
    use std::num::NonZeroUsize;

    let config = TokenConfig::default();
    let mut serial = TokenModel::new(6, config.clone())?;
    let mut parallel = TokenModel::new(6, config)?;
    let batch = [vec![1, 2, 3], vec![4, 2], vec![5, 4, 2, 0]];
    serial.forward(5)?;
    parallel.forward(5)?;
    let reference = serial.train_batch(&batch)?;
    let batched = parallel.train_batch_parallel(&batch, NonZeroUsize::new(3).unwrap(), None, None)?;
    assert_eq!((reference.tokens, reference.spikes), (batched.tokens, batched.spikes));
    assert!((reference.loss - batched.loss).abs() < 1e-6);
    for (a, b) in serial.forward(2)?.logits.iter().zip(parallel.forward(2)?.logits) {
        assert!((a - b).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn sequence_bptt_preserves_single_token_training_and_uses_multi_token_credit() -> TokenResult<()> {
    use nerva::core::continuous::{ContinuousParams, SlowState};

    let config = TokenConfig::default();
    let mut local = TokenModel::new(6, config.clone())?;
    local.use_continuous_backbone(ContinuousParams {
        memory: 0.3,
        slow: Some(SlowState { retention: 0.7, input_gain: 0.5, coupling: 0.4 }),
        ..ContinuousParams::default()
    })?;
    let mut sequence = TokenModel::from_checkpoint(&local.training_checkpoint()?)?;

    let one = [vec![1, 2]];
    assert_eq!(
        local.train_batch(&one)?,
        sequence.train_batch_through_sequence(&one, None, None)?,
    );
    assert_eq!(local.evaluate(&[1, 2, 3])?, sequence.evaluate(&[1, 2, 3])?);

    let many = [vec![1, 2, 3, 4, 1, 5]];
    assert_eq!(
        local.train_batch(&many)?,
        sequence.train_batch_through_sequence(&many, None, None)?,
    );
    assert_ne!(local.execution().continuous_params(), sequence.execution().continuous_params());
    Ok(())
}

#[test]
fn packed_evaluation_matches_independent_continuous_sequences() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let sequences = [vec![1, 2, 4], vec![2, 3], vec![5, 0, 1, 2, 3]];
    let state = model.execution().state().clone();
    let reports = model.evaluate_batch_packed(&sequences)?;
    assert_eq!(model.execution().state(), &state);
    for (sequence, report) in sequences.iter().zip(reports) {
        assert_eq!(model.evaluate(sequence)?, report);
    }
    Ok(())
}

#[test]
fn six_variable_constructor_builds_exact_degree_and_bounded_context() -> TokenResult<()> {
    use nerva_token::ModelSize;

    for (neurons, layers, degree, steps) in [(12, 3, 2, 2), (19, 5, 4, 3), (6, 2, 1, 1)] {
        let size = ModelSize {
            neurons,
            layers,
            degree,
            steps,
            context_length: 3,
            vocabulary_size: 6,
        };
        let mut sized = TokenModel::from_size(size)?;
        let model = sized.model();
        let graph = model.execution().network();
        assert_eq!(graph.neuron_count() as u64, neurons);
        assert!(graph.neuron_ids().all(|id| graph.outgoing_synapse_ids(id).len() as u64 == degree));
        assert_eq!(model.backbone_cost(), size.backbone_cost());
        assert_eq!(size.layer_width(0), Some(model.config().embedding_dim as u64));
        assert_eq!(size.layer_width(layers - 1), Some(model.config().readout_width as u64));
        assert_eq!(
            size.parameter_count(),
            Some((graph.synapse_count()
                + model.vocab_size() * (model.config().embedding_dim + model.config().readout_width + 1)
                + 2) as u128),
        );
        assert_eq!(ModelSize { steps: steps + 1, context_length: 7, ..size }.parameter_count(), size.parameter_count());
        assert_eq!(ModelSize { layers: 1, ..size }.parameter_count(), None);

        assert_eq!(model.vocab_size(), 6);
        assert_eq!(sized.context_length(), 3);
        let prediction = sized.predict_context(&[1, 2, 3])?;
        assert_eq!(prediction.steps as u64, steps);
        assert_eq!(prediction, sized.predict_context(&[5, 4, 1, 2, 3])?);
        assert!(sized.predict_context(&[1, 6]).is_err());
    }
    Ok(())
}

#[test]
fn hybrid_training_updates_the_same_backbone_and_respects_the_phase() -> TokenResult<()> {
    use nerva::{
        core::continuous::ContinuousParams,
        training::{LocalOja, PhaseScheduler, TrainingPhase},
    };

    let mut global = TokenModel::new(6, TokenConfig::default())?;
    global.use_continuous_backbone(ContinuousParams::default())?;
    let checkpoint = global.training_checkpoint()?;
    let mut hybrid = TokenModel::from_checkpoint(&checkpoint)?;
    let rule = LocalOja { learning_rate: 0.05 };
    let batch = [vec![1, 2, 3, 4], vec![2, 5, 1]];

    assert_eq!(
        global.train_batch_through_sequence(&batch, None, None)?,
        hybrid.train_batch_hybrid(&batch, rule)?,
    );
    assert_ne!(
        global.execution().edges().amplitudes(),
        hybrid.execution().edges().amplitudes(),
    );

    let mut global = TokenModel::from_checkpoint(&checkpoint)?;
    let mut hybrid = TokenModel::from_checkpoint(&checkpoint)?;
    let mut scheduler = PhaseScheduler::new(Default::default())?;
    scheduler.start_in(TrainingPhase::FineTuning);
    global.use_phase_scheduler(scheduler.clone());
    hybrid.use_phase_scheduler(scheduler);
    assert_eq!(
        global.train_batch_through_sequence(&batch, None, None)?,
        hybrid.train_batch_hybrid(&batch, rule)?,
    );
    assert_eq!(
        global.execution().edges().amplitudes(),
        hybrid.execution().edges().amplitudes(),
    );
    Ok(())
}

#[test]
fn checkpoint_depth_variant_keeps_calibration_and_uses_requested_steps() -> TokenResult<()> {
    use nerva_token::ModelSize;

    let model = TokenModel::from_size_with_seed(
        ModelSize {
            neurons: 24,
            layers: 4,
            degree: 8,
            steps: 4,
            context_length: 6,
            vocabulary_size: 6,
        },
        7,
    )?
    .into_model();
    let checkpoint = model.training_checkpoint()?;
    assert!(checkpoint.clone().with_iteration_depth(0).is_err());
    let mut baseline = TokenModel::from_checkpoint(&checkpoint)?;
    let mut variant = TokenModel::from_checkpoint(&checkpoint.with_iteration_depth(1)?)?;

    assert_eq!(baseline.embedding_scale(), variant.embedding_scale());
    assert_eq!(baseline.readout_scale(), variant.readout_scale());
    assert_eq!(baseline.execution().edges(), variant.execution().edges());
    assert_eq!(baseline.execution().continuous_params(), variant.execution().continuous_params());
    assert_eq!(baseline.forward(2)?.steps, 4);
    assert_eq!(variant.forward(2)?.steps, 1);
    Ok(())
}

#[test]
fn continuous_token_halting_survives_training_and_batched_inference() -> TokenResult<()> {
    use nerva::{core::continuous::ContinuousParams, runtime::iterative::HaltingConfig};

    let config = TokenConfig { steps: 4, ..TokenConfig::default() };
    let mut model = TokenModel::new(6, config)?;
    let policy = HaltingConfig::convergence(2, 4, f32::MAX);
    assert!(model.use_halting(policy).is_err());
    model.use_continuous_backbone(ContinuousParams::default())?;
    assert!(model.use_halting(HaltingConfig::convergence(2, 5, 0.1)).is_err());
    let mut probe =
        TokenModel::from_checkpoint(&model.training_checkpoint()?.with_iteration_depth(1)?)?;
    let mut first_step_peaks = Vec::new();
    for token in 0..6 {
        probe.reset_state()?;
        probe.forward(token)?;
        let peak = probe.execution().outputs().iter().map(|value| value.abs()).fold(0.0, f32::max);
        first_step_peaks.push((token, peak));
    }
    first_step_peaks.sort_by(|left, right| left.1.total_cmp(&right.1));
    let (quiet, low) = first_step_peaks[0];
    let (loud, high) = first_step_peaks[5];
    assert!(low < high);
    model.use_halting(HaltingConfig::convergence(1, 4, (low + high) / 2.0))?;
    model.reset_state()?;
    assert_eq!(model.forward(quiet)?.steps, 1);
    model.reset_state()?;
    assert!((2..=4).contains(&model.forward(loud)?.steps));

    model.use_halting(policy)?;
    assert_eq!(model.forward(1)?.steps, 2);
    assert_eq!(model.forward(2)?.steps, 2);

    let batch = [vec![1, 2, 3], vec![4, 5]];
    let mut restored = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(restored.execution().config().halting, policy);
    assert_eq!(
        model.train_batch_through_sequence(&batch, None, None)?,
        restored.train_batch_through_sequence(&batch, None, None)?,
    );
    let reports = model.evaluate_batch_packed(&batch)?;
    for (sequence, report) in batch.iter().zip(reports) {
        assert_eq!(report, restored.evaluate(sequence)?);
    }
    assert_eq!(model.execution().config().halting, policy);

    model.use_halting(HaltingConfig::budget(1, 4, 1))?;
    assert_eq!(model.forward(1)?.steps, 1);
    model.use_halting(HaltingConfig::fixed(4))?;
    assert_eq!(model.forward(1)?.steps, 4);
    Ok(())
}

#[test]
fn weighted_calibration_realizes_a_bound_with_slow_state_coupling() -> TokenResult<()> {
    use nerva::{
        core::continuous::{ContinuousParams, SlowState},
        runtime::iterative::stability::{continuous_bounds, continuous_weighted_bounds},
    };

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let params = ContinuousParams {
        memory: 0.1,
        slow: Some(SlowState { retention: 0.8, input_gain: 0.05, coupling: 2.0 }),
        ..ContinuousParams::default()
    };
    let target = 0.9;
    let amplitude = 0.45;
    let scale = 0.25;
    let mut automatic = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    let original = model.execution().edges().clone();
    assert!(model.calibrate_continuous_backbone(params, amplitude, target).is_err());
    assert_eq!(model.execution().edges(), &original);

    let bounds = model.calibrate_weighted_continuous_backbone(params, amplitude, target, scale)?;
    assert_eq!(bounds, continuous_weighted_bounds(model.execution(), amplitude, scale)?);
    let factor = bounds.contraction_factor.unwrap();
    assert!(factor <= target);
    assert!((factor - target).abs() < 1e-5);
    assert!(continuous_bounds(model.execution(), amplitude)?.contraction_factor.unwrap() > 1.0);
    assert!(model.readout_scale().is_finite());

    assert!(automatic.calibrate_continuous_with_auto_scale(params, amplitude, 0.79).is_err());
    assert_eq!(automatic.execution().edges(), &original);
    let (auto_bounds, auto_scale) =
        automatic.calibrate_continuous_with_auto_scale(params, amplitude, target)?;
    assert!(auto_scale.is_finite() && auto_scale > 0.0);
    assert_eq!(auto_bounds, continuous_weighted_bounds(automatic.execution(), amplitude, auto_scale)?);
    assert!(auto_bounds.contraction_factor.unwrap() <= target);
    assert!(automatic.largest_incoming_weight_sum()? > model.largest_incoming_weight_sum()?);
    Ok(())
}

#[test]
fn contraction_checked_training_publishes_only_certified_batches() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    model.calibrate_continuous_backbone(
        ContinuousParams { memory: 0.2, ..ContinuousParams::default() },
        0.45,
        0.7,
    )?;
    let mut reference = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(model.forward(2)?, reference.forward(2)?);
    let initial_state = model.execution().state().clone();
    let batch = [vec![1, 2, 3, 4], vec![3, 5, 1]];

    let error = model
        .train_batch_with_contraction_bound(&batch, None, None, 0.01, 1.0)
        .unwrap_err();
    assert!(error.to_string().contains("candidate batch exceeds"));
    assert_eq!(model.execution().state(), &initial_state);
    assert_eq!(model.forward(3)?, reference.forward(3)?);

    let (checked, bounds) =
        model.train_batch_with_contraction_bound(&batch, None, None, 0.9, 1.0)?;
    assert!(bounds.contraction_factor.unwrap() <= 0.9);
    assert_eq!(checked, reference.train_batch_through_sequence(&batch, None, None)?);
    assert_eq!(model.execution().edges(), reference.execution().edges());
    assert_eq!(model.forward(2)?, reference.forward(2)?);
    Ok(())
}

#[test]
fn token_fixed_point_forward_reports_whether_tolerance_was_reached() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let config = TokenConfig { steps: 32, ..TokenConfig::default() };
    let mut model = TokenModel::new(6, config)?;
    model.calibrate_continuous_backbone(
        ContinuousParams { memory: 0.1, ..ContinuousParams::default() },
        0.45,
        0.6,
    )?;
    let (step, report) = model.forward_to_fixed_point(2, 1e-4, 1.0)?;
    assert!(report.target_reached);
    assert_eq!(step.steps, report.steps);
    assert!(step.steps < 32);
    assert_eq!(step.logits.len(), 6);
    Ok(())
}

#[test]
fn framework_readout_normalization_trains_and_replays_both_modes() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::ReadoutNormalization;

    let mut baseline = TokenModel::new(6, TokenConfig::default())?;
    baseline.use_continuous_backbone(ContinuousParams::default())?;
    assert!(baseline.use_readout_normalization(
        ReadoutNormalization::LayerNorm { epsilon: f32::NAN },
    ).is_err());
    let checkpoint = baseline.training_checkpoint()?;
    let batch = [vec![1, 2, 3, 4], vec![3, 2, 1]];
    let mut losses = Vec::new();
    for normalization in [
        ReadoutNormalization::RmsNorm { epsilon: 1e-5 },
        ReadoutNormalization::LayerNorm { epsilon: 1e-5 },
    ] {
        let mut model = TokenModel::from_checkpoint(&checkpoint)?;
        model.use_readout_normalization(normalization)?;
        let mut restored = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let step = model.forward(2)?;
        assert_eq!(step, restored.forward(2)?);
        if matches!(normalization, ReadoutNormalization::LayerNorm { .. }) {
            assert!(step.features.iter().sum::<f32>().abs() < 1e-5);
        }
        let report = model.train_batch_through_sequence(&batch, None, None)?;
        assert_eq!(report, restored.train_batch_through_sequence(&batch, None, None)?);
        assert!(report.loss.is_finite());
        losses.push(report.loss);
        assert_eq!(model.evaluate_batch_packed(&batch)?[0], restored.evaluate(&batch[0])?);
        assert_ne!(model.execution().edges().amplitudes(), baseline.execution().edges().amplitudes());
    }
    assert_ne!(losses[0], losses[1]);
    Ok(())
}

#[test]
fn streaming_attention_matches_explicit_causal_windows_with_positions() -> TokenResult<()> {
    use std::num::NonZeroUsize;

    use nerva::{
        compute::tensor::{attention::{Attention, AttentionMask}, positions::rotary},
        core::continuous::ContinuousParams,
    };
    use nerva_token::AttentionReadout;

    let config = TokenConfig { readout_width: 4, ..TokenConfig::default() };
    let mut baseline = TokenModel::new(6, config)?;
    baseline.use_continuous_backbone(ContinuousParams::default())?;
    let mut contextual = TokenModel::from_checkpoint(&baseline.training_checkpoint()?)?;
    let rotary_base = 10_000.0;
    let options = AttentionReadout {
        window: NonZeroUsize::new(2).unwrap(),
        mix: 1.0,
        rotary_base: Some(rotary_base),
    };

    let mut session = contextual.attention_session(options)?;
    let tokens = [1, 2, 4, 3];
    let mut values = Vec::new();
    for (position, token) in tokens.into_iter().enumerate() {
        let plain = baseline.forward(token)?;
        let contextual = session.forward(token)?;
        values.extend_from_slice(&plain.features);
        let first = position.saturating_sub(1);
        let window = &values[first * 4..];
        let keys = rotary(window, 4, first, rotary_base)?;
        let query = &keys[keys.len() - 4..];
        let reference = Attention::forward(query, &keys, window, 4, 4, AttentionMask::Full)?;
        assert_eq!(contextual.features, reference.output());
        assert_eq!(session.cached_tokens(), (position + 1).min(2));
        if position == 0 {
            assert_eq!(contextual, plain);
        }
    }

    contextual.enable_trainable_attention_scales()?;
    for disabled in [
        AttentionReadout { mix: 0.0, ..options },
        AttentionReadout { window: NonZeroUsize::MIN, ..options },
    ] {
        let mut session = contextual.attention_session(disabled)?;
        baseline.reset_state()?;
        for (position, token) in tokens.into_iter().enumerate() {
            assert_eq!(session.forward(token)?, baseline.forward(token)?);
            assert_eq!(session.cached_tokens(), (position + 1).min(disabled.window.get()));
        }
    }
    assert_eq!(
        greedy(&mut baseline, &tokens, 3)?,
        nerva_token::greedy_with_attention(
            &mut contextual,
            &tokens,
            3,
            AttentionReadout { mix: 0.0, ..options },
        )?,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn token_readout_normalization_matches_cpu_on_cuda() -> TokenResult<()> {
    use nerva::core::continuous::{ContinuousParams, SlowState};
    use nerva_token::ReadoutNormalization;

    let mut cpu = TokenModel::new(6, TokenConfig::default())?;
    cpu.use_continuous_backbone(ContinuousParams {
        slow: Some(SlowState { retention: 0.6, input_gain: 0.2, coupling: 0.3 }),
        ..ContinuousParams::default()
    })?;
    let gate_channel = cpu.execution().edges().synapse_ids()[0];
    cpu.use_gate_channels(&[gate_channel])?;
    let neuron = *cpu.execution().neuron_ids().last().unwrap();
    cpu.use_trainable_bias_offsets(std::collections::BTreeMap::from([(neuron, 0.02)]))?;
    cpu.use_trainable_memory_offsets(std::collections::BTreeMap::from([(neuron, 0.07)]))?;
    let initial = cpu.training_checkpoint()?;
    let mut gpu = TokenModel::from_checkpoint(&initial)?;
    gpu.use_cuda(0)?;
    let batch = [vec![1, 2, 3, 1, 4], vec![4, 1, 3]];
    for normalization in [
        ReadoutNormalization::LayerNorm { epsilon: 0.001 },
        ReadoutNormalization::RmsNorm { epsilon: 0.001 },
    ] {
        cpu.restore_training_checkpoint(&initial)?;
        cpu.use_readout_normalization(normalization)?;
        gpu.restore_training_checkpoint(&cpu.training_checkpoint()?)?;
        let reference = cpu.train_batch_through_sequence(&batch, None, None)?;
        let device = gpu.train_batch_through_sequence(&batch, None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        let reference = cpu.forward(2)?;
        let device = gpu.forward(2)?;
        for (&cpu, &gpu) in reference.logits.iter().zip(&device.logits) {
            assert!((cpu - gpu).abs() < 2e-5);
        }
        let workers = std::num::NonZeroUsize::new(2).unwrap();
        let reference = cpu.train_batch_parallel(&batch, workers, None, None)?;
        let device = gpu.train_batch_parallel(&batch, workers, None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        let reference = cpu.train_batch_through_sequence_parallel(&batch, workers, None, None)?;
        let device = gpu.train_batch_through_sequence_parallel(&batch, workers, None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        let reference = cpu.train_batch_truncated(&batch, workers, Some(workers), None, None)?;
        let device = gpu.train_batch_truncated(&batch, workers, Some(workers), None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        let reference = cpu.train_batch_checkpointed(&batch, workers, None, None)?;
        let device = gpu.train_batch_checkpointed(&batch, workers, None, None)?;
        assert!((reference.loss - device.loss).abs() < 2e-5);
        let cpu_bias = cpu.execution().continuous_bias_offsets()[&neuron];
        let gpu_bias = gpu.execution().continuous_bias_offsets()[&neuron];
        assert!((cpu_bias - gpu_bias).abs() < 2e-5);
        let cpu_memory = cpu.execution().continuous_memory_offsets()[&neuron];
        let gpu_memory = gpu.execution().continuous_memory_offsets()[&neuron];
        assert!((cpu_memory - gpu_memory).abs() < 2e-5);
        let reference = cpu.evaluate_batch_packed(&batch)?;
        let device = gpu.evaluate_batch_packed(&batch)?;
        for (reference, device) in reference.iter().zip(device) {
            assert_eq!(reference.tokens, device.tokens);
            assert!((reference.loss - device.loss).abs() < 2e-5);
        }
        for (&cpu, &gpu) in cpu.execution().edges().amplitudes().iter()
            .zip(gpu.execution().edges().amplitudes())
        {
            assert!((cpu - gpu).abs() < 2e-5);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn token_attention_training_and_streaming_match_cpu_on_cuda() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;
    use nerva_token::{AttentionReadout, ReadoutNormalization};
    use std::num::NonZeroUsize;

    let config = TokenConfig { readout_width: 4, ..TokenConfig::default() };
    let mut cpu = TokenModel::new(6, config)?;
    cpu.use_continuous_backbone(ContinuousParams::default())?;
    cpu.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
    cpu.enable_trainable_attention_scales()?;
    cpu.enable_trainable_attention_relative_bias(NonZeroUsize::new(2).unwrap())?;
    let initial = cpu.training_checkpoint()?;
    let mut gpu = TokenModel::from_checkpoint(&initial)?;
    gpu.use_cuda(0)?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.6,
        rotary_base: Some(10_000.0),
    };
    let batch = [vec![1, 2, 3, 1, 4], vec![4, 1, 3]];
    let reference = cpu.train_batch_with_attention_on_suffix(&batch, options, 1)?;
    let device = gpu.train_batch_with_attention_parallel(
        &batch, options, 1, None, NonZeroUsize::new(2).unwrap(),
    )?;
    assert!((reference.loss - device.loss).abs() < 2e-5);
    for (&cpu, &gpu) in cpu.execution().edges().amplitudes().iter()
        .zip(gpu.execution().edges().amplitudes())
    {
        assert!((cpu - gpu).abs() < 2e-5);
    }
    let mut replay = TokenModel::from_checkpoint(&initial)?;
    replay.use_cuda(0)?;
    let checkpointed = replay.train_batch_with_attention_checkpointed(
        &batch, options, 1, NonZeroUsize::new(2).unwrap(),
    )?;
    assert_eq!(reference.tokens, checkpointed.tokens);
    assert!((reference.loss - checkpointed.loss).abs() < 2e-5);
    for (&full, &replay) in cpu.execution().edges().amplitudes().iter()
        .zip(replay.execution().edges().amplitudes())
    {
        assert!((full - replay).abs() < 2e-5);
    }
    let disabled = AttentionReadout { mix: 0.0, ..options };
    let reference = cpu.train_batch_with_attention_on_suffix(&batch, disabled, 1)?;
    let device = gpu.train_batch_with_attention_parallel(
        &batch, disabled, 1, None, NonZeroUsize::new(2).unwrap(),
    )?;
    assert_eq!(reference.tokens, device.tokens);
    assert!((reference.loss - device.loss).abs() < 2e-5);
    let mut cpu = cpu.attention_session(options)?;
    let mut gpu = gpu.attention_session(options)?;
    for token in [2, 4, 1, 3] {
        let reference = cpu.forward(token)?;
        let device = gpu.forward(token)?;
        for (&cpu, &gpu) in reference.logits.iter().zip(&device.logits) {
            assert!((cpu - gpu).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn sensory_graph_can_drive_token_training_without_remapping_or_reweighting() -> TokenResult<()> {
    use nerva::{
        config::{LearningConfig, NeuronConfig, RuntimeConfig},
        core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId, continuous::ContinuousParams},
        learning::PairStdp,
        math::Position3D,
        primitives::Weight,
        runtime::Simulation,
    };

    let mut network = Network::new();
    for (id, threshold_offset) in [(7, 0.0), (19, 0.5), (42, 0.0)] {
        let mut cell = NeuronConfig::default();
        cell.threshold += threshold_offset;
        network.add_neuron(Neuron::new(
            NeuronId(id), Position3D::ORIGIN, Polarity::Excitatory, None, cell, SimTime::ZERO,
        )?)?;
    }
    for (id, source, target, weight) in [(11, 7, 19, 0.3), (29, 19, 7, 0.2), (54, 7, 42, 0.1)] {
        network.add_synapse(Synapse::new(
            SynapseId(id), NeuronId(source), NeuronId(target), Weight::new(weight)?, 10, id != 54,
        )?)?;
    }
    let mut dormant = Synapse::new(
        SynapseId(80), NeuronId(42), NeuronId(7), Weight::new(0.12)?, 10, true,
    )?;
    dormant.set_enabled(false);
    network.add_synapse(dormant)?;

    let mut sensory = Simulation::new(
        network, PairStdp::new(&LearningConfig::default()), RuntimeConfig::default(), 1.0,
    )?;
    sensory.schedule_external_input(SimTime(10), NeuronId(7), 2.0)?;
    sensory.run_until(SimTime(100))?;

    let config = TokenConfig {
        embedding_dim: 1,
        readout_width: 2,
        calibrate_readout: false,
        min_weight: 0.15,
        ..TokenConfig::default()
    };
    let mut token = TokenModel::from_network(
        6, config, sensory.network().clone(), vec![NeuronId(7)],
        vec![NeuronId(42), NeuronId(19)], ContinuousParams::default(), 0.45,
    )?;
    assert_eq!(token.execution().neuron_ids(), &[NeuronId(7), NeuronId(19), NeuronId(42)]);
    assert_eq!(token.execution().edges().synapse_ids(), &[SynapseId(11), SynapseId(29), SynapseId(54), SynapseId(80)]);
    for source in sensory.network().synapses() {
        let adopted = token.execution().network().synapse(source.id()).unwrap();
        assert_eq!((adopted.pre(), adopted.post(), adopted.weight()), (source.pre(), source.post(), source.weight()));
    }
    assert_eq!(
        token.execution().network().neuron(NeuronId(19)).unwrap().params(),
        sensory.network().neuron(NeuronId(19)).unwrap().params(),
    );
    let mut restored = TokenModel::from_checkpoint(&token.training_checkpoint()?)?;
    assert_eq!(token.forward(2)?, restored.forward(2)?);
    let batch = [vec![1, 2, 3]];
    assert_eq!(
        token.train_batch_through_sequence(&batch, None, None)?,
        restored.train_batch_through_sequence(&batch, None, None)?,
    );
    let fixed = token.execution().network().synapse(SynapseId(54)).unwrap();
    assert!(!fixed.is_plastic());
    assert_eq!(fixed.weight().get(), 0.1);

    let params = ContinuousParams { memory: 0.1, ..ContinuousParams::default() };
    let original = token.execution().edges().clone();
    let error = token.calibrate_continuous_with_auto_scale(params, 0.45, 0.19).unwrap_err();
    assert!(error.to_string().contains("zero plastic weights"));
    assert_eq!(token.execution().edges(), &original);
    let (bounds, _) = token.calibrate_continuous_with_auto_scale(params, 0.45, 0.25)?;
    assert!((bounds.contraction_factor.unwrap() - 0.25).abs() < 1e-5);
    assert_eq!(token.execution().network().synapse(SynapseId(54)).unwrap().weight().get(), 0.1);
    assert!(token.execution().network().synapse(SynapseId(11)).unwrap().weight().get() < 0.2);
    let dormant = token.execution().network().synapse(SynapseId(80)).unwrap();
    assert!(!dormant.is_enabled());
    assert_eq!(dormant.weight().get(), 0.12);
    Ok(())
}

#[test]
fn gate_channels_survive_token_calibration_and_parallel_training() -> TokenResult<()> {
    use nerva::{core::{SynapseId, continuous::ContinuousParams}, runtime::iterative::SignalChannel};

    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let id = model.execution().edges().synapse_ids()[0];
    let fixed = model.execution().network().synapse(id).unwrap().weight();
    model.use_gate_channels(&[id])?;
    assert!(model.use_gate_channels(&[SynapseId(u64::MAX)]).is_err());
    let params = ContinuousParams { memory: 0.1, ..ContinuousParams::default() };
    model.use_continuous_backbone(params)?;
    model.calibrate_continuous_backbone(params, 0.45, 0.75)?;
    assert_eq!(model.execution().edges().channels()[0], SignalChannel::Gate);
    assert_eq!(model.execution().network().synapse(id).unwrap().weight(), fixed);

    let mut serial = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    let batch = [vec![1, 2, 4], vec![3, 5]];
    let workers = std::num::NonZeroUsize::new(2).unwrap();
    let expected = serial.train_batch(&batch)?;
    let actual = model.train_batch_parallel(&batch, workers, None, None)?;
    assert!((actual.loss - expected.loss).abs() < 1e-6);
    assert_eq!(model.execution().channel_overrides().get(&id), Some(&SignalChannel::Gate));
    assert_eq!(model.execution().network().synapse(id).unwrap().weight(), fixed);
    for (sequence, report) in batch.iter().zip(model.evaluate_batch_packed(&batch)?) {
        assert_eq!(report, model.evaluate(sequence)?);
    }
    Ok(())
}

#[test]
fn embedding_drive_override_replays_through_a_checkpoint() -> TokenResult<()> {
    let mut model = TokenModel::new(6, TokenConfig::default())?;
    let scale = model.embedding_scale() * 4.0;
    assert!(model.use_embedding_scale(0.0).is_err());
    model.use_embedding_scale(scale)?;
    let mut restored = TokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(restored.embedding_scale(), scale);
    assert_eq!(restored.forward(1)?, model.forward(1)?);
    Ok(())
}

#[test]
fn token_training_updates_selected_offsets_and_freezes_shared_parameters() -> TokenResult<()> {
    use std::{collections::BTreeMap, num::NonZeroUsize};

    use nerva::core::continuous::ContinuousParams;

    let mut trained = TokenModel::new(6, TokenConfig::default())?;
    trained.use_continuous_backbone(ContinuousParams { bias: 0.03, memory: 0.2, ..ContinuousParams::default() })?;
    let chosen = trained.execution().neuron_ids()[trained.execution().neuron_ids().len() - 1];
    let initial = BTreeMap::from([(chosen, 0.04)]);
    trained.use_trainable_bias_offsets(initial.clone())?;
    trained.use_trainable_memory_offsets(initial.clone())?;
    let mut parallel = TokenModel::from_checkpoint(&trained.training_checkpoint()?)?;
    assert_eq!(parallel.execution().continuous_bias_offsets(), &initial);
    let batch = [vec![1, 2, 3, 5], vec![3, 2, 4]];
    let reference = trained.train_batch(&batch)?;
    let alternate = parallel.train_batch_parallel(&batch, NonZeroUsize::new(2).unwrap(), None, None)?;
    assert!((reference.loss - alternate.loss).abs() < 1e-6);
    let offsets = trained.execution().continuous_bias_offsets();
    assert_eq!(offsets.len(), 1);
    assert_ne!(offsets[&chosen], initial[&chosen]);
    assert!((offsets[&chosen] - parallel.execution().continuous_bias_offsets()[&chosen]).abs() < 1e-7);
    assert_eq!(trained.execution().continuous_params().unwrap().bias, 0.03);
    assert_eq!(trained.execution().continuous_params().unwrap().memory, 0.2);
    let memory = trained.execution().continuous_memory_offsets();
    assert_eq!(memory.len(), 1);
    assert_ne!(memory[&chosen], initial[&chosen]);
    assert!((memory[&chosen] - parallel.execution().continuous_memory_offsets()[&chosen]).abs() < 1e-7);
    let mut restored = TokenModel::from_checkpoint(&trained.training_checkpoint()?)?;
    assert_eq!(trained.forward(2)?, restored.forward(2)?);
    Ok(())
}

#[test]
fn parallel_sequence_bptt_matches_serial_with_unequal_lengths_and_slow_state() -> TokenResult<()> {
    use std::num::NonZeroUsize;
    use nerva::core::continuous::{ContinuousParams, SlowState};

    let mut serial = TokenModel::new(6, TokenConfig::default())?;
    serial.use_continuous_backbone(ContinuousParams {
        memory: 0.3,
        slow: Some(SlowState { retention: 0.7, input_gain: 0.5, coupling: 0.4 }),
        ..ContinuousParams::default()
    })?;
    let mut parallel = TokenModel::from_checkpoint(&serial.training_checkpoint()?)?;
    let batch = [vec![1, 2, 4], vec![3, 5], vec![2, 3, 4, 5, 1, 0]];
    let expected = serial.train_batch_through_sequence(&batch, None, None)?;
    let actual = parallel.train_batch_through_sequence_parallel(
        &batch, NonZeroUsize::new(2).unwrap(), None, None,
    )?;
    assert_eq!(expected.tokens, actual.tokens);
    assert!((expected.loss - actual.loss).abs() < 1e-6);
    for (a, b) in serial.forward(2)?.logits.iter().zip(parallel.forward(2)?.logits) {
        assert!((a - b).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn truncated_bptt_bounds_credit_assignment_without_resetting_forward_state() -> TokenResult<()> {
    use std::num::NonZeroUsize;
    use nerva::core::continuous::{ContinuousParams, SlowState};

    let mut full = TokenModel::new(6, TokenConfig::default())?;
    full.use_continuous_backbone(ContinuousParams {
        memory: 0.3,
        slow: Some(SlowState { retention: 0.7, input_gain: 0.5, coupling: 0.4 }),
        ..ContinuousParams::default()
    })?;
    let initial = full.training_checkpoint()?;
    let mut local = TokenModel::from_checkpoint(&initial)?;
    let mut single = TokenModel::from_checkpoint(&initial)?;
    let mut wide = TokenModel::from_checkpoint(&initial)?;
    let mut narrow = TokenModel::from_checkpoint(&initial)?;
    let mut parallel = TokenModel::from_checkpoint(&initial)?;
    let batch = [vec![1, 2, 4], vec![3, 5], vec![2, 3, 4, 5, 1, 0]];
    let expected = full.train_batch_through_sequence(&batch, None, None)?;
    assert_eq!(
        wide.train_batch_truncated(&batch, NonZeroUsize::new(5).unwrap(), None, None, None)?,
        expected,
    );
    assert_eq!(
        single.train_batch_truncated(&batch, NonZeroUsize::MIN, None, None, None)?,
        local.train_batch(&batch)?,
    );
    let window = NonZeroUsize::new(2).unwrap();
    let truncated = narrow.train_batch_truncated(&batch, window, None, None, None)?;
    assert_eq!(truncated, expected);
    let concurrent = parallel.train_batch_truncated(&batch, window, Some(window), None, None)?;
    assert!((concurrent.loss - truncated.loss).abs() < 1e-6);
    assert_eq!(full.forward(2)?, wide.forward(2)?);
    assert_eq!(local.forward(2)?, single.forward(2)?);
    assert_ne!(narrow.execution().continuous_params(), full.execution().continuous_params());
    for (a, b) in narrow.forward(2)?.logits.iter().zip(parallel.forward(2)?.logits) {
        assert!((a - b).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn checkpointed_bptt_replays_stochastic_sequence_and_keeps_boundary_gradients() -> TokenResult<()> {
    use std::{collections::BTreeMap, num::NonZeroUsize};

    use nerva::core::{
        continuous::{ContinuousParams, SlowState},
        stochastic::{AdditiveNoise, NoiseDistribution},
    };
    use nerva_token::ReadoutNormalization;

    let mut full = TokenModel::new(6, TokenConfig::default())?;
    full.use_continuous_backbone(ContinuousParams {
        memory: 0.3,
        slow: Some(SlowState { retention: 0.7, input_gain: 0.5, coupling: 0.4 }),
        noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.02 }),
        ..ContinuousParams::default()
    })?;
    full.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
    let id = *full.readout_ids().last().unwrap();
    full.use_trainable_bias_offsets(BTreeMap::from([(id, 0.03)]))?;
    full.use_trainable_memory_offsets(BTreeMap::from([(id, 0.06)]))?;
    let mut replay = TokenModel::from_checkpoint(&full.training_checkpoint()?)?;
    let batch = [vec![1, 2, 4], vec![3, 5], vec![2, 3, 4, 5, 1, 0]];
    let segment = NonZeroUsize::new(2).unwrap();
    for _ in 0..2 {
        assert_eq!(
            full.train_batch_through_sequence(&batch, None, None)?,
            replay.train_batch_checkpointed(&batch, segment, None, None)?,
        );
        assert_eq!(full.execution().continuous_params(), replay.execution().continuous_params());
        assert_eq!(full.execution().edges(), replay.execution().edges());
        assert_eq!(full.execution().continuous_bias_offsets(), replay.execution().continuous_bias_offsets());
        assert_eq!(full.execution().continuous_memory_offsets(), replay.execution().continuous_memory_offsets());
        assert_eq!(full.execution().noise_stream_state(), replay.execution().noise_stream_state());
        assert_eq!(full.forward(2)?, replay.forward(2)?);
    }
    Ok(())
}

#[test]
fn checkpointed_attention_preserves_prefix_and_stochastic_replay_gradients() -> TokenResult<()> {
    use nerva::core::{
        continuous::ContinuousParams,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };
    use nerva_token::{AttentionReadout, ReadoutNormalization};
    use std::num::NonZeroUsize;

    let mut full = TokenModel::new(6, TokenConfig { readout_width: 4, ..TokenConfig::default() })?;
    full.use_continuous_backbone(ContinuousParams {
        memory: 0.1,
        noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.02 }),
        ..ContinuousParams::default()
    })?;
    full.use_readout_normalization(ReadoutNormalization::LayerNorm { epsilon: 0.001 })?;
    full.enable_trainable_attention_scales()?;
    full.initialize_attention_relative_bias(vec![0.1, -0.2, 0.3])?;
    let initial = full.training_checkpoint()?;
    let batch = [vec![1, 2, 4, 3], vec![2, 3, 4, 5, 1, 0]];
    let options = AttentionReadout {
        window: NonZeroUsize::new(4).unwrap(),
        mix: 0.6,
        rotary_base: Some(10_000.0),
    };
    for options in [options, AttentionReadout { mix: 0.0, ..options }] {
        full.restore_training_checkpoint(&initial)?;
        let mut replay = TokenModel::from_checkpoint(&initial)?;
        for segment in [1, 2, 8] {
            let expected = full.train_batch_with_attention_on_suffix(&batch, options, 2)?;
            let actual = replay.train_batch_with_attention_checkpointed(
                &batch, options, 2, NonZeroUsize::new(segment).unwrap(),
            )?;
            assert_eq!(actual.tokens, expected.tokens);
            assert_eq!(actual.spikes, expected.spikes);
            assert!((actual.loss - expected.loss).abs() < 1e-6);
            let full_edges = full.execution().edges();
            let replay_edges = replay.execution().edges();
            assert_eq!(full_edges.synapse_ids(), replay_edges.synapse_ids());
            for (&full, &replay) in full_edges.amplitudes().iter().zip(replay_edges.amplitudes()) {
                assert!((full - replay).abs() < 1e-6);
            }
            assert_eq!(full.execution().noise_stream_state(), replay.execution().noise_stream_state());
            for (&full, &replay) in full.attention_relative_bias().iter().zip(replay.attention_relative_bias()) {
                assert!((full - replay).abs() < 1e-6);
            }
        }
        let mut a = full.attention_session(options)?;
        let mut b = replay.attention_session(options)?;
        for token in [2, 3, 4, 5] {
            let expected = a.forward(token)?;
            let actual = b.forward(token)?;
            for (&expected, &actual) in expected.logits.iter().zip(&actual.logits) {
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn synapse_budget_bounds_activity_without_using_the_rounded_readout() -> TokenResult<()> {
    use nerva::core::continuous::ContinuousParams;

    let mut trained = TokenModel::new(6, TokenConfig::default())?;
    trained.use_continuous_backbone(ContinuousParams::default())?;
    trained.train_batch_through_sequence(&[vec![1, 2, 1, 3]], None, None)?;
    let (mut rounded, _) = trained.inference_with_rounded_synapses()?;
    let bound = trained.synapse_perturbation_bounds(&rounded, 1.0)?;
    assert!(bound.input_difference > 0.0);
    assert_eq!(trained.synapse_perturbation_bounds(&trained, 1.0)?.step_difference, 0.0);
    let probe = trained.synapse_perturbation_probe(&rounded, 1.0)?;
    let mut error = 0.0;
    let mut probed = 0.0;
    let mut coordinates = probe.equal_initial_coordinates();
    for token in [1, 3, 2, 1] {
        let (a, next) = trained.forward_with_coordinate_probe(
            token, &probe, probed, &mut coordinates,
        )?;
        probed = next;
        let b = rounded.forward(token)?;
        assert_eq!(a.steps, b.steps);
        error = bound.error_after(error, u64::from(a.steps));
        let feature_budget = trained.centered_readout_error_bounds(&coordinates)?;
        for ((&a, &b), bound) in a.features.iter().zip(&b.features).zip(feature_budget) {
            assert!((f64::from(a) - f64::from(b)).abs() <= bound + 1e-6);
        }
        for ((&a, &b), &coordinate) in trained.execution().outputs().iter()
            .zip(rounded.execution().outputs()).zip(coordinates.activity())
        {
            let observed = (f64::from(a) - f64::from(b)).abs();
            assert!(observed <= error + 1e-6);
            assert!(observed <= probed + 1e-6);
            assert!(observed <= coordinate + 1e-6);
        }
    }
    rounded.use_embedding_scale(rounded.embedding_scale() * 1.5)?;
    assert!(trained.synapse_perturbation_bounds(&rounded, 1.0).is_err());
    Ok(())
}
