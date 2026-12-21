#![cfg(feature = "checkpoint")]

use std::{fs, path::PathBuf};

use nerva::{
    core::{
        continuous::ContinuousParams,
        stochastic::{AdditiveNoise, NoiseDistribution},
    },
    primitives::Weight,
    training::{GradientGrowth, PhaseBudgets, PhaseScheduler, TransitionConfig},
};
use nerva_token::{
    TokenConfig, TokenModel, TokenResult, Tokenizer, export_model, export_model_with_quantized_synapses, greedy, load_exported_model,
    load_training_file, save_training_file,
};

struct TestFiles(PathBuf);

impl TestFiles {
    fn new() -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "nerva-token-archive-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for TestFiles {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn subword_archive_restores_training_and_inference_token_ids() -> TokenResult<()> {
    let files = TestFiles::new()?;
    let training = files.0.join("subword-training.nt");
    let inference = files.0.join("subword-inference.nt");
    let tokenizer = Tokenizer::train_bpe("abc ", &["abc abc abc", "abc abc cab"], 4)?;
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    let batch = [tokenizer.encode("abc abc abc cab")?];
    assert!(batch[0].len() >= 2 && batch[0].len() < "abc abc abc cab".len());
    model.train_batch(&batch)?;
    save_training_file(&model, &tokenizer, &training)?;
    export_model_with_quantized_synapses(&model, &tokenizer, &inference)?;
    let (mut restored, restored_tokenizer) = load_training_file(&training)?;
    let (mut exported, exported_tokenizer) = load_exported_model(&inference)?;
    assert_eq!(restored_tokenizer, tokenizer);
    assert_eq!(exported_tokenizer, tokenizer);
    assert_eq!(exported_tokenizer.decode(&batch[0])?, "abc abc abc cab");
    assert_eq!(model.train_batch(&batch)?, restored.train_batch(&batch)?);
    let prompt = exported_tokenizer.encode("abc ")?;
    assert_eq!(greedy(&mut exported, &prompt, 4)?.len(), prompt.len() + 4);
    assert!(exported.train_batch(&batch).is_err());
    Ok(())
}

#[test]
fn width_scaled_head_preserves_features_and_replays_after_archive_restore() -> TokenResult<()> {
    use std::num::NonZeroUsize;

    let files = TestFiles::new()?;
    let tokenizer = Tokenizer::from_text("abc ");
    let size = nerva_token::ModelSize {
        neurons: 40,
        layers: 4,
        degree: 4,
        steps: 2,
        context_length: 8,
        vocabulary_size: tokenizer.vocab_size() as u64,
    };
    let defaults = TokenConfig::default();
    let mut baseline = TokenModel::from_size(size)?.into_model();
    let width = baseline.config().readout_width;
    let mut scaled = TokenModel::from_size_with_width_scaled_head(
        size,
        defaults.seed,
        defaults.backbone_learning_rate,
        defaults.head_learning_rate,
        NonZeroUsize::new(width * 4).unwrap(),
    )?.into_model();
    let before = baseline.forward(0)?;
    let after = scaled.forward(0)?;
    assert_eq!(before.features, after.features);
    assert!(before.logits.iter().any(|logit| *logit != 0.0));
    for (before, after) in before.logits.iter().zip(after.logits) {
        assert_eq!(2.0 * before, after);
    }

    let batch = [tokenizer.encode("abc abc")?];
    scaled.train_batch(&batch)?;
    let path = files.0.join("scaled-head.nt");
    save_training_file(&scaled, &tokenizer, &path)?;
    let (mut restored, vocabulary) = load_training_file(&path)?;
    assert_eq!(vocabulary, tokenizer);
    assert_eq!(scaled.train_batch(&batch)?, restored.train_batch(&batch)?);
    Ok(())
}

#[test]
fn archive_resumes_grown_stochastic_training_and_exports_inference() -> TokenResult<()> {
    let files = TestFiles::new()?;
    let training = files.0.join("training.nt");
    let export = files.0.join("inference.nt");
    let tokenizer = Tokenizer::from_text("nérva α");
    let mut original = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    original.use_continuous_backbone(ContinuousParams {
        memory: 0.2,
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.01,
        }),
        ..ContinuousParams::default()
    })?;
    original.use_phase_scheduler(PhaseScheduler::new(TransitionConfig::default())?);
    let batch = [tokenizer.encode("nérva αra")?];
    let neurons = original.execution().network().neuron_count();
    original.train_batch_with_growth(
        &batch,
        GradientGrowth {
            minimum_descent: 0.0,
            max_neurons: neurons + 1,
            initial_weight: Weight::new(0.01)?,
        },
    )?;
    assert_eq!(original.execution().network().neuron_count(), neurons + 1);
    original.observe_training_quality(-0.2, PhaseBudgets::default())?;
    save_training_file(&original, &tokenizer, &training)?;
    export_model(&original, &tokenizer, &export)?;

    let (mut restored, vocabulary) = load_training_file(&training)?;
    assert_eq!(vocabulary, tokenizer);
    assert_eq!(original.phase_scheduler(), restored.phase_scheduler());
    assert_eq!(
        original.execution().neuron_ids(),
        restored.execution().neuron_ids()
    );
    assert_eq!(original.train_batch(&batch)?, restored.train_batch(&batch)?);
    assert_eq!(original.forward(2)?, restored.forward(2)?);

    let (mut exported, vocabulary) = load_exported_model(&export)?;
    let (mut reference, _) = load_training_file(&training)?;
    assert_eq!(vocabulary, tokenizer);
    let prompt = vocabulary.encode("né")?;
    assert_eq!(
        greedy(&mut exported, &prompt, 10)?,
        greedy(&mut reference, &prompt, 10)?
    );
    assert!(exported.train_batch(&batch).is_err());
    assert!(load_training_file(&export).is_err());
    assert!(load_exported_model(&training).is_err());

    save_training_file(&restored, &tokenizer, &training)?;
    let (mut updated, _) = load_training_file(&training)?;
    restored.reset_state()?;
    assert_eq!(restored.forward(0)?, updated.forward(0)?);
    Ok(())
}

#[test]
fn archive_rejects_bad_versions_trailing_bytes_and_incompatible_vocabulary() -> TokenResult<()> {
    let files = TestFiles::new()?;
    let path = files.0.join("training.nt");
    let tokenizer = Tokenizer::from_text("abc");
    let model = TokenModel::new(3, TokenConfig::default())?;
    save_training_file(&model, &tokenizer, &path)?;
    assert!(save_training_file(&model, &Tokenizer::from_text("ab"), &path).is_err());
    let original = fs::read(&path)?;
    let mut bytes = original.clone();
    bytes[8..10].copy_from_slice(&99_u16.to_le_bytes());
    fs::write(&path, bytes)?;
    assert!(
        load_training_file(&path)
            .err()
            .unwrap()
            .to_string()
            .contains("version 99")
    );
    fs::write(&path, &original[..original.len() - 3])?;
    assert!(load_training_file(&path).is_err());
    let mut bytes = original;
    bytes.push(0);
    fs::write(&path, bytes)?;
    assert!(load_training_file(&path).is_err());
    Ok(())
}

#[test]
fn quantized_export_preserves_compact_matrices_and_replays_predictions() -> TokenResult<()> {
    let files = TestFiles::new()?;
    let plain_file = files.0.join("float.nt");
    let int8_file = files.0.join("int8.nt");
    let tokenizer = Tokenizer::from_text("nérva α");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        memory: 0.2,
        ..ContinuousParams::default()
    })?;
    let sentence = tokenizer.encode("nérva αra")?;
    for _ in 0..15 {
        model.train_sequence(&sentence)?;
    }
    let reference = model.evaluate(&sentence)?.loss;
    export_model(&model, &tokenizer, &plain_file)?;

    let bytes = model.quantize_inference()?;
    assert!(bytes.int8_bytes < bytes.fp32_bytes / 2);
    let loss = model.evaluate(&sentence)?.loss;
    println!(
        "INT8 matrix storage {} -> {} bytes; loss {reference:.6} -> {loss:.6}",
        bytes.fp32_bytes, bytes.int8_bytes
    );
    assert!((loss - reference).abs() < 0.02);
    export_model(&model, &tokenizer, &int8_file)?;
    assert!(fs::metadata(&int8_file)?.len() < fs::metadata(&plain_file)?.len());

    let (mut restored, vocabulary) = load_exported_model(&int8_file)?;
    assert_eq!(vocabulary, tokenizer);
    assert_eq!(restored.quantization_report(), Some(bytes));
    assert_eq!(restored.evaluate(&sentence)?.loss, loss);
    let prompt = tokenizer.encode("né")?;
    assert_eq!(
        greedy(&mut model, &prompt, 10)?,
        greedy(&mut restored, &prompt, 10)?
    );
    assert!(restored.training_checkpoint().is_err());
    assert!(load_training_file(&int8_file).is_err());
    Ok(())
}

#[test]
fn adaptive_step_policy_survives_training_and_quantized_inference_archives() -> TokenResult<()> {
    use nerva::runtime::iterative::HaltingConfig;

    let files = TestFiles::new()?;
    let training = files.0.join("adaptive-training.nt");
    let export = files.0.join("adaptive-int8.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let config = TokenConfig { steps: 4, ..TokenConfig::default() };
    let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let policy = HaltingConfig::convergence(2, 4, f32::MAX);
    model.use_halting(policy)?;
    save_training_file(&model, &tokenizer, &training)?;
    let (mut resumed, _) = load_training_file(&training)?;
    assert_eq!(resumed.execution().config().halting, policy);
    assert_eq!(resumed.forward(0)?.steps, 2);

    model.enter_inference();
    model.quantize_inference()?;
    export_model(&model, &tokenizer, &export)?;
    let (mut inference, _) = load_exported_model(&export)?;
    assert_eq!(inference.execution().config().halting, policy);
    assert_eq!(inference.forward(0)?, model.forward(0)?);
    Ok(())
}

#[test]
fn normalized_readout_round_trips_with_adaptive_halting() -> TokenResult<()> {
    use nerva::runtime::iterative::HaltingConfig;
    use nerva_token::ReadoutNormalization;

    let files = TestFiles::new()?;
    let training = files.0.join("normalized-training.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let config = TokenConfig { steps: 4, ..TokenConfig::default() };
    let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let policy = HaltingConfig::convergence(2, 4, f32::MAX);
    model.use_halting(policy)?;
    model.use_readout_normalization(ReadoutNormalization::RmsNorm { epsilon: 1e-5 })?;
    save_training_file(&model, &tokenizer, &training)?;
    let (mut resumed, _) = load_training_file(&training)?;
    assert_eq!(resumed.execution().config().halting, policy);
    assert_eq!(resumed.forward(0)?, model.forward(0)?);
    let batch = [tokenizer.encode("nervan")?];
    assert_eq!(resumed.train_batch(&batch)?, model.train_batch(&batch)?);

    let export = files.0.join("normalized-int8.nt");
    model.enter_inference();
    model.quantize_inference()?;
    export_model(&model, &tokenizer, &export)?;
    let (mut inference, _) = load_exported_model(&export)?;
    assert_eq!(inference.execution().config().halting, policy);
    assert_eq!(inference.forward(0)?, model.forward(0)?);
    Ok(())
}

#[test]
fn exported_gate_channels_replay_after_loading() -> TokenResult<()> {
    use nerva::runtime::iterative::SignalChannel;

    let files = TestFiles::new()?;
    let export = files.0.join("gate-readout.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let gate = model.execution().edges().synapse_ids()[0];
    model.use_gate_channels(&[gate])?;
    export_model(&model, &tokenizer, &export)?;
    let (mut restored, _) = load_exported_model(&export)?;
    assert_eq!(restored.execution().channel_overrides().get(&gate), Some(&SignalChannel::Gate));
    assert_eq!(restored.forward(0)?, model.forward(0)?);
    Ok(())
}

#[test]
fn learned_bias_offsets_replay_after_archive_restore() -> TokenResult<()> {
    use std::collections::BTreeMap;

    let files = TestFiles::new()?;
    let path = files.0.join("individual-bias.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let id = *model.execution().neuron_ids().last().unwrap();
    model.use_trainable_bias_offsets(BTreeMap::from([(id, 0.05)]))?;
    let batch = [tokenizer.encode("nervan")?];
    model.train_batch_through_sequence(&batch, None, None)?;
    save_training_file(&model, &tokenizer, &path)?;
    let (mut restored, _) = load_training_file(&path)?;
    assert_eq!(restored.execution().continuous_bias_offsets(), model.execution().continuous_bias_offsets());
    assert_eq!(
        model.train_batch_through_sequence(&batch, None, None)?,
        restored.train_batch_through_sequence(&batch, None, None)?,
    );
    Ok(())
}

#[test]
fn memory_and_bias_offsets_round_trip_together() -> TokenResult<()> {
    use std::collections::BTreeMap;

    let files = TestFiles::new()?;
    let path = files.0.join("individual-cell.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    let id = *model.execution().neuron_ids().last().unwrap();
    model.use_trainable_memory_offsets(BTreeMap::from([(id, 0.1)]))?;
    model.use_trainable_bias_offsets(BTreeMap::from([(id, -0.02)]))?;
    save_training_file(&model, &tokenizer, &path)?;
    let (mut restored, _) = load_training_file(&path)?;
    assert_eq!(restored.execution().continuous_memory_offsets(), model.execution().continuous_memory_offsets());
    assert_eq!(restored.execution().continuous_bias_offsets(), model.execution().continuous_bias_offsets());
    assert_eq!(restored.forward(0)?, model.forward(0)?);
    Ok(())
}


#[test]
fn learned_attention_replays_after_training_and_quantized_archive_restore() -> TokenResult<()> {
    use nerva_token::AttentionReadout;
    use std::num::NonZeroUsize;

    let files = TestFiles::new()?;
    let training = files.0.join("attention-training.nt");
    let inference = files.0.join("attention-inference.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let config = TokenConfig { readout_width: 4, ..TokenConfig::default() };
    let mut model = TokenModel::new(tokenizer.vocab_size(), config)?;
    model.use_continuous_backbone(ContinuousParams::default())?;
    model.enable_trainable_attention_scales()?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(4).unwrap(),
        mix: 0.8,
        rotary_base: Some(10_000.0),
    };
    let batch = [vec![1, 2, 1, 3, 4]];
    model.train_batch_with_attention(&batch, options)?;
    save_training_file(&model, &tokenizer, &training)?;
    let (mut restored, _) = load_training_file(&training)?;
    assert_eq!(
        model.train_batch_with_attention(&batch, options)?,
        restored.train_batch_with_attention(&batch, options)?,
    );
    model.enable_trainable_attention_relative_bias(NonZeroUsize::new(3).unwrap())?;
    model.train_batch_with_attention(&batch, options)?;
    save_training_file(&model, &tokenizer, &training)?;
    let (mut restored, _) = load_training_file(&training)?;
    assert_eq!(
        model.train_batch_with_attention(&batch, options)?,
        restored.train_batch_with_attention(&batch, options)?,
    );
    model.quantize_inference()?;
    export_model(&model, &tokenizer, &inference)?;
    let (mut loaded, _) = load_exported_model(&inference)?;
    let mut expected = model.attention_session(options)?;
    let mut actual = loaded.attention_session(options)?;
    for token in [1, 2, 3, 4, 1, 2] {
        assert_eq!(expected.forward(token)?, actual.forward(token)?);
    }
    Ok(())
}

#[test]
fn rounded_synapse_inference_preserves_ids_and_round_trips() -> TokenResult<()> {
    let files = TestFiles::new()?;
    let path = files.0.join("rounded-synapses.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let config = TokenConfig {
        embedding_dim: 4,
        hidden_width: 4,
        readout_width: 4,
        ..TokenConfig::default()
    };
    let mut trained = TokenModel::new(tokenizer.vocab_size(), config)?;
    trained.use_continuous_backbone(ContinuousParams::default())?;
    trained.train_batch_through_sequence(&[vec![1, 2, 1, 3]], None, None)?;
    let amplitudes = trained.execution().edges().amplitudes().to_vec();
    let (mut rounded, report) = trained.inference_with_rounded_synapses()?;
    assert_eq!(rounded.execution().edges().synapse_ids(), trained.execution().edges().synapse_ids());
    assert_eq!(rounded.execution().edges().neuron_ids(), trained.execution().edges().neuron_ids());
    assert_eq!(rounded.execution().edges().channels(), trained.execution().edges().channels());
    assert_eq!(trained.execution().edges().amplitudes(), amplitudes);
    assert_ne!(rounded.execution().edges().amplitudes(), amplitudes);
    assert_eq!(report.fp32_bytes, amplitudes.len() * size_of::<f32>());
    assert!(report.int8_bytes < report.fp32_bytes);
    export_model(&rounded, &tokenizer, &path)?;
    let (mut loaded, _) = load_exported_model(&path)?;
    assert_eq!(rounded.execution().edges(), loaded.execution().edges());
    for token in [1, 3, 2, 1] {
        assert_eq!(rounded.forward(token)?, loaded.forward(token)?);
    }
    Ok(())
}


#[test]
fn compressed_synapse_archive_shrinks_and_preserves_rounded_predictions() -> TokenResult<()> {
    use nerva_token::{
        AttentionReadout, export_model_with_quantized_synapses, load_exported_model_with_expanded_synapses,
    };
    use std::num::NonZeroUsize;

    let files = TestFiles::new()?;
    let uncompressed = files.0.join("plain.nt");
    let compressed = files.0.join("compressed.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let mut trained = TokenModel::new(
        tokenizer.vocab_size(), TokenConfig { readout_width: 4, ..TokenConfig::default() },
    )?;
    trained.use_continuous_backbone(ContinuousParams::default())?;
    trained.initialize_attention_relative_bias(vec![0.1, -0.2, 0.3])?;
    trained.train_batch_through_sequence(&[vec![1, 2, 1, 3]], None, None)?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(4).unwrap(), mix: 0.8, rotary_base: Some(10_000.0),
    };

    for quantize_host in [false, true] {
        if quantize_host {
            trained.quantize_inference()?;
        }
        let (mut reference, _) = trained.inference_with_rounded_synapses()?;
        export_model(&reference, &tokenizer, &uncompressed)?;
        export_model_with_quantized_synapses(&trained, &tokenizer, &compressed)?;
        assert!(fs::metadata(&compressed)?.len() < fs::metadata(&uncompressed)?.len());
        assert!(load_training_file(&compressed).is_err());
        let (mut loaded, _) = load_exported_model(&compressed)?;
        assert_eq!(loaded.execution().edges(), reference.execution().edges());
        let storage = loaded.execution().edges().amplitude_storage_bytes();
        assert_eq!(storage, reference.execution().edges().len()
            + reference.execution().edges().rows() * size_of::<f32>());
        assert!(storage < reference.execution().edges().amplitude_storage_bytes());
        assert_eq!(loaded.attention_relative_bias(), reference.attention_relative_bias());
        let (mut expanded, vocabulary) = load_exported_model_with_expanded_synapses(&compressed)?;
        assert_eq!(vocabulary, tokenizer);
        assert_eq!(expanded.execution().edges().amplitude_storage_bytes(),
                   reference.execution().edges().amplitude_storage_bytes());
        assert_eq!(expanded.quantization_report(), loaded.quantization_report());
        let prompt = [1, 3];
        assert_eq!(
            expanded.greedy_declarative(&prompt, 8, None)?,
            loaded.greedy_declarative(&prompt, 8, None)?
        );
        {
            let mut reference = reference.attention_session(options)?;
            let mut loaded = loaded.attention_session(options)?;
            let mut expanded = expanded.attention_session(options)?;
            for token in [1, 3, 2, 1] {
                let expected = reference.forward(token)?;
                assert_eq!(expected, loaded.forward(token)?);
                assert_eq!(expected, expanded.forward(token)?);
            }
        }
        assert_eq!(storage, loaded.execution().edges().amplitude_storage_bytes());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored"]
fn compact_synapse_archive_matches_dense_cuda_inference() -> TokenResult<()> {
    use nerva::core::{continuous::SlowState, gated::UpdateGate};
    use nerva_token::export_model_with_quantized_synapses;
    use std::collections::BTreeMap;

    let files = TestFiles::new()?;
    let path = files.0.join("compact-cuda.nt");
    let tokenizer = Tokenizer::from_text("nerva");
    let mut trained = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    trained.use_continuous_backbone(ContinuousParams {
        gate: Some(UpdateGate { recurrent: 0.1, input: 0.2, bias: -0.2 }),
        slow: Some(SlowState { retention: 0.75, input_gain: 0.4, coupling: 0.2 }),
        noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.01 }),
        ..ContinuousParams::default()
    })?;
    let id = trained.readout_ids()[0];
    trained.use_trainable_bias_offsets(BTreeMap::from([(id, 0.05)]))?;
    trained.use_trainable_memory_offsets(BTreeMap::from([(id, 0.07)]))?;
    trained.train_batch_through_sequence(&[vec![1, 2, 1, 3]], None, None)?;
    export_model_with_quantized_synapses(&trained, &tokenizer, &path)?;
    let (mut reference, _) = trained.inference_with_rounded_synapses()?;
    let (mut compact, _) = load_exported_model(&path)?;
    reference.use_cuda(0)?;
    compact.use_cuda_with_compact_synapse_aggregation(0)?;
    let storage = compact.execution().edges().amplitude_storage_bytes();
    assert!(storage < reference.execution().edges().amplitude_storage_bytes());
    for token in [1, 3, 2, 1, 4] {
        assert_eq!(compact.forward(token)?, reference.forward(token)?);
    }
    assert_eq!(storage, compact.execution().edges().amplitude_storage_bytes());
    Ok(())
}

#[test]
fn declarative_export_restores_nested_readout_and_frozen_predictions() -> TokenResult<()> {
    use nerva_token::{
        AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, AttentionReadout,
        DeclarativeReadout, DiscardedMassBudget, MultiScaleReadout, WindowAttentionSelection,
        export_declarative_model, export_declarative_model_with_quantized_synapses,
        load_declarative_model,
    };
    use std::num::NonZeroUsize;

    let files = TestFiles::new()?;
    let path = files.0.join("declarative.nt");
    let compact_path = files.0.join("declarative-compact.nt");
    let tokenizer = Tokenizer::from_text("abcdef");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.02,
        }),
        ..ContinuousParams::default()
    })?;
    model.initialize_attention_relative_bias(vec![0.1, -0.02])?;
    let readout = DeclarativeReadout::Cascade(vec![
        DeclarativeReadout::Conditional {
            min_rms: 0.2,
            when_high: Box::new(DeclarativeReadout::Attention {
                options: AttentionReadout {
                    window: NonZeroUsize::new(3).unwrap(),
                    mix: 0.4,
                    rotary_base: Some(10_000.0),
                },
                selection: WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.25).unwrap()),
            }),
            when_low: Box::new(DeclarativeReadout::Backbone),
        },
        DeclarativeReadout::SoftGate {
            rms_center: 0.7,
            rms_width: 0.15,
            when_high: Box::new(DeclarativeReadout::MultiScale(MultiScaleReadout {
                retentions: vec![0.3, 0.85],
                mix: 0.5,
            })),
            when_low: Box::new(DeclarativeReadout::Parallel {
                left: Box::new(DeclarativeReadout::Backbone),
                right: Box::new(DeclarativeReadout::Associative {
                    options: AssociativeReadout {
                        retention: 0.8,
                        mix: 0.5,
                        write_rule: AssociativeWriteRule::Delta,
                    },
                    key_projection: AssociativeKeyProjection::BlockAffine(
                        NonZeroUsize::new(3).unwrap(),
                    ),
                }),
                right_weight: 0.6,
            }),
        },
    ]);
    let tokens = tokenizer.encode("abfcedba")?;
    for quantized in [false, true] {
        if quantized {
            model.quantize_inference()?;
        }
        model.forward(tokens[0])?;
        let expected = model.evaluate_declarative_suffix(&tokens, 1, readout.clone())?;
        let prediction = model.greedy_declarative(&tokens, 4, readout.clone())?;
        export_declarative_model(&mut model, &tokenizer, &readout, &path)?;
        assert!(load_exported_model(&path).is_err());
        let (mut restored, vocabulary, restored_readout) = load_declarative_model(&path)?;
        assert_eq!(vocabulary.encode("abcdef")?, tokenizer.encode("abcdef")?);
        assert_eq!(restored_readout, readout);
        assert_eq!(
            expected,
            restored.evaluate_declarative_suffix(&tokens, 1, restored_readout.clone())?
        );
        assert_eq!(
            prediction,
            restored.greedy_declarative(&tokens, 4, restored_readout)?
        );
        assert!(restored.train_sequence(&tokens).is_err());

        let (mut rounded, _) = model.inference_with_rounded_synapses()?;
        let expected = rounded.evaluate_declarative_suffix(&tokens, 1, readout.clone())?;
        let prediction = rounded.greedy_declarative(&tokens, 4, readout.clone())?;
        export_declarative_model_with_quantized_synapses(
            &mut model,
            &tokenizer,
            &readout,
            &compact_path,
        )?;
        assert!(fs::metadata(&compact_path)?.len() < fs::metadata(&path)?.len());
        assert!(load_exported_model(&compact_path).is_err());
        let (mut compact, _, compact_readout) = load_declarative_model(&compact_path)?;
        assert_eq!(compact_readout, readout);
        let edge_bytes = compact.execution().edges().amplitude_storage_bytes();
        assert!(edge_bytes < rounded.execution().edges().amplitude_storage_bytes());
        assert_eq!(
            expected,
            compact.evaluate_declarative_suffix(&tokens, 1, compact_readout.clone())?
        );
        assert_eq!(
            prediction,
            compact.greedy_declarative(&tokens, 4, compact_readout)?
        );
        assert_eq!(
            edge_bytes,
            compact.execution().edges().amplitude_storage_bytes()
        );
    }

    let original = fs::read(&path)?;
    let invalid = DeclarativeReadout::SoftGate {
        rms_center: 0.7,
        rms_width: 0.0,
        when_high: Box::new(DeclarativeReadout::Backbone),
        when_low: Box::new(DeclarativeReadout::Backbone),
    };
    assert!(export_declarative_model(&mut model, &tokenizer, &invalid, &path).is_err());
    assert_eq!(fs::read(&path)?, original);
    let mut trailing = original.clone();
    trailing.push(0);
    fs::write(&path, trailing)?;
    assert!(load_declarative_model(&path).is_err());
    fs::write(&path, &original[..original.len() - 1])?;
    assert!(load_declarative_model(&path).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored"]
fn declarative_compact_cuda_archive_matches_native_cuda() -> TokenResult<()> {
    use nerva_token::{
        DeclarativeReadout, MultiScaleReadout, export_declarative_model_with_quantized_synapses,
        greedy_with_memory, load_declarative_model,
    };

    let files = TestFiles::new()?;
    let path = files.0.join("declarative-compact-cuda.nt");
    let tokenizer = Tokenizer::from_text("abcdef");
    let mut model = TokenModel::new(tokenizer.vocab_size(), TokenConfig::default())?;
    model.use_continuous_backbone(ContinuousParams {
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.02,
        }),
        ..ContinuousParams::default()
    })?;
    model.quantize_inference()?;
    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    let readout = DeclarativeReadout::MultiScale(memory.clone());
    export_declarative_model_with_quantized_synapses(&mut model, &tokenizer, &readout, &path)?;
    let (mut native, _, _) = load_declarative_model(&path)?;
    let (mut declarative, _, readout) = load_declarative_model(&path)?;
    native.use_cuda_with_compact_synapse_aggregation(0)?;
    declarative.use_cuda_with_compact_synapse_aggregation(0)?;

    let prompt = tokenizer.encode("abfcedba")?;
    let report = native.evaluate_memory_suffix(&prompt, memory.clone(), 1)?;
    let result = declarative.evaluate_declarative_suffix(&prompt, 1, readout.clone())?;
    assert_eq!(report, result);

    let batch = vec![prompt[..4].to_vec(), prompt.clone(), prompt[..5].to_vec()];
    let serial = declarative.evaluate_declarative_batch(&batch, 1, readout.clone())?;
    let packed = declarative.evaluate_declarative_batch_packed(&batch, 1, readout.clone())?;
    for ((expected, expected_hits), (actual, actual_hits)) in serial.iter().zip(packed) {
        assert_eq!((*expected_hits, expected.tokens), (actual_hits, actual.tokens));
        assert!((expected.loss - actual.loss).abs() < 0.00002);
    }

    // Reload the native lane at the archive seed before comparing generation.
    let (mut native, _, _) = load_declarative_model(&path)?;
    native.use_cuda_with_compact_synapse_aggregation(0)?;
    let expected = greedy_with_memory(&mut native, &prompt, 4, memory)?;
    assert_eq!(
        expected,
        declarative.greedy_declarative(&prompt, 4, readout)?
    );
    Ok(())
}
