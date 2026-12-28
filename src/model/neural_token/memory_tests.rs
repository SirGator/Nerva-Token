use super::{tests::rule, *};

#[test]
fn memory_gradient_tracks_local_perturbations_in_every_region() -> TokenResult<()> {
    let options = NeuralTokenConfig {
        learning_rate: 0.005,
        ..Default::default()
    };
    let mut model = NeuralTokenModel::from_size(64, 8, 8, options)?;
    model.enable_trainable_cell_biases()?;
    let init = |id: NeuronId| 0.65 + 0.05 * (id.get() % 6) as f32;
    model.set_trainable_cell_memory(init)?;
    let rule = rule()?;
    let batch = [vec![0, 1, 5, 7, 0, 6], vec![1, 6, 2, 1, 7, 5]];
    let checkpoint = model.training_checkpoint()?;
    let start = model.execution().continuous_memory_offsets().clone();
    assert!(model.set_trainable_cell_memory(|_| f32::NAN).is_err());
    assert_eq!(model.execution().continuous_memory_offsets(), &start);
    model.train_activity_language(rule, &batch)?;
    let end = model.execution().continuous_memory_offsets();
    assert_eq!(model.execution().continuous_params().unwrap().memory, 0.3);
    for ids in [0..8, 8..16, 16..64] {
        let grad = |id: NeuronId| (start[&id] - end[&id]) / options.learning_rate;
        let cell = ids
            .map(NeuronId)
            .max_by(|&a, &b| grad(a).abs().total_cmp(&grad(b).abs()))
            .unwrap();
        let loss_at = |offset| -> TokenResult<f32> {
            let mut varied = NeuralTokenModel::from_checkpoint(&checkpoint)?;
            varied
                .set_trainable_cell_memory(|id| init(id) + if cell == id { offset } else { 0. })?;
            Ok(varied.evaluate_activity_language(rule, &batch)?.loss)
        };
        let eps = 0.001;
        let diff = (loss_at(eps)? - loss_at(-eps)?) / (2. * eps);
        let measured = grad(cell);
        assert!(diff.abs() > 0.001, "weak perturbation at {cell:?}: {diff}");
        assert!(
            (diff - measured).abs() < 0.0006 + 0.01 * diff.abs(),
            "{cell:?}: {diff} vs {measured}"
        );
    }
    Ok(())
}

#[test]
fn newborn_cells_keep_trainable_memory_across_updates() -> TokenResult<()> {
    let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
    model.set_trainable_cell_memory(|_| 0.8)?;
    model.enable_trainable_cell_biases()?;
    model.use_phase_scheduler(PhaseScheduler::new(
        nerva::training::TransitionConfig::default(),
    )?);
    let growth = GradientGrowth {
        minimum_descent: 0.,
        max_neurons: 65,
        initial_weight: Weight::new(0.02)?,
    };
    let batch = [vec![0, 1, 5, 7, 0, 6], vec![1, 6, 2, 1, 7, 5]];
    let (_, plan) =
        model.train_activity_language_with_structure(rule()?, &batch, Some(growth), None, None)?;
    assert_eq!(plan.neurons.len(), 1);
    let id = plan.neurons[0].id();
    assert_eq!(model.execution().continuous_memory_offsets()[&id], 0.);
    assert_eq!(model.execution().continuous_bias_offsets()[&id], 0.);
    let mut restored = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
    assert_eq!(
        restored.train_activity_language(rule()?, &batch)?,
        model.train_activity_language(rule()?, &batch)?
    );
    let factors = model.execution().continuous_memory_offsets();
    assert_eq!(factors.len(), 65);
    assert_eq!(factors, restored.execution().continuous_memory_offsets());
    Ok(())
}

#[test]
#[cfg(feature = "checkpoint")]
fn file_versions_preserve_cell_memory_and_next_training_step() -> TokenResult<()> {
    let mut model = NeuralTokenModel::from_size(64, 8, 4, NeuralTokenConfig::default())?;
    let tokenizer = crate::Tokenizer::from_text("abcdefgh");
    model.enable_trainable_cell_biases()?;
    let batch = [vec![0, 3, 5, 4, 2]];
    for version in [b'1', b'2'] {
        if version == b'2' {
            model.set_trainable_cell_memory(|id| 0.5 + (id.get() % 4) as f32 * 0.1)?;
        }
        model.train_activity_language(rule()?, &batch)?;
        let checkpoint = model.training_checkpoint()?;
        let mut bytes = vec![];
        checkpoint.write(&mut bytes)?;
        assert_eq!(bytes[7], version);
        let plain = NeuralTokenCheckpoint::read(bytes.as_slice())?;
        assert!(NeuralTokenCheckpoint::read_with_tokenizer(bytes.as_slice()).is_err());
        assert!(NeuralTokenCheckpoint::read(&bytes[..bytes.len() - 1]).is_err());
        bytes[7] = b'3';
        assert!(NeuralTokenCheckpoint::read(bytes.as_slice()).is_err());
        let mut encoded = vec![];
        checkpoint.write_with_tokenizer(&tokenizer, &mut encoded)?;
        assert_eq!(encoded[7], version);
        let (lexical, symbols) = NeuralTokenCheckpoint::read_with_tokenizer(encoded.as_slice())?;
        assert_eq!(symbols, tokenizer);
        encoded.push(0);
        assert!(NeuralTokenCheckpoint::read_with_tokenizer(encoded.as_slice()).is_err());
        let before = model.execution().continuous_memory_offsets().clone();
        let expected = model.train_activity_language(rule()?, &batch)?;
        for source in [plain, lexical] {
            let mut copy = NeuralTokenModel::from_checkpoint(&source)?;
            assert_eq!(copy.execution().continuous_memory_offsets(), &before);
            assert_eq!(copy.train_activity_language(rule()?, &batch)?, expected);
            assert_eq!(
                copy.execution().edges().amplitudes(),
                model.execution().edges().amplitudes()
            );
            assert_eq!(
                copy.execution().continuous_memory_offsets(),
                model.execution().continuous_memory_offsets()
            );
        }
    }
    let mut broken = model.training_checkpoint()?;
    broken.0.memory_offsets.insert(NeuronId(0), f32::INFINITY);
    let mut encoded = vec![];
    broken.write(&mut encoded)?;
    assert!(NeuralTokenCheckpoint::read(encoded.as_slice()).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "checkpoint")]
fn compact_template_matches_original_graph_bytes_across_growth_and_restore() -> TokenResult<()> {
    fn archive(model: &NeuralTokenModel) -> TokenResult<Vec<u8>> {
        let mut bytes = vec![];
        model.training_checkpoint()?.write(&mut bytes)?;
        Ok(bytes)
    }
    let initial = || -> TokenResult<NeuralTokenModel> {
        let mut m = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
        m.set_trainable_cell_memory(|_| 0.6)?;
        m.enable_trainable_cell_biases()?;
        m.use_phase_scheduler(PhaseScheduler::new(
            nerva::training::TransitionConfig::default(),
        )?);
        Ok(m)
    };
    let mut compact = initial()?;
    let mut original = initial()?;
    let mut expected = original.execution().network().clone();
    original.inner.template = RebuildTemplate::Complete(expected.clone());
    let growth = GradientGrowth {
        minimum_descent: 0.,
        max_neurons: 65,
        initial_weight: Weight::new(0.02)?,
    };
    let seq = [vec![0, 1, 5, 7, 0, 6], vec![1, 6, 2, 1, 7, 5]];
    for step in 0..8 {
        let update = |model: &mut NeuralTokenModel| {
            model.train_activity_language_with_structure(
                rule()?,
                &seq,
                (step == 3).then_some(growth),
                None,
                None,
            )
        };
        let (loss, plan) = update(&mut compact)?;
        assert_eq!(loss, update(&mut original)?.0);
        if step == 3 {
            assert_eq!(plan.neurons.len(), 1);
            expected = original.execution().network().clone();
            original.inner.template = RebuildTemplate::Complete(expected.clone());
        } else {
            assert!(plan.is_empty());
            assert_ne!(compact.execution().network(), &expected);
        }
        let RebuildTemplate::Direct(weights) = &compact.inner.template else {
            panic!("direct graphs must only store a pristine weight per edge");
        };
        assert_eq!(weights.len(), expected.synapse_count());
        assert_eq!(std::mem::size_of::<Weight>(), 4);
        assert_eq!(compact.training_checkpoint()?.0.topology, expected);
        let bytes = archive(&compact)?;
        assert!(bytes == archive(&original)?, "different bytes at {step}");
        if matches!(step, 1 | 5) {
            compact =
                NeuralTokenModel::from_checkpoint(&NeuralTokenCheckpoint::read(bytes.as_slice())?)?;
            assert!(bytes == archive(&compact)?);
        }
        assert_eq!(compact.input_ids(), original.input_ids());
        assert_eq!(compact.output_ids(), original.output_ids());
    }
    Ok(())
}

#[test]
fn cell_adam_validates_properties_and_counts_newborns_from_their_first_update() -> TokenResult<()> {
    let mut m = NeuralTokenModel::from_size(64, 8, 8, Default::default())?;
    assert!(m.use_cell_adam(None, None).is_err());
    assert!(m.use_cell_adam(Some(1.), None).is_err());
    m.enable_trainable_cell_biases()?;
    assert!(m.use_cell_adam(Some(1.), Some(1.)).is_err());
    m.set_trainable_cell_memory(|_| 0.3)?;
    for invalid in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(m.use_cell_adam(Some(1.), Some(invalid)).is_err());
    }
    m.use_cell_adam(Some(0.1), Some(1.))?;
    assert_eq!(m.cell_optimizer_storage(), (0, 0));
    m.use_phase_scheduler(PhaseScheduler::new(Default::default())?);
    let growth = GradientGrowth {
        minimum_descent: 0.,
        max_neurons: 65,
        initial_weight: Weight::new(0.02)?,
    };
    let batch = [vec![0, 1, 5, 7, 0, 6], vec![1, 6, 2, 1, 7, 5]];
    let (_, plan) =
        m.train_activity_language_with_structure(rule()?, &batch, Some(growth), None, None)?;
    assert_eq!(plan.neurons.len(), 1);
    assert_eq!(m.cell_optimizer_storage().0, 128);
    let id = plan.neurons[0].id();
    assert_eq!(m.execution().continuous_memory_offsets()[&id], 0.);
    assert!(m.use_cell_adam(None, Some(1.)).is_err());
    assert!(m.set_trainable_cell_memory(|_| 0.).is_err());
    let mut restored = NeuralTokenModel::from_checkpoint(&m.training_checkpoint()?)?;
    assert_eq!(
        m.train_activity_language(rule()?, &batch)?,
        restored.train_activity_language(rule()?, &batch)?
    );
    assert_eq!(m.cell_optimizer_storage().0, 130);
    assert_eq!(m.inner.cell_training, restored.inner.cell_training);
    assert_eq!(
        m.execution().continuous_memory_offsets(),
        restored.execution().continuous_memory_offsets()
    );
    Ok(())
}

#[test]
#[cfg(feature = "checkpoint")]
fn cell_training_files_resume_moments_and_omit_them_from_all_frozen_exports() -> TokenResult<()> {
    let tokenizer = crate::Tokenizer::from_text("abcdefgh");
    let words = (0..8).map(|k| k.to_string()).collect::<Vec<_>>();
    let batch = [vec![0, 3, 7, 5, 4, 0], vec![7, 6, 2, 1, 1, 7]];
    for (b, memory) in [(Some(0.1), None), (None, Some(1.)), (Some(1.), Some(0.1))] {
        let mut m = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        m.enable_trainable_cell_biases()?;
        if memory.is_some() {
            m.set_trainable_cell_memory(|_| 0.3)?;
        }
        m.use_cell_adam(b, memory)?;
        for _ in 0..3 {
            m.train_activity_language(rule()?, &batch)?;
        }
        let training = m.training_checkpoint()?;
        let frozen = m.inference_checkpoint()?;
        let mut loaded = Vec::new();
        for (c, version) in [
            (&training, b'3'),
            (&frozen, if memory.is_some() { b'2' } else { b'1' }),
        ] {
            let (mut raw, mut vocab, mut bpe) = (Vec::new(), Vec::new(), Vec::new());
            c.write(&mut raw)?;
            c.write_with_vocabulary(&words, &mut vocab)?;
            c.write_with_tokenizer(&tokenizer, &mut bpe)?;
            for data in [&raw, &vocab, &bpe] {
                assert_eq!(data[7], version);
            }
            let mut bad = raw.clone();
            bad.push(0);
            assert!(NeuralTokenCheckpoint::read(&bad[..]).is_err());
            assert!(NeuralTokenCheckpoint::read(&raw[..raw.len() - 1]).is_err());
            let (word_c, names) = NeuralTokenCheckpoint::read_with_vocabulary(&vocab[..])?;
            let (bpe_c, symbols) = NeuralTokenCheckpoint::read_with_tokenizer(&bpe[..])?;
            assert_eq!(names, words);
            assert_eq!(symbols, tokenizer);
            for restored in [NeuralTokenCheckpoint::read(&raw[..])?, word_c, bpe_c] {
                if version == b'3' {
                    loaded.push(NeuralTokenModel::from_checkpoint(&restored)?);
                } else {
                    assert!(restored.0.cell_training.is_none());
                    NeuralTokenInference::from_checkpoint(&restored)?;
                }
            }
        }
        let report = m.train_activity_language(rule()?, &batch)?;
        for mut copy in loaded {
            assert_eq!(report, copy.train_activity_language(rule()?, &batch)?);
            assert_eq!(m.inner.cell_training, copy.inner.cell_training);
            assert_eq!(m.execution().network(), copy.execution().network());
            assert_eq!(
                m.execution().continuous_memory_offsets(),
                copy.execution().continuous_memory_offsets()
            );
            assert_eq!(
                m.execution().continuous_bias_offsets(),
                copy.execution().continuous_bias_offsets()
            );
        }
        let mut invalid = training.clone();
        invalid.0.graph.step = 0;
        assert!(NeuralTokenModel::from_checkpoint(&invalid).is_err());
        let mut invalid = frozen;
        invalid.0.cell_training = training.0.cell_training;
        assert!(NeuralTokenInference::from_checkpoint(&invalid).is_err());
    }
    Ok(())
}

#[test]
fn initialized_currents_reach_the_interior_and_survive_freezing() -> TokenResult<()> {
    let mut model = NeuralTokenModel::from_size(64, 8, 8, NeuralTokenConfig::default())?;
    let output = model.output_ids()[3];
    let offsets = BTreeMap::from([(output, 0.125)]);
    model.initialize_cell_biases(offsets.clone())?;
    for bad in [
        BTreeMap::from([(NeuronId(64), 0.1)]),
        BTreeMap::from([(output, f32::NAN)]),
    ] {
        assert!(model.initialize_cell_biases(bad).is_err());
        assert_eq!(model.execution().continuous_bias_offsets(), &offsets);
    }
    let mut frozen = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
    assert_eq!(frozen.execution().continuous_bias_offsets(), &offsets);
    let mut stream = frozen.tick_stream(rule()?)?;
    stream.tick(None)?;
    assert!((stream.execution().outputs()[output.get() as usize] - 0.125f32.tanh()).abs() < 1e-6);
    assert!(stream.execution().outputs()[16..].iter().all(|&x| x == 0.));
    stream.tick(None)?;
    assert!(stream.execution().outputs()[16..].iter().any(|&x| x != 0.));
    model.train_activity_language(rule()?, &[vec![0, 3, 5]])?;
    assert!(model.initialize_cell_biases(offsets).is_err());
    Ok(())
}
