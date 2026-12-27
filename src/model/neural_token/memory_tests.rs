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
