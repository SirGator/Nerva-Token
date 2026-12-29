use nerva::core::Polarity;
use nerva_token::{NeuralTokenConfig, NeuralTokenModel, NeuralTokenSize, TokenResult};

#[test]
fn minimum_matches_slot_enumeration_and_real_graphs() -> TokenResult<()> {
    for vocab in 1..=24 {
        for degree in 1..=10 {
            let interior = (degree..)
                .find(|&core| (core - core / 5) * degree >= vocab)
                .unwrap();
            let minimum = 2 * vocab + interior;
            assert_eq!(
                NeuralTokenSize::minimum_neurons(vocab, degree),
                Some(minimum)
            );
            assert!(NeuralTokenModel::seed_graph(minimum - 1, vocab, degree, 7).is_err());
            let (graph, inputs, outputs) = NeuralTokenModel::seed_graph(minimum, vocab, degree, 7)?;
            assert_eq!(inputs.len(), vocab);
            assert_eq!(outputs.len(), vocab);
            assert_eq!(graph.synapse_count(), minimum * degree);
            for id in outputs {
                assert!(graph.incoming_synapses(id)?.any(|edge| {
                    graph.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
                }));
            }
        }
    }
    Ok(())
}

#[test]
fn fitting_matches_enumeration_for_both_bias_policies() -> TokenResult<()> {
    for cell_biases in [false, true] {
        let size = NeuralTokenSize {
            neurons: 40,
            vocabulary_size: 9,
            degree: 2,
            cell_biases,
        };
        let model = size.build(NeuralTokenConfig::default())?;
        let edges = model.execution().edges().len();
        let trainable = edges + 1 + model.trainable_cell_biases().max(1);
        assert_eq!(size.parameter_count(), Some(trainable as u128));
        assert_eq!(size.backbone_cost(), model.backbone_cost());
        // Five excitatory interior cells are needed to supply nine outputs.
        for parameters in 0..=125 {
            for visits in (0..=330).step_by(7) {
                let expected = (24..=40).rev().find(|&n| {
                    2 * n + 1 + if cell_biases { n } else { 1 } <= parameters && n * 8 <= visits
                });
                assert_eq!(
                    size.fit_neuron_budget(parameters, visits),
                    expected.map(|n| NeuralTokenSize {
                        neurons: n as usize,
                        ..size
                    }),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn impossible_seeds_and_large_limits_are_checked_before_allocation() {
    for (vocab, degree) in [(0, 1), (1, 0), (usize::MAX, 1), (1, usize::MAX)] {
        assert_eq!(NeuralTokenSize::minimum_neurons(vocab, degree), None);
        assert!(NeuralTokenModel::seed_graph(8, vocab, degree, 7).is_err());
    }
    let size = NeuralTokenSize {
        neurons: 1_000_000,
        vocabulary_size: 32_768,
        degree: 4,
        cell_biases: false,
    };
    assert_eq!(size.fit_neuron_budget(u128::MAX, u128::MAX), Some(size));
    assert_eq!(size.parameter_count(), Some(4_000_002));
    assert_eq!(
        size.backbone_cost().unwrap().edge_visits_per_token,
        16_000_000
    );
    let invalid = NeuralTokenSize {
        neurons: 10,
        ..size
    };
    assert!(invalid.validate().is_err());
    assert_eq!(invalid.parameter_count(), None);
    assert_eq!(invalid.backbone_cost(), None);
    assert_eq!(invalid.fit_neuron_budget(u128::MAX, u128::MAX), None);
}

#[test]
fn vocabulary_capacity_is_exact_for_port_and_excitatory_limits() {
    for neurons in 0..=120 {
        for degree in 0..=24 {
            let expected = (1..=neurons / 2).rev().find(|&vocab| {
                let core = neurons - 2 * vocab;
                degree > 0 && core >= degree && (core - core / 5) * degree >= vocab
            });
            assert_eq!(
                NeuralTokenSize::maximum_vocabulary(neurons, degree),
                expected
            );
        }
    }
    for (neurons, degree) in [(1_000_000, 4), (u32::MAX as usize, 1)] {
        let v = NeuralTokenSize::maximum_vocabulary(neurons, degree).unwrap();
        assert!(NeuralTokenSize::minimum_neurons(v, degree).unwrap() <= neurons);
        assert!(NeuralTokenSize::minimum_neurons(v + 1, degree).is_none_or(|n| n > neurons));
    }
    assert_eq!(NeuralTokenSize::maximum_vocabulary(100, usize::MAX), None);
}

#[test]
fn cuda_stream_size_distinguishes_shared_and_per_cell_storage_from_training() {
    let seed = NeuralTokenSize {
        neurons: 64,
        vocabulary_size: 8,
        degree: 4,
        cell_biases: false,
    };
    assert_eq!(seed.cuda_stream_bytes(), Some(8_816));
    let local = NeuralTokenSize {
        cell_biases: true,
        ..seed
    };
    assert_ne!(seed.parameter_count(), local.parameter_count());
    // The device materializes a bias and memory entry per cell in both cases.
    assert_eq!(local.cuda_stream_bytes(), seed.cuda_stream_bytes());
    let large = NeuralTokenSize {
        neurons: 600_000_000,
        ..seed
    };
    assert!(large.parameter_count().is_some());
    assert_eq!(large.cuda_stream_bytes(), None);
}
