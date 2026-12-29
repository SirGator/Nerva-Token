use super::{tests::rule, *};

fn graph(period: u32) -> TokenResult<NeuralTokenModel> {
    routed(period, TokenConfig::default().routing)
}

fn routed(period: u32, routing: RoutingConfig) -> TokenResult<NeuralTokenModel> {
    let (network, inputs, outputs) = NeuralTokenModel::seed_graph(64, 8, 7, 17)?;
    let mut m = NeuralTokenModel::from_network_with_routing(
        network,
        inputs,
        outputs,
        NeuralTokenConfig::default(),
        period,
        routing,
    )?;
    m.enable_trainable_cell_biases()?;
    Ok(m)
}

#[test]
fn reject_unsupported_source_rules_and_keep_reference_when_not_specified() -> TokenResult<()> {
    for routing in [
        RoutingConfig::adaptive(0., 0.5, 1.),
        RoutingConfig::soft(0., f32::NAN),
        RoutingConfig::sparse(0., 0.5, 1.1),
        RoutingConfig::sparse(0., 0.5, f32::NAN),
        RoutingConfig::soft(0., 0.5).with_incoming_budget(std::num::NonZeroUsize::new(1).unwrap()),
    ] {
        assert!(routed(4, routing).is_err());
    }
    let mut plain = NeuralTokenModel::from_size(
        64,
        8,
        7,
        NeuralTokenConfig {
            seed: 17,
            ..Default::default()
        },
    )?;
    let mut new = routed(4, RoutingConfig::soft(0., 0.5))?;
    plain.enable_trainable_cell_biases()?;
    let seq = [vec![0, 5, 4, 1, 7, 5]];
    assert_eq!(
        plain.train_activity_language(rule()?, &seq)?,
        new.train_activity_language(rule()?, &seq)?
    );
    assert_eq!(plain.inner.graph_optimizer, new.inner.graph_optimizer);
    assert_eq!(
        plain.execution().edges().amplitudes(),
        new.execution().edges().amplitudes()
    );
    Ok(())
}

#[test]
fn period_uses_the_same_trajectory_as_a_single_rectangular_pulse() -> TokenResult<()> {
    assert!(graph(0).is_err());
    let seq = [vec![0, 5, 4, 1, 7, 5], vec![3, 1, 2, 7, 4, 0]];
    for ticks in [1, 2, 3, 4, 6, 9] {
        let mut m = graph(ticks)?;
        let mut reference = graph(ticks)?;
        let rule = rule()?;
        let mut expected = Vec::new();
        for row in &seq {
            let mut s = reference.activity_stream(&vec![1.; ticks as usize], rule)?;
            s.reset_sequence()?;
            for &id in &row[..row.len() - 1] {
                s.tick(Some(id))?;
                for _ in 1..ticks {
                    s.tick(None)?;
                }
                expected.push(s.observe()?.logits);
            }
        }
        let mut actual = vec![];
        let eval = m.evaluate_activity_language_observed(rule, &seq, |_, _, step| {
            actual.push(step.logits.clone())
        })?;
        assert_eq!(expected, actual);
        let mut s = m.session(rule)?;
        let mut i = 0;
        for row in &seq {
            s.reset_sequence()?;
            for &token in &row[..row.len() - 1] {
                let step = s.push_token(token)?;
                assert_eq!(step.steps, ticks);
                assert_eq!(step.logits, expected[i]);
                assert_eq!(s.observe()?.logits, expected[i]);
                i += 1;
            }
            assert_eq!(s.ticks(), (row.len() - 1) as u64 * ticks as u64);
        }
        drop(s);
        let trained = m.train_activity_language(rule, &seq)?;
        assert_eq!(trained.tokens, eval.tokens);
        assert!((trained.loss - eval.loss).abs() < 2e-6);
    }
    Ok(())
}

#[cfg(feature = "checkpoint")]
#[test]
fn period_survives_training_and_frozen_archives() -> TokenResult<()> {
    let seq = [vec![0, 3, 5, 0, 1], vec![0, 4, 5, 1, 0]];
    for (t, routing) in [
        (2, RoutingConfig::soft(0., 0.5)),
        (3, RoutingConfig::soft(0., 0.5)),
        (6, RoutingConfig::soft(0., 0.5)),
        (3, RoutingConfig::soft(-0.4, 5.)),
        (4, RoutingConfig::soft(0.7, -1.5)),
        (4, RoutingConfig::sparse(0., 0.5, 0.50000006)),
    ] {
        let mut trained = routed(t, routing)?;
        trained.train_activity_language(rule()?, &seq)?;
        let mut bytes = vec![];
        trained.training_checkpoint()?.write(&mut bytes)?;
        let mut restored =
            NeuralTokenModel::from_checkpoint(&NeuralTokenCheckpoint::read(bytes.as_slice())?)?;
        assert_eq!(restored.ticks_per_token(), t);
        assert_eq!(restored.execution().config().routing, routing);
        assert_eq!(
            trained.train_activity_language(rule()?, &seq)?,
            restored.train_activity_language(rule()?, &seq)?
        );
        assert_eq!(
            trained.inner.graph_optimizer,
            restored.inner.graph_optimizer
        );
        let mut frozen = vec![];
        trained.inference_checkpoint()?.write(&mut frozen)?;
        let mut model = NeuralTokenInference::from_checkpoint(&NeuralTokenCheckpoint::read(
            frozen.as_slice(),
        )?)?;
        assert_eq!(model.ticks_per_token(), t);
        let mut a = trained.session(rule()?)?;
        let mut b = model.session(rule()?)?;
        a.reset_sequence()?;
        for &token in &seq[0] {
            assert_eq!(a.push_token(token)?.logits, b.push_token(token)?.logits);
        }
        assert_eq!(b.ticks(), 5 * t as u64);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn resident_cuda_period_matches_training_gradients_and_stream_clock() -> TokenResult<()> {
    let device = nerva::compute::CudaCompute::new(0)?;
    let seq = [vec![0, 1, 2, 4, 2, 1], vec![0, 4, 2, 6, 0, 1]];
    let mut worst = 0f32;
    let cases = [1, 2, 3, 6, 9].map(|t| (t, TokenConfig::default().routing));
    for (t, routing) in cases.into_iter().chain([
        (4, RoutingConfig::soft(-0.4, 5.)),
        (3, RoutingConfig::soft(0.7, -1.5)),
        (4, RoutingConfig::sparse(0., 0.5, 0.50000006)),
        (3, RoutingConfig::sparse(-0.2, 1.2, 0.47)),
    ]) {
        let mut cpu = routed(t, routing)?;
        let mut gpu = routed(t, routing)?;
        let rule = rule()?;
        for _ in 0..3 {
            let step = |m: &mut NeuralTokenModel, d| {
                m.train_activity_language_contrast(
                    rule,
                    &seq,
                    NeuralBatchConfig {
                        device: d,
                        local: (routing.gate_bias != 0.).then_some(LocalOja {
                            learning_rate: 0.01,
                        }),
                        ..Default::default()
                    },
                    3,
                    5,
                    0.9,
                )
            };
            let a = step(&mut cpu, None)?.0;
            let b = step(&mut gpu, Some(&device))?.0;
            let state = |m: &NeuralTokenModel, v| {
                let mut x = vec![v, m.execution().continuous_params().unwrap().memory];
                x.extend(m.inner.graph_optimizer.first_moments());
                x.extend(m.execution().edges().amplitudes());
                x.extend(m.execution().continuous_bias_offsets().values());
                x
            };
            for (x, y) in state(&cpu, a.loss).into_iter().zip(state(&gpu, b.loss)) {
                let err = (x - y).abs();
                assert!(err < 2e-5, "training {t}: {x} vs {y}");
                worst = worst.max(err);
            }
        }
        let mut a = cpu.session(rule)?;
        a.reset_sequence()?;
        let mut b = gpu.cuda_session(&device, rule)?;
        for &id in &seq[0] {
            for (x, y) in a
                .push_token(id)?
                .logits
                .into_iter()
                .zip(b.push_token(id)?.logits)
            {
                let err = (x - y).abs();
                assert!(err < 5e-5, "stream {t}: {x} vs {y}");
                worst = worst.max(err);
            }
        }
        assert_eq!(b.ticks(), t as u64 * seq[0].len() as u64);
    }
    eprintln!("maximum error across periods {worst}");
    Ok(())
}

/// Runtime witness for DirectPorts.Wiring.early_distribution. Replay a
/// nonempty prefix so both recurrent activity and traces may already differ
/// from the rest state when the new drive arrives.
#[test]
fn changing_the_latest_token_respects_synaptic_path_delay() -> TokenResult<()> {
    for shortcut in [false, true] {
        let (mut network, inputs, outputs) = NeuralTokenModel::regional_graph(
            64,
            8,
            RegionalContacts {
                input_to_core: 8 * 48,
                core_to_core: 96,
                core_to_output: 48 * 8,
                output_to_core: 32,
            },
            91,
        )?;
        if shortcut {
            network.add_synapse(Synapse::new(
                SynapseId(10_000),
                inputs[0],
                outputs[0],
                Weight::new(0.35)?,
                1,
                true,
            )?)?;
        }
        let mut m =
            NeuralTokenModel::from_network(network, inputs, outputs, NeuralTokenConfig::default())?;
        let rows = [vec![0, 3, 5, 0, 1], vec![0, 4, 5, 1, 0]];
        for _ in 0..2 {
            m.train_activity_language(rule()?, &rows)?;
        }
        for trace in [
            rule()?,
            ActivityTrace {
                scale: 0.,
                ..rule()?
            },
        ] {
            let mut s = m.activity_stream(&[1.; 4], trace)?;
            let mut responses = vec![];
            for last in 0..8 {
                s.reset_sequence()?;
                for id in [5, 3, 0, 6, 2] {
                    s.tick(Some(id))?;
                    for _ in 1..4 {
                        s.tick(None)?;
                    }
                }
                let mut logits = vec![];
                for step in 0..3 {
                    s.tick((step == 0).then_some(last))?;
                    logits.push(s.observe()?.logits);
                }
                responses.push(logits);
            }
            for other in &responses[1..] {
                assert_eq!(responses[0][0], other[0]);
                assert_eq!(responses[0][1] == other[1], !shortcut);
                assert_ne!(responses[0][2], other[2]);
            }
        }
    }
    Ok(())
}

/// Couple runs at the same state and exchange the last word only.
/// No direct input-output edge exists in this graph. Even transmission
/// with persistent traces cannot distinguish the word in two ticks.
#[test]
fn one_tick_word_and_one_tick_answer_event_hide_the_last_word() -> TokenResult<()> {
    for period in [1, 2, 3] {
        let mut model = graph(period)?;
        let mut session = model.session(rule()?)?;
        let mut trace = |last| -> TokenResult<_> {
            session.reset_sequence()?;
            for token in [2, 3, 5, 6] {
                session.advance_token(token)?;
            }
            let at_word = session.push_token(last)?.logits;
            let at_answer = session.push_token(0)?.logits;
            session.tick_without_input()?;
            Ok((at_word, at_answer, session.observe()?.logits))
        };
        let a = trace(4)?;
        let b = trace(7)?;
        assert_eq!(a.0 == b.0, period <= 2);
        assert_eq!(a.1 == b.1, period == 1);
        assert_ne!(a.2, b.2);
    }
    Ok(())
}

fn mixed_cells() -> TokenResult<NeuralTokenModel> {
    let mut m = routed(3, RoutingConfig::sparse(0., 16., 0.50000006))?;
    m.initialize_update_gate(nerva::core::gated::UpdateGate {
        recurrent: -0.75,
        input: 1.4,
        bias: -0.45,
    })?;
    m.set_trainable_cell_memory(|id| if id.get() < 16 { 0.3 } else { 0.65 })?;
    m.use_cell_adam(None, Some(1.))?;
    Ok(m)
}

#[cfg(feature = "checkpoint")]
#[test]
fn shared_cell_gate_learns_with_the_graph_and_resumes_exactly() -> TokenResult<()> {
    let mut m = mixed_cells()?;
    let params = |m: &NeuralTokenModel| m.execution().continuous_params().unwrap().gate.unwrap();
    let before = params(&m);
    assert!(
        m.initialize_update_gate(nerva::core::gated::UpdateGate {
            input: f32::NAN,
            ..before
        })
        .is_err()
    );
    assert_eq!(params(&m), before);
    let inputs = [vec![0, 3, 5, 0, 1], vec![0, 4, 5, 1, 0]];
    m.train_activity_language(rule()?, &inputs)?;
    let after = params(&m);
    assert_ne!(before, after);
    assert!(m.initialize_update_gate(before).is_err());
    let mut bytes = vec![];
    m.training_checkpoint()?.write(&mut bytes)?;
    let mut restored =
        NeuralTokenModel::from_checkpoint(&NeuralTokenCheckpoint::read(bytes.as_slice())?)?;
    assert_eq!(params(&restored), after);
    assert_eq!(
        m.train_activity_language(rule()?, &inputs)?,
        restored.train_activity_language(rule()?, &inputs)?
    );
    let save = |m: &NeuralTokenModel| -> TokenResult<Vec<u8>> {
        let mut bytes = vec![];
        m.inference_checkpoint()?.write(&mut bytes)?;
        Ok(bytes)
    };
    assert_eq!(save(&m)?, save(&restored)?);
    let mut frozen =
        NeuralTokenInference::from_checkpoint(&NeuralTokenCheckpoint::read(save(&m)?.as_slice())?)?;
    assert_eq!(
        frozen.execution().continuous_params().unwrap().gate,
        Some(params(&m))
    );
    let mut a = m.session(rule()?)?;
    a.reset_sequence()?;
    let mut b = frozen.session(rule()?)?;
    for &token in inputs.iter().flatten() {
        assert_eq!(a.push_token(token)?.logits, b.push_token(token)?.logits);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn mixed_cell_gates_match_in_masked_cpu_and_cuda_training() -> TokenResult<()> {
    let device = nerva::compute::CudaCompute::new(0)?;
    let mut cpu = mixed_cells()?;
    let mut gpu = mixed_cells()?;
    let input = [
        vec![0, 1, 3, 5, 4, 7],
        vec![2, 4, 3, 1, 3, 5],
        vec![2, 0, 1, 4, 2, 5],
    ];
    let weights = [
        vec![0, 0, 1, 1, 1],
        vec![0, 1, 2, 1, 1],
        vec![0, 0, 0, 1, 1],
    ];
    let mut worst = 0f32;
    for _ in 0..4 {
        let step = |model: &mut NeuralTokenModel, device| -> TokenResult<Vec<f32>> {
            let (r, _) = model.train_activity_language_batch(
                rule()?,
                &input,
                NeuralBatchConfig {
                    device,
                    weights: Some(&weights),
                    local: Some(LocalOja {
                        learning_rate: 0.0005,
                    }),
                    ..Default::default()
                },
            )?;
            let lane = model.execution();
            let g = lane.continuous_params().unwrap().gate.unwrap();
            let mut measures = vec![r.loss, g.recurrent, g.input, g.bias];
            measures.extend(lane.continuous_bias_offsets().values());
            measures.extend(lane.continuous_memory_offsets().values());
            measures.extend(model.inner.graph_optimizer.first_moments());
            measures.extend(lane.edges().amplitudes());
            Ok(measures)
        };
        let a = step(&mut cpu, None)?;
        let b = step(&mut gpu, Some(&device))?;
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            assert!(diff < 2e-5, "entry {i} {x} vs {y}");
            worst = worst.max(diff);
        }
    }
    eprintln!("maximum difference across gated training updates {worst}");
    Ok(())
}
