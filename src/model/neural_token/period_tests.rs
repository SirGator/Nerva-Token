use super::{tests::rule, *};

fn graph(period: u32) -> TokenResult<NeuralTokenModel> {
    let (network, inputs, outputs) = NeuralTokenModel::seed_graph(64, 8, 7, 17)?;
    let mut m = NeuralTokenModel::from_network_with_period(
        network,
        inputs,
        outputs,
        NeuralTokenConfig::default(),
        period,
    )?;
    m.enable_trainable_cell_biases()?;
    Ok(m)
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
    for t in [2, 3, 6] {
        let mut trained = graph(t)?;
        trained.train_activity_language(rule()?, &seq)?;
        let mut bytes = vec![];
        trained.training_checkpoint()?.write(&mut bytes)?;
        let mut restored =
            NeuralTokenModel::from_checkpoint(&NeuralTokenCheckpoint::read(bytes.as_slice())?)?;
        assert_eq!(restored.ticks_per_token(), t);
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
    for t in [1, 2, 3, 6, 9] {
        let mut cpu = graph(t)?;
        let mut gpu = graph(t)?;
        let rule = rule()?;
        for _ in 0..3 {
            let step = |m: &mut NeuralTokenModel, d| {
                m.train_activity_language_contrast(
                    rule,
                    &seq,
                    NeuralBatchConfig {
                        device: d,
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
