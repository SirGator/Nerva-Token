//! Check masked answer contrasts independently of the replay and the CUDA
//! recorder. Port 7 in the parent test graph is completely disconnected.
use super::*;

const EXTRA: ResponseContrast = ResponseContrast {
    prefix: 2,
    weight: 7,
    temperature: 0.57,
};

fn examples() -> ([Vec<usize>; 4], [Vec<usize>; 4], [Vec<u32>; 4]) {
    (
        [
            vec![0, 1, 6, 2],
            vec![3, 4, 0, 1],
            vec![1, 5, 0],
            vec![3, 1, 4, 6, 2],
        ],
        [vec![0, 6, 0], vec![1, 2, 2], vec![5, 1], vec![0, 2, 0, 2]],
        [vec![0, 1, 2], vec![1, 2, 1], vec![0, 2], vec![0, 1, 0, 2]],
    )
}

#[test]
fn response_loss_matches_inference_and_expanded_gradients() -> TokenResult<()> {
    for onset in [0, 3] {
        let (seq, gaps, weights) = examples();
        let rule = trace()?;
        let mut m = model(4)?;
        let mut oracle = model(1)?;
        let mut expanded = vec![];
        let mut expanded_masks = vec![];
        let mut scores = vec![];
        let mut expected = 0f64;
        let mut session = m.session(rule)?;
        let mut total = 0;
        for (i, s) in seq.iter().enumerate() {
            session.reset_sequence()?;
            let mut ids = vec![7; onset];
            let mut mask = vec![0; onset];
            for _ in 0..onset {
                session.tick_without_input()?;
            }
            let mut row = vec![];
            for (j, pair) in s.windows(2).enumerate() {
                session.advance_token(pair[0])?;
                ids.extend([pair[0]; 4]);
                for _ in 0..gaps[i][j] {
                    session.tick_without_input()?;
                    ids.push(7);
                }
                let logits = session.observe()?.logits;
                expected += f64::from(cross_entropy(&logits, pair[1])) * f64::from(weights[i][j]);
                row.push(logits);
                mask.resize(ids.len(), 0);
                *mask.last_mut().unwrap() = weights[i][j];
            }
            scores.push(row);
            total += ids.len();
            ids.push(*s.last().unwrap());
            expanded.push(ids);
            expanded_masks.push(mask);
        }
        drop(session);
        // Unequal offsets, a hole in the mask and a unilateral tail.
        for (a, b, t, u, x, y) in [(0, 1, 1, 0, 6, 4), (0, 1, 2, 1, 2, 0), (2, 3, 1, 1, 0, 4)] {
            let d = |i: usize, j: usize| f64::from(scores[i][j][x]) - f64::from(scores[i][j][y]);
            let margin = d(a, t) - d(b, u);
            expected += 7. * (-margin / f64::from(EXTRA.temperature)).exp().ln_1p();
        }
        let (r, _, mass) = m.train_activity_language_responses(
            rule,
            &seq,
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            EXTRA,
            Some(StimulusTiming { onset, gaps: &gaps }),
            0,
            None,
        )?;
        assert_eq!((r.tokens, mass), (12, 21));
        assert!((f64::from(r.loss) - expected / 33.).abs() < 1e-6);
        let (p, _, alt) = oracle.train_activity_language_responses(
            rule,
            &expanded,
            NeuralBatchConfig {
                weights: Some(&expanded_masks),
                ..Default::default()
            },
            EXTRA,
            None,
            0,
            None,
        )?;
        assert_eq!((p.tokens, alt), (total, 21));
        assert_eq!(r.loss, p.loss);
        assert!(state(&m) == state(&oracle));
        assert_eq!(m.inner.host_parameters(), 0);
        let phase = m.observe_training_quality(
            -r.loss,
            PhaseBudgets {
                updates: (total * 64 + 1) as u64,
                ..Default::default()
            },
        )?;
        // Surveying prefixes must not consume any developmental budget.
        assert!(phase.is_none());
    }
    Ok(())
}

#[test]
fn first_response_matches_fixed_position_and_skips_equal_labels() -> TokenResult<()> {
    let (mut seq, _, mut weights) = examples();
    weights[1][0] = 0;
    for equal in [false, true] {
        if equal {
            seq[1][2] = seq[0][2];
        }
        for weight in [0, 9] {
            let mut m = model(4)?;
            let mut reference = model(4)?;
            let config = || NeuralBatchConfig {
                weights: Some(&weights[..2]),
                ..Default::default()
            };
            let contrast = ResponseContrast {
                prefix: 1,
                weight,
                ..EXTRA
            };
            let (r, _, mass) = m.train_activity_language_responses(
                trace()?,
                &seq[..2],
                config(),
                contrast,
                None,
                0,
                None,
            )?;
            let (p, _) = reference.train_activity_language_contrast(
                trace()?,
                &seq[..2],
                config(),
                2,
                weight,
                contrast.temperature,
            )?;
            assert_eq!(mass, if equal { 0 } else { weight as usize });
            assert_eq!(r.loss, p.loss);
            assert!(state(&m) == state(&reference));
        }
    }
    // A matched first term still uses a prefix slot.
    let mut m = model(4)?;
    let (_, _, mass) = m.train_activity_language_responses(
        trace()?,
        &seq[..2],
        NeuralBatchConfig {
            weights: Some(&weights[..2]),
            ..Default::default()
        },
        EXTRA,
        None,
        0,
        None,
    )?;
    assert_eq!(mass, 7);
    Ok(())
}

#[test]
fn invalid_response_groups_are_rejected_before_learning() -> TokenResult<()> {
    let (seq, gaps, weights) = examples();
    let mut m = model(4)?;
    let before = state(&m);
    let mut bad = weights.clone();
    bad[3].pop();
    for (n, masks, k, temp, pad, onset) in [
        (3, Some(&weights[..3]), 1, 1., 0, 0),
        (4, None, 1, 1., 0, 0),
        (4, Some(&bad[..]), 1, 1., 0, 0),
        (4, Some(&weights[..3]), 1, 1., 0, 0),
        (4, Some(&weights[..]), 0, 1., 0, 0),
        (4, Some(&weights[..]), 1, 0., 0, 0),
        (4, Some(&weights[..]), 1, f32::NAN, 0, 0),
        (4, Some(&weights[..]), 1, 1., 1, 0),
        (4, Some(&weights[..]), 1, 1., 0, usize::MAX),
    ] {
        assert!(
            m.train_activity_language_responses(
                trace()?,
                &seq[..n],
                NeuralBatchConfig {
                    weights: masks,
                    ..Default::default()
                },
                ResponseContrast {
                    prefix: k,
                    temperature: temp,
                    ..EXTRA
                },
                Some(StimulusTiming {
                    onset,
                    gaps: &gaps[..n]
                }),
                pad,
                None
            )
            .is_err()
        );
    }
    assert_eq!(m.inner.graph_optimizer.steps(), 0);
    assert!(state(&m) == before);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn timed_response_training_matches_device_across_recording_boundaries() -> TokenResult<()> {
    let device = CudaCompute::new(0)?.with_activity_index_reuse();
    let (seq, gaps, weights) = examples();
    let mut q = seq.to_vec();
    let mut pauses = gaps.to_vec();
    let mut masks = weights.to_vec();
    // Force a second recording whose first pair has distinct time offsets.
    for i in [0, 1] {
        let mut s = vec![2; 7];
        s.extend(&seq[i]);
        q.push(s);
        let mut p = vec![1; 7];
        p.extend(&gaps[i]);
        pauses.push(p);
        let mut w = vec![0; 7];
        w.extend(&weights[i]);
        masks.push(w);
    }
    for clock in [
        None,
        Some(StimulusTiming {
            onset: 3,
            gaps: &pauses,
        }),
    ] {
        let train = |m: &mut NeuralTokenModel, d, padding| {
            m.train_activity_language_responses(
                trace()?,
                &q,
                NeuralBatchConfig {
                    device: d,
                    weights: Some(&masks),
                    growth: Some(GradientGrowth {
                        minimum_descent: 0.,
                        max_neurons: 65,
                        initial_weight: Weight::new(0.02)?,
                    }),
                    local: Some(LocalOja {
                        learning_rate: 0.03,
                    }),
                    ..Default::default()
                },
                EXTRA,
                clock,
                padding,
                Some(0.02),
            )
        };
        let mut cpu = model(4)?;
        let (r, plan, mass) = train(&mut cpu, None, 0)?;
        assert_eq!((mass, plan.neurons.len()), (35, 1));
        for pad in [2, 16] {
            let mut gpu = model(4)?;
            assert!(train(&mut gpu, Some(&device), 1).is_err());
            assert_eq!(gpu.inner.graph_optimizer.steps(), 0);
            let (p, device_plan, weight) = train(&mut gpu, Some(&device), pad)?;
            assert_eq!(weight, mass);
            assert_eq!(device_plan, plan);
            assert_eq!(p.tokens, r.tokens);
            assert!((p.loss - r.loss).abs() < 2e-6);
            let a = state(&cpu);
            let b = state(&gpu);
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(b).all(|(&x, y)| (x - y).abs() < 2e-5));
        }
    }
    Ok(())
}
