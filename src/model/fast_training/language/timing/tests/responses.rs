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
    check_loss(ResponsePairLoss::Assignment)
}

#[test]
fn separate_loss_matches_inference_and_expanded_gradients() -> TokenResult<()> {
    check_loss(ResponsePairLoss::Separate)
}

fn check_loss(loss: ResponsePairLoss) -> TokenResult<()> {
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
            let f = |gap: f64| (-gap / f64::from(EXTRA.temperature)).exp().ln_1p();
            let (left, right) = (d(a, t), -d(b, u));
            expected += 7.
                * match loss {
                    ResponsePairLoss::Assignment => f(left + right),
                    ResponsePairLoss::Separate => (f(2. * left) + f(2. * right)) / 2.,
                };
        }
        let (r, _, mass) = m.train_activity_language_response_pairs_with_loss(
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
            false,
            &[0, 1],
            loss,
        )?;
        assert_eq!((r.tokens, mass), (12, 21));
        assert!((f64::from(r.loss) - expected / 33.).abs() < 1e-6);
        let (p, _, alt) = oracle.train_activity_language_response_pairs_with_loss(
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
            false,
            &[0, 1],
            loss,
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

fn trajectories() -> ([Vec<usize>; 2], [Vec<u32>; 2], [Vec<usize>; 2]) {
    // Answers (1,2), (2), (5,0,1) and (3), (4,6), (2).
    // Flattening the two sets of targets would misalign the middle pair.
    (
        [
            vec![5, 0, 1, 2, 3, 4, 2, 6, 5, 0, 1],
            vec![0, 3, 2, 5, 4, 6, 4, 1, 2],
        ],
        [
            vec![0, 1, 2, 0, 0, 1, 0, 1, 1, 1],
            vec![1, 0, 0, 1, 1, 0, 0, 1],
        ],
        [
            vec![1, 2, 0, 0, 0, 3, 0, 1, 0, 0],
            vec![0, 1, 0, 2, 1, 0, 1, 0],
        ],
    )
}

#[test]
fn each_turn_uses_its_own_prefix_and_never_borrows_a_target() -> TokenResult<()> {
    for k in [1, 2, usize::MAX] {
        let (seq, weights, gaps) = trajectories();
        let mut m = model(4)?;
        let rule = trace()?;
        let mut stream = m.session(rule)?;
        let mut total = 0f64;
        let mut scores = Vec::new();
        for (i, s) in seq.iter().enumerate() {
            stream.reset_sequence()?;
            stream.tick_without_input()?;
            let mut row = vec![];
            for (j, pair) in s.windows(2).enumerate() {
                stream.advance_token(pair[0])?;
                for _ in 0..gaps[i][j] {
                    stream.tick_without_input()?;
                }
                let logits = stream.observe()?.logits;
                total += f64::from(weights[i][j]) * f64::from(cross_entropy(&logits, pair[1]));
                row.push(logits);
            }
            scores.push(row);
        }
        drop(stream);
        for (t, u, x, y) in [(1, 0, 1, 3), (5, 3, 2, 4), (7, 7, 5, 2)] {
            let d = |i: usize, j: usize| f64::from(scores[i][j][x]) - f64::from(scores[i][j][y]);
            total += 7.
                * ((d(1, u) - d(0, t)) / f64::from(EXTRA.temperature))
                    .exp()
                    .ln_1p();
        }
        let (r, _, mass) = m.train_activity_language_turn_responses(
            rule,
            &seq,
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            ResponseContrast { prefix: k, ..EXTRA },
            Some(StimulusTiming {
                onset: 1,
                gaps: &gaps,
            }),
            0,
            None,
        )?;
        assert_eq!((r.tokens, mass), (18, 21));
        // Eleven ordinary targets by weight and three assignments of weight seven.
        assert!((f64::from(r.loss) - total / 32.).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn turn_pair_checks_masks_before_the_update_and_counts_equal_prefix_slots() -> TokenResult<()> {
    let (mut seq, mut weights, _) = trajectories();
    let mut m = model(4)?;
    let before = state(&m);
    let step = |m: &mut NeuralTokenModel, seq: &[Vec<usize>], w: &[Vec<u32>], k| {
        m.train_activity_language_turn_responses(
            trace()?,
            seq,
            NeuralBatchConfig {
                weights: Some(w),
                ..Default::default()
            },
            ResponseContrast { prefix: k, ..EXTRA },
            None,
            0,
            None,
        )
    };
    let mut bad = weights.clone();
    bad[1][0] = 0;
    assert!(step(&mut m, &seq, &bad, 1).is_err());
    for w in &mut bad {
        w.fill(0);
    }
    assert!(step(&mut m, &seq, &bad, 1).is_err());
    assert_eq!(m.inner.graph_optimizer.steps(), 0);
    assert_eq!(state(&m), before);
    seq[1][1] = seq[0][2]; // same first symbol, different second symbol
    weights[1][1] = 1;
    let mut other = model(4)?;
    assert_eq!(step(&mut m, &seq, &weights, 1)?.2, 14);
    seq[1][2] = 5;
    assert_eq!(step(&mut other, &seq, &weights, 2)?.2, 21);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn paired_turns_match_timed_cpu_updates_with_different_answer_lengths() -> TokenResult<()> {
    let device = CudaCompute::new(0)?.with_activity_index_reuse();
    let (q, w, g) = trajectories();
    let mut cpu = model(4)?;
    let mut gpu = model(4)?;
    for prefix in [1, 3] {
        let train = |m: &mut NeuralTokenModel, d, padding| {
            m.train_activity_language_turn_responses(
                trace()?,
                &q,
                NeuralBatchConfig {
                    device: d,
                    weights: Some(&w),
                    local: Some(LocalOja {
                        learning_rate: 0.03,
                    }),
                    ..Default::default()
                },
                ResponseContrast { prefix, ..EXTRA },
                Some(StimulusTiming { onset: 1, gaps: &g }),
                padding,
                Some(0.02),
            )
        };
        let (r, plan, mass) = train(&mut cpu, None, 0)?;
        let (v, actual, n) = train(&mut gpu, Some(&device), 4)?;
        assert_eq!(n, mass);
        assert_eq!(actual, plan);
        assert_eq!(r.tokens, v.tokens);
        assert!((v.loss - r.loss).abs() < 2e-6);
        let a = state(&cpu);
        let b = state(&gpu);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(&x, y)| (x - y).abs() < 2e-5));
    }
    Ok(())
}

#[test]
fn contrast_order_changes_only_the_chosen_pairing() -> TokenResult<()> {
    let (seq, gaps, weights) = examples();
    let mut m = model(4)?;
    let rule = trace()?;
    let run = |m: &mut NeuralTokenModel, order: &[usize]| {
        m.train_activity_language_response_pairs(
            rule,
            &seq,
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            EXTRA,
            Some(StimulusTiming {
                onset: 2,
                gaps: &gaps,
            }),
            0,
            None,
            false,
            order,
        )
    };
    let before = state(&m);
    for order in [
        &[][..],
        &[0, 2],
        &[0, 1, 1, 3],
        &[0, 1, 2],
        &[0, 1, 2, 3, 4, 5],
    ] {
        assert!(run(&mut m, order).is_err());
    }
    assert_eq!(m.inner.graph_optimizer.steps(), 0);
    assert_eq!(state(&m), before);

    let mut reversed = model(4)?;
    let mut adjacent = model(4)?;
    let mut permuted = model(4)?;
    let indices = [0usize, 3, 2, 1];
    let (actual, _, mass) = run(&mut m, &indices)?;
    let (checked, _, same) = run(&mut reversed, &[1, 2, 3, 0])?;
    assert_eq!(actual.loss, checked.loss);
    assert_eq!(mass, same);
    assert_eq!(state(&m), state(&reversed));
    // The aligned first labels differ twice. The second aligned labels
    // of rows 0 and 3 coincide. The adjacent baseline compares three sites.
    assert_eq!(mass, 14);
    assert_eq!(run(&mut adjacent, &[0, 1])?.2, 21);
    assert_ne!(state(&m), state(&adjacent));
    // Independent check by physically reordering the ordinary examples
    // along with their masks and pauses. Float reduction order may differ.
    let (expected, _, n) = permuted.train_activity_language_responses(
        rule,
        &indices.map(|i| seq[i].clone()),
        NeuralBatchConfig {
            weights: Some(&indices.map(|i| weights[i].clone())),
            ..Default::default()
        },
        EXTRA,
        Some(StimulusTiming {
            onset: 2,
            gaps: &indices.map(|i| gaps[i].clone()),
        }),
        0,
        None,
    )?;
    assert_eq!(mass, n);
    assert_eq!(actual.tokens, expected.tokens);
    assert!((actual.loss - expected.loss).abs() < 2e-6);
    let a = state(&m);
    let b = state(&permuted);
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(&x, y)| (x - y).abs() < 2e-5));
    Ok(())
}

#[test]
fn answer_spans_are_checked_on_actual_partners() -> TokenResult<()> {
    let q = vec![
        vec![0, 1, 0, 2],
        vec![1, 0, 2, 3],
        vec![0, 3, 0, 4],
        vec![2, 1, 0, 5],
    ];
    let weights = vec![vec![1, 0, 1], vec![0, 0, 1], vec![1, 0, 1], vec![0, 0, 1]];
    let mut m = model(4)?;
    let mut step = |order: &[usize]| {
        m.train_activity_language_response_pairs(
            trace()?,
            &q,
            NeuralBatchConfig {
                weights: Some(&weights),
                ..Default::default()
            },
            EXTRA,
            None,
            0,
            None,
            true,
            order,
        )
    };
    assert!(step(&[0, 1]).is_err());
    assert_eq!(step(&[0, 2, 1, 3])?.2, 21);
    assert_eq!(m.inner.graph_optimizer.steps(), 1);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn custom_pairing_repeats_on_cpu_and_cuda_across_short_and_long_blocks() -> TokenResult<()> {
    check_pairing(ResponsePairLoss::Assignment)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn separate_pairing_matches_cpu_across_recordings() -> TokenResult<()> {
    check_pairing(ResponsePairLoss::Separate)
}

#[cfg(feature = "cuda")]
fn check_pairing(loss: ResponsePairLoss) -> TokenResult<()> {
    let device = CudaCompute::new(0)?.with_activity_index_reuse();
    let (seq, gaps, weights) = examples();
    let mut q = seq.to_vec();
    let mut g = gaps.to_vec();
    let mut w = weights.to_vec();
    for i in 0..4 {
        q.push([vec![2; 8], seq[i].clone()].concat());
        g.push([vec![0; 8], gaps[i].clone()].concat());
        w.push([vec![0; 8], weights[i].clone()].concat());
    }
    let train = |m: &mut NeuralTokenModel, d, padding| {
        m.train_activity_language_response_pairs_with_loss(
            trace()?,
            &q,
            NeuralBatchConfig {
                device: d,
                weights: Some(&w),
                local: Some(LocalOja {
                    learning_rate: 0.03,
                }),
                ..Default::default()
            },
            EXTRA,
            Some(StimulusTiming { onset: 1, gaps: &g }),
            padding,
            Some(0.02),
            false,
            &[0, 3, 2, 1],
            loss,
        )
    };
    let mut cpu = model(4)?;
    let (r, _, n) = train(&mut cpu, None, 0)?;
    assert_eq!(n, 28);
    for pad in [3, 20] {
        let mut gpu = model(4)?;
        let before = state(&gpu);
        assert!(train(&mut gpu, Some(&device), 1).is_err());
        assert_eq!(state(&gpu), before);
        assert_eq!(gpu.inner.graph_optimizer.steps(), 0);
        let (p, _, weight) = train(&mut gpu, Some(&device), pad)?;
        assert_eq!(weight, n);
        assert_eq!(p.tokens, r.tokens);
        assert!((p.loss - r.loss).abs() < 2e-6);
        let a = state(&cpu);
        let b = state(&gpu);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(&x, y)| (x - y).abs() < 2e-5));
    }
    Ok(())
}
