use super::{
    COPY_WIDTH, DELAYS, EPOCHS, ModelSize, NonZeroUsize, SEEDS, TRAIN_ROWS, TokenModel,
    TokenResult, VALIDATION_ROWS, VOCABULARY, parameter_count, score_reports,
    shuffled_copy_sequences,
};
use nerva::{framework::mechanism::{AssociativeReadOrder, RmsGate}, training::Sgd};
use nerva_token::{
    AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, AttentionReadout,
    DeclarativeReadout, MultiScaleReadout, RmsGateTraining, WindowAttentionSelection,
};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Study {
    Frozen,
    Joint,
    Cascade,
    Parallel,
    Routed,
    Gates,
    FittedGate,
}

type Candidate = (&'static str, DeclarativeReadout, usize);

fn readouts(width: usize) -> [Candidate; 4] {
    let mix = 0.35;
    let window = NonZeroUsize::new(2).unwrap();
    let projection = AssociativeKeyProjection::BlockMean(window);
    [
        ("backbone", DeclarativeReadout::Backbone, 0),
        (
            "state-space",
            DeclarativeReadout::MultiScale(MultiScaleReadout {
                retentions: vec![0.5, 0.75, 0.9, 0.99],
                mix,
            }),
            width * 4,
        ),
        (
            "associative",
            DeclarativeReadout::Associative {
                options: AssociativeReadout {
                    retention: 0.9,
                    mix,
                    write_rule: AssociativeWriteRule::Delta,
                },
                key_projection: projection,
            },
            width * projection.encoded_width(width),
        ),
        (
            "attention",
            DeclarativeReadout::Attention {
                options: AttentionReadout {
                    window,
                    mix,
                    rotary_base: None,
                },
                selection: WindowAttentionSelection::Dense,
            },
            2 * width * window.get(),
        ),
    ]
}

fn composed_readouts(width: usize, include_parallel: bool) -> Vec<Candidate> {
    let mix = 0.35;
    let state_space = DeclarativeReadout::MultiScale(MultiScaleReadout {
        retentions: vec![0.75, 0.99],
        mix,
    });
    let key_projection = AssociativeKeyProjection::BlockMean(NonZeroUsize::new(4).unwrap());
    let associative = DeclarativeReadout::Associative {
        options: AssociativeReadout {
            retention: 0.9,
            mix,
            write_rule: AssociativeWriteRule::Delta,
        },
        key_projection,
    };
    let state_space_size = width * 2;
    let associative_size = width * key_projection.encoded_width(width);
    let total = state_space_size + associative_size;
    let mut candidates = vec![
        ("half-state-space", state_space.clone(), state_space_size),
        ("half-associative", associative.clone(), associative_size),
        (
            "state-space-then-associative",
            DeclarativeReadout::Cascade(vec![state_space.clone(), associative.clone()]),
            total,
        ),
        (
            "associative-then-state-space",
            DeclarativeReadout::Cascade(vec![associative.clone(), state_space.clone()]),
            total,
        ),
    ];
    if include_parallel {
        candidates.push((
            "parallel",
            DeclarativeReadout::Parallel {
                left: Box::new(state_space),
                right: Box::new(associative),
                right_weight: 0.5,
            },
            total,
        ));
    }
    candidates
}

fn train(
    model: &mut TokenModel,
    readout: &mut DeclarativeReadout,
    sequences: &[Vec<usize>],
    first: usize,
) -> TokenResult<f64> {
    let tape_budget =
        NonZeroUsize::new(sequences[0].len() - 1).expect("nonempty prediction sequence");
    let retention = Sgd::new(0.1)?;
    let start = Instant::now();
    let order = match readout {
        DeclarativeReadout::AssociativeReadBeforeWrite { .. }
        | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(_) => AssociativeReadOrder::BeforeWrite,
        _ => AssociativeReadOrder::AfterWrite,
    };
    for _ in 0..EPOCHS {
        match readout {
            DeclarativeReadout::Backbone => {
                model.train_batch_supervised_suffix(sequences, first)?;
            }
            DeclarativeReadout::MultiScale(options) => {
                model.train_batch_with_memory_on_suffix(
                    sequences,
                    options,
                    retention,
                    tape_budget,
                    first,
                )?;
            }
            DeclarativeReadout::GatedAssociative(readout) => {
                model.train_batch_with_gated_associative_memory_on_suffix(
                    sequences,
                    readout,
                    Some(retention),
                    Some(retention),
                    tape_budget,
                    first,
                )?;
            }
            DeclarativeReadout::AddressedAssociative(readout)
            | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => {
                let addresses = matches!(
                    readout.addresses,
                    nerva_token::AssociativeAddresses::Linear { .. }
                );
                let gate = readout.gate.is_some();
                model.train_batch_with_addressed_associative_memory_with_order_on_suffix(
                    sequences,
                    readout,
                    (nerva_token::AssociativeTrainingRates {
                        retention: Some(retention),
                        addresses: addresses.then_some(retention),
                        gate: gate.then_some(retention),
                    }, order),
                    tape_budget,
                    first,
                )?;
            }
            DeclarativeReadout::Associative {
                options,
                key_projection,
            } | DeclarativeReadout::AssociativeReadBeforeWrite { options, key_projection } => {
                model.train_batch_with_projected_associative_memory_with_order_on_suffix(
                    sequences,
                    options,
                    (*key_projection, order),
                    retention,
                    tape_budget,
                    first,
                )?;
            }
            DeclarativeReadout::Attention {
                options,
                selection: WindowAttentionSelection::Dense,
            } => {
                model.train_batch_with_attention_on_suffix(sequences, *options, first)?;
            }
            DeclarativeReadout::Attention { .. } => {
                return Err("joint comparison uses dense window attention".into());
            }
            DeclarativeReadout::Cascade(_)
            | DeclarativeReadout::Parallel { .. }
            | DeclarativeReadout::Conditional { .. }
            | DeclarativeReadout::SoftGate { .. } => {
                return Err("composed context comparison uses a frozen backbone".into());
            }
        }
    }
    Ok(start.elapsed().as_secs_f64() * 1_000.0)
}

fn calibrate_rms(model: &mut TokenModel, training: &[Vec<usize>]) -> TokenResult<(f32, f32)> {
    let mut rms = Vec::new();
    for sequence in training {
        model.reset_state()?;
        for pair in sequence.windows(2) {
            let features = model.forward(pair[0])?.features;
            let energy = features
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>();
            rms.push((energy / features.len() as f64).sqrt());
        }
    }
    rms.sort_by(f64::total_cmp);
    let median = (rms[rms.len() / 2] + rms[(rms.len() - 1) / 2]) * 0.5;
    let width = (0.5 * (rms[rms.len() * 3 / 4] - rms[rms.len() / 4])) as f32;
    Ok((median as f32, width.max(f32::EPSILON)))
}

pub(super) fn run(study: Study) -> TokenResult<()> {
    let joint = study == Study::Joint;
    let common = "delay,seed,variant,updates,model_parameters,context_state_floats,split,targets,loss,accuracy,training_ms,inference_median_ms";
    let fit_gate = study == Study::FittedGate;
    let include_soft = matches!(study, Study::Gates | Study::FittedGate);
    let profiled = study == Study::Routed || include_soft;
    const GATE_UPDATES: usize = 20;
    if profiled {
        let header = format!(
            "{common},rms_threshold,calibration_ms,executed_tokens,callbacks,node_visits,high,low"
        );
        if fit_gate {
            println!(
                "{header},soft_width,gate_updates,fitted_center,fitted_width,gate_fit_ms,initial_fit_loss,final_fit_loss"
            );
        } else if include_soft {
            println!("{header},soft_width");
        } else {
            println!("{header}");
        }
    } else {
        println!("{common}");
    }
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (training, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: training[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        let first = COPY_WIDTH + delay;
        for (index, seed) in SEEDS.into_iter().enumerate() {
            let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let initial = joint.then(|| model.training_checkpoint()).transpose()?;
            let shared_training_ms = if joint {
                0.0
            } else {
                train(
                    &mut model,
                    &mut DeclarativeReadout::Backbone,
                    training,
                    first,
                )?
            };
            let width = model.config().readout_width;
            if width != 8 {
                return Err("matched context sizes require eight readout features".into());
            }
            let mut candidates = Vec::from(readouts(width));
            if matches!(study, Study::Cascade | Study::Parallel) {
                candidates.extend(composed_readouts(width, study == Study::Parallel));
            }
            let calibration = if profiled {
                let start = Instant::now();
                let (threshold, width) = calibrate_rms(&mut model, training)?;
                let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
                // Keep the backbone and the always-on version as controls.
                candidates.truncate(2);
                let memory = candidates[1].1.clone();
                let state_floats = candidates[1].2;
                candidates.push((
                    "routed-state-space",
                    DeclarativeReadout::Conditional {
                        min_rms: threshold,
                        when_high: Box::new(memory.clone()),
                        when_low: Box::new(DeclarativeReadout::Backbone),
                    },
                    state_floats,
                ));
                if include_soft {
                    candidates.extend([
                        (
                            "soft-state-space",
                            DeclarativeReadout::SoftGate {
                                rms_center: threshold,
                                rms_width: width,
                                when_high: Box::new(memory.clone()),
                                when_low: Box::new(DeclarativeReadout::Backbone),
                            },
                            state_floats,
                        ),
                        (
                            "fixed-mix-state-space",
                            DeclarativeReadout::Parallel {
                                left: Box::new(DeclarativeReadout::Backbone),
                                right: Box::new(memory),
                                right_weight: 0.5,
                            },
                            state_floats,
                        ),
                    ]);
                }
                Some((threshold, width, elapsed))
            } else {
                None
            };
            let fit = if fit_gate {
                let (center, width, _) =
                    calibration.expect("gate study calibrates its initial values");
                let DeclarativeReadout::MultiScale(memory) = &candidates[1].1 else {
                    return Err("gate study requires a state-space reference".into());
                };
                let settings = RmsGateTraining {
                    center_bounds: 0.0..=(center + 4.0 * width),
                    width_bounds: (0.25 * width)..=(4.0 * width),
                    optimizer: Sgd::new(0.1)?,
                    segment_size: NonZeroUsize::new(16).unwrap(),
                };
                let mut gate = RmsGate::new(center, width)?;
                let start = Instant::now();
                let mut initial_fit_loss = 0.0;
                for update in 0..GATE_UPDATES {
                    let (report, next) = model
                        .train_declarative_memory_gate(training, first, memory, gate, &settings)?;
                    if update == 0 {
                        initial_fit_loss = report.loss;
                    }
                    gate = next;
                }
                let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
                let fitted = DeclarativeReadout::SoftGate {
                    rms_center: gate.center(),
                    rms_width: gate.width(),
                    when_high: Box::new(DeclarativeReadout::MultiScale(memory.clone())),
                    when_low: Box::new(DeclarativeReadout::Backbone),
                };
                let (final_fit_loss, _, _) = score_reports(
                    model
                        .evaluate_declarative_batch(training, first, fitted.clone())?
                        .into_iter()
                        .map(Ok),
                )?;
                candidates.push(("fitted-state-space", fitted, candidates[1].2));
                Some((gate, elapsed, initial_fit_loss, final_fit_loss))
            } else {
                None
            };
            if !joint {
                model.enter_inference();
            }
            let order = index % candidates.len();
            candidates.rotate_left(order);
            for (variant, mut readout, state_floats) in candidates {
                let training_ms = if let Some(checkpoint) = &initial {
                    model = TokenModel::from_checkpoint(checkpoint)?;
                    let elapsed = train(&mut model, &mut readout, training, first)?;
                    model.enter_inference();
                    elapsed
                } else {
                    shared_training_ms
                };
                let extra_parameters = if joint {
                    match &readout {
                        DeclarativeReadout::MultiScale(options) => options.retentions.len(),
                        DeclarativeReadout::Associative { .. } => 1,
                        _ => 0,
                    }
                } else if variant == "fitted-state-space" {
                    2
                } else {
                    0
                };
                let parameters = parameter_count(&model, extra_parameters);
                for (split, sequences) in [("validation", validation), ("test", test)] {
                    let evaluate = |model: &mut TokenModel| {
                        score_reports(
                            model
                                .evaluate_declarative_batch(sequences, first, readout.clone())?
                                .into_iter()
                                .map(Ok),
                        )
                    };
                    let reference = evaluate(&mut model)?;
                    let mut durations = [0.0; 5];
                    for elapsed in &mut durations {
                        let start = Instant::now();
                        let result = evaluate(&mut model)?;
                        *elapsed = start.elapsed().as_secs_f64() * 1_000.0;
                        if result != reference {
                            return Err(
                                "repeated inference changed the validation or test scores".into()
                            );
                        }
                    }
                    durations.sort_by(f64::total_cmp);
                    let (loss, accuracy, targets) = reference;
                    let inference_ms = durations[2];
                    let extra = if let Some((threshold, width, calibration_ms)) = calibration {
                        let profiles = model.evaluate_declarative_batch_profiled(
                            sequences,
                            first,
                            readout.clone(),
                        )?;
                        let measured =
                            score_reports(profiles.iter().map(|p| Ok((p.report, p.correct))))?;
                        if measured != reference {
                            return Err("profiling changed evaluation scores".into());
                        }
                        let executed: usize = profiles.iter().map(|p| p.executed_tokens).sum();
                        let calls: usize = profiles.iter().map(|p| p.executed.calls).sum();
                        let visits: usize = profiles.iter().map(|p| p.executed.node_visits).sum();
                        let high: usize = profiles
                            .iter()
                            .flat_map(|p| p.executed.decisions.values())
                            .map(|decision| decision.when_true)
                            .sum();
                        let low: usize = profiles
                            .iter()
                            .flat_map(|p| p.executed.decisions.values())
                            .map(|decision| decision.when_false)
                            .sum();
                        if variant == "routed-state-space" && high + low != executed {
                            return Err("routed variant must make one decision per token".into());
                        }
                        let statistics = format!(
                            ",{threshold:.9},{calibration_ms:.3},{executed},{calls},{visits},{high},{low}"
                        );
                        if let Some((gate, elapsed, initial_loss, final_loss)) = fit {
                            if variant == "fitted-state-space" {
                                format!(
                                    "{statistics},{width:.9},{GATE_UPDATES},{:.9},{:.9},{elapsed:.3},{initial_loss:.6},{final_loss:.6}",
                                    gate.center(),
                                    gate.width()
                                )
                            } else {
                                format!("{statistics},{width:.9},0,,,,,")
                            }
                        } else if include_soft {
                            format!("{statistics},{width:.9}")
                        } else {
                            statistics
                        }
                    } else {
                        String::new()
                    };
                    println!(
                        "{delay},{seed},{variant},{EPOCHS},{parameters},{state_floats},{split},{targets},{loss:.6},{accuracy:.6},{training_ms:.3},{inference_ms:.3}{extra}"
                    );
                }
            }
        }
    }
    Ok(())
}
