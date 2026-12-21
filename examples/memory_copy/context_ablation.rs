use super::{
    COPY_WIDTH, DELAYS, EPOCHS, ModelSize, NonZeroUsize, SEEDS, TRAIN_ROWS, TokenModel,
    TokenResult, VALIDATION_ROWS, VOCABULARY, parameter_count, score_reports,
    shuffled_copy_sequences,
};
use nerva_token::{
    AssociativeKeyProjection, AssociativeReadout, AssociativeWriteRule, AttentionReadout,
    DeclarativeReadout, MultiScaleReadout, WindowAttentionSelection,
};
use std::time::Instant;

fn readouts(width: usize) -> [(&'static str, DeclarativeReadout, usize); 4] {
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

pub(super) fn run() -> TokenResult<()> {
    println!(
        "delay,seed,variant,updates,model_parameters,context_state_floats,split,targets,loss,accuracy,training_ms,inference_median_ms"
    );
    for delay in DELAYS {
        let data = shuffled_copy_sequences(delay);
        let (train, heldout) = data.split_at(TRAIN_ROWS);
        let (validation, test) = heldout.split_at(VALIDATION_ROWS);
        let size = ModelSize {
            neurons: 32,
            layers: 4,
            degree: 4,
            steps: 4,
            context_length: train[0].len() as u64,
            vocabulary_size: VOCABULARY as u64,
        };
        let first = COPY_WIDTH + delay;
        for (index, seed) in SEEDS.into_iter().enumerate() {
            let mut model = TokenModel::from_size_with_seed(size, seed)?.into_model();
            let start = Instant::now();
            for _ in 0..EPOCHS {
                model.train_batch_supervised_suffix(train, first)?;
            }
            let training_ms = start.elapsed().as_secs_f64() * 1_000.0;
            model.enter_inference();
            let width = model.config().readout_width;
            if width != 8 {
                return Err("matched context sizes require eight readout features".into());
            }
            let parameters = parameter_count(&model, 0);
            let mut candidates = readouts(width);
            let order = index % candidates.len();
            candidates.rotate_left(order);
            for (variant, readout, state_floats) in candidates {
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
                    println!(
                        "{delay},{seed},{variant},{EPOCHS},{parameters},{state_floats},{split},{targets},{loss:.6},{accuracy:.6},{training_ms:.3},{inference_ms:.3}"
                    );
                }
            }
        }
    }
    Ok(())
}
