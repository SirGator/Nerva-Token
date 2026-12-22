//! Controlled recall across unseen delays using fixed or advancing read addresses.

use super::{
    COPY_WIDTH, TRAIN_ROWS, VALIDATION_ROWS, VOCABULARY, grouped_retention::score_with,
    shuffled_copy_sequences,
};
use nerva::framework::mechanism::{OrderedAddresses, OrderedReadOrder};
use nerva_token::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeReadout,
    AssociativeTrainingRates, AssociativeWriteRule, ModelSize, OrderedAssociativeReadout,
    OrderedRecallAddresses, TokenMemorySession, TokenModel, TokenResult,
};
use std::{num::NonZeroUsize, time::Instant};

const TRAIN_DELAYS: [usize; 2] = [0, 16];
const TEST_DELAYS: [usize; 5] = [0, 16, 64, 256, 1024];
const TRAIN_UPDATES: usize = 120;
const MARKER: usize = VOCABULARY;
const WRITE_MASK: [bool; VOCABULARY + 1] = [true, true, true, false, false];

fn labeled_rows(delay: usize) -> Vec<Vec<usize>> {
    let mut rows = shuffled_copy_sequences(delay);
    for row in &mut rows {
        row[COPY_WIDTH + delay] = MARKER;
    }
    rows
}

enum Readout {
    Backbone,
    Content(AddressedAssociativeReadout),
    Ordered(OrderedAssociativeReadout),
}

impl Readout {
    fn session<'a>(&self, model: &'a mut TokenModel) -> TokenResult<TokenMemorySession<'a>> {
        match self {
            Readout::Backbone => model.associative_memory_session(AssociativeReadout {
                retention: 1.0,
                mix: 0.0,
                write_rule: AssociativeWriteRule::Delta,
            }),
            Readout::Content(readout) => {
                model.masked_associative_memory_session(readout.clone(), &WRITE_MASK)
            }
            Readout::Ordered(readout) => model.ordered_associative_memory_session(readout.clone()),
        }
    }
}

pub(super) fn run() -> TokenResult<()> {
    let train = TRAIN_DELAYS.map(labeled_rows);
    let evaluations = TEST_DELAYS.map(labeled_rows);
    let size = ModelSize {
        neurons: 32,
        layers: 4,
        degree: 4,
        steps: 2,
        context_length: evaluations.last().unwrap()[0].len() as u64,
        vocabulary_size: (VOCABULARY + 1) as u64,
    };
    let options = AssociativeReadout {
        retention: 1.0,
        mix: 0.75,
        write_rule: AssociativeWriteRule::Delta,
    };
    let limit = NonZeroUsize::new(train[1][0].len() - 1).unwrap();
    println!(
        "seed,arm,train_updates,train_targets,train_seconds,state_floats,split,delay,examples,exact,first_correct,generated_correct,teacher_forced_correct,swapped_exact,first_loss,swap_margin"
    );
    for seed in [7, 29, 71] {
        let checkpoint = TokenModel::from_size_with_seed(size, seed)?
            .into_model()
            .training_checkpoint()?;
        let ordered = |read_order| {
            Readout::Ordered(OrderedAssociativeReadout {
                options,
                addresses: OrderedRecallAddresses {
                    order: OrderedAddresses {
                        capacity: NonZeroUsize::new(COPY_WIDTH).unwrap(),
                        read_order,
                    },
                    marker: MARKER,
                    write_mask: WRITE_MASK.to_vec(),
                },
            })
        };
        for (arm, mut readout) in [
            ("backbone", Readout::Backbone),
            (
                "content",
                Readout::Content(AddressedAssociativeReadout {
                    options,
                    addresses: AssociativeAddresses::Block(NonZeroUsize::new(2).unwrap().into()),
                    gate: None,
                }),
            ),
            ("fixed-first", ordered(OrderedReadOrder::First)),
            ("in-order", ordered(OrderedReadOrder::InOrder)),
        ] {
            let mut model = TokenModel::from_checkpoint(&checkpoint)?;
            let state_floats = readout.session(&mut model)?.stored_values();
            let time = Instant::now();
            let mut targets = 0;
            for update in 0..TRAIN_UPDATES {
                let i = update % TRAIN_DELAYS.len();
                let first = COPY_WIDTH + TRAIN_DELAYS[i];
                let batch = &train[i][..TRAIN_ROWS];
                let report = match &mut readout {
                    Readout::Backbone => model.train_batch_supervised_suffix(batch, first)?,
                    Readout::Content(readout) => model
                        .train_batch_with_masked_associative_memory_on_suffix(
                            batch,
                            readout,
                            AssociativeTrainingRates::default(),
                            limit,
                            first,
                            &WRITE_MASK,
                        )?,
                    Readout::Ordered(readout) => model
                        .train_batch_with_ordered_associative_memory_on_suffix(
                            batch, readout, None, limit, first,
                        )?,
                };
                targets += report.tokens;
            }
            let seconds = time.elapsed().as_secs_f64();
            if targets != TRAIN_UPDATES * TRAIN_ROWS * COPY_WIDTH {
                return Err("unequal ordered-recall training budget".into());
            }
            for (&delay, rows) in TEST_DELAYS.iter().zip(&evaluations) {
                let prompt = COPY_WIDTH + delay + 1;
                let (_, unseen) = rows.split_at(TRAIN_ROWS);
                let (validation, test) = unseen.split_at(VALIDATION_ROWS);
                for (split, cases) in [("validation", validation), ("test", test)] {
                    if split == "validation" && !TRAIN_DELAYS.contains(&delay) {
                        continue;
                    }
                    let result = score_with(
                        &mut model,
                        cases,
                        prompt,
                        |model, prompt| readout.session(model)?.greedy(prompt, COPY_WIDTH),
                        |model, sequence| {
                            readout.session(model)?.score_suffix(sequence, prompt - 1)
                        },
                    )?;
                    let cases = cases.len();
                    println!(
                        "{seed},{arm},{TRAIN_UPDATES},{targets},{seconds:.6},{state_floats},{split},{delay},{cases},{},{},{},{},{},{:.9},{:.9}",
                        result.exact,
                        result.first_correct,
                        result.generated_correct,
                        result.teacher_forced_correct,
                        result.swapped_exact,
                        result.first_loss / cases as f64,
                        result.swap_margin / cases as f64,
                    );
                }
            }
        }
    }
    Ok(())
}
