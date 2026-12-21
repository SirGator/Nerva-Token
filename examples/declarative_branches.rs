use nerva_token::{ModelSize, MultiScaleReadout, TokenModel, TokenResult};
use std::time::{Duration, Instant};

fn measure<T>(run: impl FnOnce() -> TokenResult<T>) -> TokenResult<(T, Duration)> {
    let start = Instant::now();
    let result = run()?;
    Ok((result, start.elapsed()))
}

fn main() -> TokenResult<()> {
    let mut cuda = false;
    let mut scaling = false;
    let mut ragged = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--cuda" => cuda = true,
            "--scaling" => scaling = true,
            "--ragged" => ragged = true,
            _ => return Err(format!("unknown benchmark option {argument}").into()),
        }
    }
    let sizes: &[u64] = if scaling { &[1024, 4096] } else { &[32, 256] };
    let prefixes: &[usize] = if scaling { &[64] } else { &[4, 64] };
    let widths: &[usize] = if scaling { &[4, 16, 32] } else { &[1, 4, 16] };
    #[cfg(not(feature = "cuda"))]
    if cuda {
        return Err("--cuda requires the cuda feature".into());
    }
    const VOCAB: usize = 16;
    const SUFFIX: usize = 4;
    const GENERATED: usize = 8;
    let memory = MultiScaleReadout {
        retentions: vec![0.75, 0.99],
        mix: 0.35,
    };
    println!(
        "seed,neurons,edges,prefix,branches,repetition,replay_steps,shared_steps,replay_us,shared_us,packed_us"
    );
    for seed in [11, 37, 91] {
        for &neurons in sizes {
            let mut model = TokenModel::from_size_with_seed(
                ModelSize {
                    neurons,
                    layers: 4,
                    degree: 4,
                    steps: 4,
                    context_length: 64
                        + (if ragged { 2 * SUFFIX } else { SUFFIX } + GENERATED) as u64,
                    vocabulary_size: VOCAB as u64,
                },
                seed,
            )?
            .into_model();
            #[cfg(feature = "cuda")]
            if cuda {
                model.use_cuda(0)?;
            }
            let edges = model.execution().edges().len();
            for &prefix_len in prefixes {
                let prefix: Vec<_> = (0..prefix_len).map(|i| (i * 3 + 1) % VOCAB).collect();
                for &branches in widths {
                    let suffixes: Vec<Vec<_>> = (0..branches)
                        .map(|branch| {
                            let length = if ragged {
                                branch % (2 * SUFFIX + 1)
                            } else {
                                SUFFIX
                            };
                            (0..length)
                                .map(|i| (branch + i * (5 + branch / VOCAB)) % VOCAB)
                                .collect()
                        })
                        .collect();
                    let prompts: Vec<_> = suffixes
                        .iter()
                        .map(|suffix| [prefix.as_slice(), suffix.as_slice()].concat())
                        .collect();
                    let continuation_steps =
                        suffixes.iter().map(Vec::len).sum::<usize>() + branches * GENERATED;
                    let replay_steps = branches * prefix_len + continuation_steps;
                    let shared_steps = prefix_len + continuation_steps;
                    let replay = |model: &mut TokenModel| {
                        prompts
                            .iter()
                            .map(|prompt| {
                                model.greedy_declarative(prompt, GENERATED, Some(memory.clone()))
                            })
                            .collect::<TokenResult<Vec<_>>>()
                    };
                    let shared = |model: &mut TokenModel| {
                        model.greedy_declarative_branches(
                            &prefix,
                            &suffixes,
                            GENERATED,
                            Some(memory.clone()),
                        )
                    };
                    for repetition in 0..=4 {
                        let ((replayed, replay_time), (forked, shared_time)) =
                            if repetition % 2 == 0 {
                                (
                                    measure(|| replay(&mut model))?,
                                    measure(|| shared(&mut model))?,
                                )
                            } else {
                                let shared_result = measure(|| shared(&mut model))?;
                                (measure(|| replay(&mut model))?, shared_result)
                            };
                        let (packed, packed_time) = measure(|| {
                            model.greedy_declarative_branches_packed(
                                &prefix,
                                &suffixes,
                                GENERATED,
                                Some(memory.clone()),
                            )
                        })?;
                        if replayed != forked || replayed != packed {
                            return Err(format!("generation differs for seed {seed}, {neurons} neurons, prefix {prefix_len}, {branches} branches").into());
                        }
                        if repetition > 0 {
                            println!(
                                "{seed},{neurons},{edges},{prefix_len},{branches},{repetition},{replay_steps},{shared_steps},{},{},{}",
                                replay_time.as_micros(),
                                shared_time.as_micros(),
                                packed_time.as_micros()
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
