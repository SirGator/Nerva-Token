use nerva::runtime::iterative::HaltingConfig;
use nerva_token::{ModelSize, MultiScaleReadout, TokenModel, TokenResult};
use std::time::Instant;

fn main() -> TokenResult<()> {
    let cuda = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--cuda") => true,
        Some(_) => return Err("expected --cuda or no argument".into()),
    };
    #[cfg(not(feature = "cuda"))]
    if cuda {
        return Err("--cuda requires the cuda feature".into());
    }
    const MAX_STEPS: u32 = 4;
    let memory = MultiScaleReadout {
        retentions: vec![0.75, 0.99],
        mix: 0.35,
    };
    let prefix: Vec<_> = (0..64).map(|i| (3 * i + 1) % 16).collect();
    let suffixes: Vec<Vec<_>> = (0..16)
        .map(|branch| (0..branch % 9).map(|i| (branch + 5 * i) % 16).collect())
        .collect();
    let sequences: Vec<Vec<_>> = (0..16)
        .map(|branch| (0..32).map(|i| (branch + 3 * i + i / 7) % 16).collect())
        .collect();

    println!(
        "seed,neurons,policy,repetition,token_waves,token_transitions,lane_iterations,packed_iterations,changed_sequences,probe_mean_loss,time_us"
    );
    for seed in [11, 37, 91] {
        for neurons in [256, 1024] {
            let mut model = TokenModel::from_size_with_seed(
                ModelSize {
                    neurons,
                    layers: 4,
                    degree: 4,
                    steps: u64::from(MAX_STEPS),
                    context_length: 80,
                    vocabulary_size: 16,
                },
                seed,
            )?
            .into_model();
            #[cfg(feature = "cuda")]
            if cuda {
                model.use_cuda(0)?;
            }
            let baseline = model.greedy_declarative_branches_packed(
                &prefix,
                &suffixes,
                8,
                Some(memory.clone()),
            )?;
            let policies = [
                ("fixed", HaltingConfig::fixed(MAX_STEPS)),
                ("tol-0.01", HaltingConfig::convergence(1, MAX_STEPS, 0.01)),
                ("tol-0.1", HaltingConfig::convergence(1, MAX_STEPS, 0.1)),
            ];
            for (name, policy) in policies {
                model.use_halting(policy)?;
                let probe =
                    model.evaluate_declarative_batch_packed(&sequences, 0, Some(memory.clone()))?;
                let loss =
                    probe.iter().map(|(report, _)| report.loss).sum::<f32>() / probe.len() as f32;
                let serial = model.greedy_declarative_branches(
                    &prefix,
                    &suffixes,
                    8,
                    Some(memory.clone()),
                )?;
                for repetition in 0..=4 {
                    let start = Instant::now();
                    let (generated, profile) = model.greedy_declarative_branches_packed_profiled(
                        &prefix,
                        &suffixes,
                        8,
                        Some(memory.clone()),
                    )?;
                    let elapsed = start.elapsed().as_micros();
                    if generated != serial {
                        return Err(format!(
                            "packed generation differs for {seed}, {neurons}, {name}"
                        )
                        .into());
                    }
                    let changed = generated
                        .iter()
                        .zip(&baseline)
                        .filter(|(a, b)| a != b)
                        .count();
                    if repetition > 0 {
                        println!(
                            "{seed},{neurons},{name},{repetition},{},{},{},{},{changed},{loss},{elapsed}",
                            profile.token_waves,
                            profile.token_transitions,
                            profile.lane_iterations,
                            profile.packed_iterations,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
