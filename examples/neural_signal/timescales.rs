//! Individual recurrent factors in direct graph neurons.
use super::{NeuralTokenModel, SplitMix64, TokenResult, VOCAB};
use std::fmt::Write;

pub const HEADER: &str =
    "\tprofile\tinput_memory\toutput_memory\tcore_memory\tmemory_sd\tmemory_min\tmemory_max";

pub fn prepare(model: &mut NeuralTokenModel, profile: &str, seed: u64) -> TokenResult<()> {
    let n = model.execution().edges().rows();
    let ports = VOCAB * 2;
    let mut values = vec![0.6_f32; n];
    match profile {
        "shared" => return Ok(()),
        "local" => values.fill(0.3),
        "mid" => (),
        "mixed" => {
            let mut rng = SplitMix64::new(seed ^ 0x4d45_4d4f_5259);
            for range in [0..VOCAB, VOCAB..ports, ports..n] {
                let rows = &mut values[range];
                let half = rows.len() / 2;
                rows[..half].fill(0.3);
                rows[half..2 * half].fill(0.9);
                for i in (1..rows.len()).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    rows.swap(i, j);
                }
            }
        }
        "fast-ports" | "slow-ports" => {
            let factor = if profile == "fast-ports" { 0.3 } else { 0.9 };
            values[..ports].fill(factor);
            values[ports..].fill((0.6 * n as f32 - factor * ports as f32) / (n - ports) as f32);
        }
        _ => return Err("unsupported cell time scale profile".into()),
    }
    // Both graph factories assign input ids first, then output ids, then core.
    assert!(
        model
            .execution()
            .neuron_ids()
            .iter()
            .enumerate()
            .all(|(i, id)| id.get() == i as u64)
    );
    model.set_trainable_cell_memory(|id| values[id.get() as usize])
}

pub fn summary(model: &NeuralTokenModel, profile: Option<&str>) -> String {
    let Some(profile) = profile else {
        return String::new();
    };
    let lane = model.execution();
    let base = lane.continuous_params().unwrap().memory;
    let offsets = lane.continuous_memory_offsets();
    let m: Vec<_> = lane
        .neuron_ids()
        .iter()
        .map(|id| f64::from(base + offsets.get(id).copied().unwrap_or_default()))
        .collect();
    let avg = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let mean = avg(&m);
    let variance = m.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / m.len() as f64;
    let mut result = format!("\t{profile}");
    for x in [
        avg(&m[..VOCAB]),
        avg(&m[VOCAB..2 * VOCAB]),
        avg(&m[2 * VOCAB..]),
        variance.sqrt(),
        m.iter().copied().fold(f64::INFINITY, f64::min),
        m.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    ] {
        assert!(x.is_finite());
        write!(result, "\t{x:.9}").unwrap();
    }
    result
}

#[test]
fn init_controls_match_the_required_mean_and_original_trajectory() -> TokenResult<()> {
    use super::{NeuralTokenConfig, regions, trace};
    let (graph, inputs, outputs) = regions::build("broad", 13701)?;
    let mut model =
        NeuralTokenModel::from_network(graph, inputs, outputs, NeuralTokenConfig::default())?;
    let batch = [vec![2, 4, 0, 1]];
    let rule = trace()?;
    let start = model.evaluate_activity_language(rule, &batch)?.loss;
    for profile in ["local", "mid", "mixed", "fast-ports", "slow-ports"] {
        prepare(&mut model, profile, 13701)?;
        let offsets = model.execution().continuous_memory_offsets();
        assert_eq!(offsets.len(), 1000);
        let mean = offsets.values().map(|&x| f64::from(x) + 0.3).sum::<f64>() / 1000.;
        let expected = if profile == "local" { 0.3 } else { 0.6 };
        assert!((mean - expected).abs() < 1e-6);
        if profile == "local" {
            assert_eq!(start, model.evaluate_activity_language(rule, &batch)?.loss);
        }
    }
    assert!(prepare(&mut model, "unknown", 0).is_err());
    Ok(())
}
