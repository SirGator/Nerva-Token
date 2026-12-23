//! Preflight for planned training budgets without constructing a model.

use nerva_token::{BackboneCost, TokenResult};
use std::num::{NonZeroU64, NonZeroU128};

const GIB: u128 = 1 << 30;
const DAY_SECONDS: f64 = 86_400.0;
const FAMILY: [(&str, u128); 8] = [
    ("Micro", 100_000),
    ("Small", 1_000_000),
    ("Medium", 5_000_000),
    ("Large", 20_000_000),
    ("XL", 100_000_000),
    ("XXL", 500_000_000),
    ("Ultra", 1_000_000_000),
    ("Ultra 7B", 7_000_000_000),
];

#[derive(Debug, PartialEq, Eq)]
struct ParameterBytes {
    fp32: u128,
    fp16: u128,
    int8: u128,
    int4: u128,
    fp32_adamw: u128,
}

fn parameter_bytes(parameters: u128) -> Option<ParameterBytes> {
    Some(ParameterBytes {
        fp32: parameters.checked_mul(4)?,
        fp16: parameters.checked_mul(2)?,
        int8: parameters,
        int4: parameters.div_ceil(2),
        fp32_adamw: parameters.checked_mul(16)?,
    })
}

fn positive_finite(value: f64, name: &str) -> TokenResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{name} must be finite and positive").into())
    }
}

fn family(
    vram_gib: NonZeroU64,
    observed_targets: NonZeroU64,
    observed_seconds: f64,
    scenario_tps: f64,
) -> TokenResult<()> {
    let measured_seconds = positive_finite(observed_seconds, "observed seconds")?;
    let observed_tps = positive_finite(
        observed_targets.get() as f64 / measured_seconds,
        "observed rate",
    )?;
    let scenario_tps = positive_finite(scenario_tps, "scenario rate")?;
    let vram = u128::from(vram_gib.get()) * GIB;
    println!(
        "model\tparameters\tpilot_targets\tpretrain_targets\tfp32_bytes\tfp16_bytes\tint8_bytes\tint4_bytes\tfp32_adamw_bytes\tfp32_adamw_exceeds_vram\tobserved_targets_per_second\tscenario_targets_per_second\tpilot_days_at_observed_rate\tpretrain_days_at_observed_rate\tpretrain_days_at_scenario_rate\trequired_targets_per_second_for_30_days"
    );
    for (name, parameters) in FAMILY {
        let pilot = 2 * parameters;
        let pretrain = 20 * parameters;
        let memory = parameter_bytes(parameters).expect("fixed stage parameter counts fit in u128");
        let pilot_days = pilot as f64 / observed_tps / DAY_SECONDS;
        let pretrain_observed = pretrain as f64 / observed_tps / DAY_SECONDS;
        let pretrain_scenario = pretrain as f64 / scenario_tps / DAY_SECONDS;
        let required = pretrain as f64 / (30.0 * DAY_SECONDS);
        if [pilot_days, pretrain_observed, pretrain_scenario]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err("computed time exceeds the representable range".into());
        }
        println!(
            "{name}\t{parameters}\t{pilot}\t{pretrain}\t{}\t{}\t{}\t{}\t{}\t{}\t{observed_tps:.6}\t{scenario_tps:.6}\t{pilot_days:.4}\t{pretrain_observed:.4}\t{pretrain_scenario:.4}\t{required:.3}",
            memory.fp32,
            memory.fp16,
            memory.int8,
            memory.int4,
            memory.fp32_adamw,
            memory.fp32_adamw > vram,
        );
    }
    Ok(())
}

fn edge_field_bytes(
    cost: BackboneCost,
    tokens: NonZeroU64,
    tapes: NonZeroU64,
    fields_per_edge: u128,
) -> Option<u128> {
    cost.edge_visits_per_token
        .checked_mul(fields_per_edge)?
        .checked_mul(4)?
        .checked_mul(u128::from(tokens.get()))?
        .checked_mul(u128::from(tapes.get()))
}

fn max_segment_for_edge_fields(context: NonZeroU64, bytes_per_token: u128, capacity: u128) -> u128 {
    let context = u128::from(context.get());
    capacity.checked_div(bytes_per_token).map_or(context, |fit| context.min(fit))
}

fn graph(args: &[String]) -> TokenResult<()> {
    let (capacity, args) = if let Some((flag, rest)) = args.split_last()
        && let Some(value) = flag.strip_prefix("--edge-fields-budget=")
    {
        (Some(value.parse::<u128>()?), rest)
    } else {
        (None, args)
    };
    let [
        parameters,
        neurons,
        synapses,
        steps,
        context,
        batch,
        segment,
        replay_tapes,
    ] = args
    else {
        return Err("usage: scale_budget graph PARAMETERS NEURONS SYNAPSES STEPS CONTEXT BATCH SEGMENT REPLAY_TAPES [--edge-fields-budget=BYTES]".into());
    };
    let parameters = parameters.parse::<NonZeroU128>()?.get();
    let synapses = synapses.parse::<u128>()?;
    let neurons = neurons.parse::<NonZeroU64>()?.get();
    let steps = u64::from(steps.parse::<std::num::NonZeroU32>()?.get());
    let context = context.parse::<NonZeroU64>()?;
    let batch = batch.parse::<NonZeroU64>()?;
    let segment = segment.parse::<NonZeroU64>()?;
    let replay_tapes = replay_tapes.parse::<NonZeroU64>()?;
    if synapses > parameters || segment > context || replay_tapes > batch {
        return Err(
            "synapses, segment and replay tapes must fit their respective total budgets".into(),
        );
    }
    let cost =
        BackboneCost::from_counts(neurons, synapses, steps).ok_or("backbone count overflow")?;
    let params = parameter_bytes(parameters).ok_or("parameter memory overflow")?;
    let full = edge_field_bytes(cost, context, batch, 2).ok_or("full trace memory overflow")?;
    let replay =
        edge_field_bytes(cost, segment, replay_tapes, 2).ok_or("replay trace memory overflow")?;
    let compact = edge_field_bytes(cost, segment, replay_tapes, 1)
        .ok_or("compact replay trace memory overflow")?;
    let mut header = "parameters\tsynapses\tedge_visits_per_token\tneuron_updates_per_token\tfp32_adamw_bytes\tfull_edge_fields_bytes\treplay_edge_fields_bytes\tcompact_replay_edge_fields_bytes".to_owned();
    let mut row = format!(
        "{parameters}\t{synapses}\t{}\t{}\t{}\t{full}\t{replay}\t{compact}",
        cost.edge_visits_per_token, cost.neuron_updates_per_token, params.fp32_adamw
    );
    if let Some(capacity) = capacity {
        let bytes_per_token = edge_field_bytes(cost, NonZeroU64::MIN, replay_tapes, 2)
            .ok_or("replay trace memory overflow")?;
        let compact_bytes_per_token = edge_field_bytes(cost, NonZeroU64::MIN, replay_tapes, 1)
            .ok_or("compact replay trace memory overflow")?;
        let maximum = max_segment_for_edge_fields(context, bytes_per_token, capacity);
        let compact_maximum = max_segment_for_edge_fields(context, compact_bytes_per_token, capacity);
        header.push_str("\tedge_fields_budget_bytes\tmax_segment_in_edge_fields_budget\tmax_compact_segment_in_edge_fields_budget");
        row.push_str(&format!("\t{capacity}\t{maximum}\t{compact_maximum}"));
    }
    println!("{header}\n{row}");
    Ok(())
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, rest @ ..] if command == "graph" => graph(rest),
        [command, vram, observed_targets, observed_seconds, scenario_tps] if command == "family" => {
            family(vram.parse()?, observed_targets.parse()?, observed_seconds.parse()?, scenario_tps.parse()?)
        }
        _ => Err("usage: scale_budget family VRAM_GIB OBSERVED_TARGETS OBSERVED_SECONDS SCENARIO_TARGETS_PER_SECOND or scale_budget graph PARAMETERS NEURONS SYNAPSES STEPS CONTEXT BATCH SEGMENT REPLAY_TAPES [--edge-fields-budget=BYTES]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_billion_fp32_adamw_arrays_exceed_twelve_gib() {
        let memory = parameter_bytes(1_000_000_000).unwrap();
        assert_eq!(memory.fp16, 2_000_000_000);
        assert_eq!(memory.int4, 500_000_000);
        assert_eq!(memory.fp32_adamw, 16_000_000_000);
        assert!(memory.fp32_adamw > 12 * GIB);
        assert_eq!(parameter_bytes(3).unwrap().int4, 2);
        assert!(parameter_bytes(u128::MAX).is_none());
    }

    #[test]
    fn edge_fields_count_exact_iterations_per_retained_token_and_tape() {
        let cost = BackboneCost::from_counts(25, 100, 4).unwrap();
        assert_eq!(
            edge_field_bytes(cost, NonZeroU64::new(12).unwrap(), NonZeroU64::MIN, 2),
            Some(38_400)
        );
        assert_eq!(
            edge_field_bytes(cost, NonZeroU64::new(12).unwrap(), NonZeroU64::MIN, 1),
            Some(19_200)
        );
        assert_eq!(
            edge_field_bytes(
                cost,
                NonZeroU64::new(256).unwrap(),
                NonZeroU64::new(2).unwrap(),
                2,
            ),
            Some(1_638_400)
        );
    }

    #[test]
    fn replay_budget_respects_segment_and_context_boundaries() {
        let context = NonZeroU64::new(256).unwrap();
        assert_eq!(max_segment_for_edge_fields(context, 3200, 38_399), 11);
        assert_eq!(max_segment_for_edge_fields(context, 3200, 38_400), 12);
        assert_eq!(max_segment_for_edge_fields(context, 3200, 3199), 0);
        assert_eq!(max_segment_for_edge_fields(context, 3200, u128::MAX), 256);
        assert_eq!(max_segment_for_edge_fields(context, 0, 0), 256);
    }

    #[test]
    fn invalid_rate_inputs_are_rejected() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(positive_finite(value, "rate").is_err());
        }
    }
}
