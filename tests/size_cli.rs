use std::process::{Command, Output};

fn size(arguments: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nerva-token"))
        .arg("size")
        .args(arguments.split_whitespace())
        .output()
        .unwrap()
}

#[test]
fn reports_costs_at_exact_budget_boundaries() {
    // Two layers of five neurons, 20 edges, 3 * (5 + 5 + 1) token
    // parameters and two shared cell parameters.
    for args in [
        "10 2 2 4 16 3",
        "20 2 2 4 16 3 55 160",
        "20 2 2 4 16 3 1000 80",
        "20 2 2 4 16 3 55 80",
    ] {
        let output = size(args);
        assert!(output.status.success(), "{args}: {output:?}");
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            "neurons=10 layers=2 degree=2 steps=4 context=16 vocabulary=3\n\
             parameters=55\n\
             synapses=20\n\
             edge_visits_per_token=80\n\
             neuron_updates_per_token=40\n\
             fp32_synapse_bytes=80\n\
             fp16_synapse_bytes=40\n",
            "{args}"
        );
    }
}

#[test]
fn rejects_incomplete_and_infeasible_budgets_without_printing_a_model() {
    // The smallest valid two-layer model needs 25 parameters and 32 visits.
    for (args, message) in [
        ("10 2 2 4 16 3 55", "size requires"),
        ("10 2 2 4 16 3 55 80 1", "size requires"),
        ("10 2 2 4 16 3 24 80", "no valid model size"),
        ("10 2 2 4 16 3 55 31", "no valid model size"),
        ("10 2 2 0 16 3", "invalid model size"),
    ] {
        let output = size(args);
        assert!(!output.status.success(), "{args}");
        assert!(output.stdout.is_empty(), "{args}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{args}: {output:?}"
        );
    }
}

#[test]
fn direct_size_matches_the_million_cell_seed_and_individual_bias_limit() {
    for (flags, n, parameters, biases) in [
        ("", 1_000_000, 4_000_002, false),
        ("4000002 16000000", 1_000_000, 4_000_002, false),
        ("4000002 16000000 --cell-bias", 800_000, 4_000_001, true),
        ("4000002 12800000", 800_000, 3_200_002, false),
        ("--cell-bias", 1_000_000, 5_000_001, true),
    ] {
        let output = size(&format!("direct 1000000 32768 4 {flags}"));
        assert!(output.status.success(), "{flags}: {output:?}");
        let (capacity, bytes) = if n == 1_000_000 {
            (432432, 136_131_152)
        } else {
            (345946, 108_931_152)
        };
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            format!(
                "neurons={n} vocabulary=32768 degree=4 steps=4 cell_biases={biases}\n\
                     minimum_neurons=75775\n\
                     maximum_vocabulary={capacity}\n\
                     cuda_stream_bytes={bytes}\n\
                     parameters={parameters}\n\
                     synapses={}\n\
                     edge_visits_per_token={}\n\
                     neuron_updates_per_token={}\n\
                     fp32_synapse_bytes={}\n\
                     fp16_synapse_bytes={}\n",
                4 * n,
                16 * n,
                4 * n,
                16 * n,
                8 * n
            )
        );
    }
}

#[test]
fn direct_size_checks_ports_and_flags_before_reporting() {
    for args in [
        "direct 23 9 2",
        "direct 24 9 2 49 192",
        "direct 24 9 2 50 191",
        "direct 24 9 2 50 192 --cell-bias",
        "direct 24 9 2 --cell-bias --cell-bias",
        "direct 24 9 2 --unknown",
        "direct 24 9 2 50",
        "direct 24 9 0",
        "direct 24 0 2",
        "direct 24 9",
    ] {
        let output = size(args);
        assert!(!output.status.success(), "{args}");
        assert!(output.stdout.is_empty(), "{args}");
        assert!(!output.stderr.is_empty(), "{args}");
    }
    let minimum = size("direct 24 9 2 50 192");
    assert!(minimum.status.success());
    assert!(String::from_utf8_lossy(&minimum.stdout).contains("minimum_neurons=24\n"));
}
