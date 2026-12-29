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
