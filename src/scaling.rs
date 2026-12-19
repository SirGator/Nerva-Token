//! Measured scaling quantities of one backbone.
//!
//! The amplitudes of a spiking network depend on its size: more connections
//! per neuron raise the incoming drive, and a larger drive pushes recurrent
//! loops above a gain of one. Instead of tuning every amplitude by hand, the
//! model measures them and scales the parameters until the measured values hit
//! explicit targets. Those targets are the scaling law: they stay constant
//! while the network grows, so a larger model is comparable to a smaller one.

use nerva::{core::NeuronId, runtime::iterative::IterativeExecution};

use crate::TokenResult;

/// What one calibration pass measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    /// Strongest mean incoming drive of any neuron, in millivolts per step.
    pub drive: f32,
    /// Largest deviation the input layer reached, in millivolts.
    pub input_deviation: f32,
    /// RMS of the centred readout deviation over all calibration tokens.
    pub feature_rms: f32,
    /// Largest absolute output of the whole run, in millivolts.
    pub max_output: f32,
    /// Spikes emitted during the pass.
    pub spikes: usize,
    /// Edges aggregated per step on average.
    pub aggregated_edges: f32,
    /// Neuron updates spent by the pass.
    pub updates: u64,
}

/// Everything a measurement needs besides the backbone it measures.
pub(crate) struct Inputs<'a> {
    /// Embedding table in token order.
    pub embedding: &'a [f32],
    /// Width of one embedding row.
    pub embedding_dim: usize,
    /// Input neurons in embedding order.
    pub input_ids: &'a [NeuronId],
    /// Rows of the input neurons.
    pub input_rows: &'a [usize],
    /// Rows of the readout neurons.
    pub readout_rows: &'a [usize],
    /// Number of tokens the pass runs.
    pub tokens: usize,
}

/// Measures one backbone over the first tokens of `inputs`.
///
/// Every token starts from a reset backbone, so the measurement does not
/// depend on the order of the calibration tokens.
pub(crate) fn measure(
    execution: &mut IterativeExecution,
    inputs: &Inputs<'_>,
    embedding_scale: f32,
) -> TokenResult<Measurement> {
    let Inputs {
        embedding,
        embedding_dim,
        input_ids,
        input_rows,
        readout_rows,
        tokens,
    } = *inputs;
    let vocab = embedding.len() / embedding_dim;
    let rows = execution.edges().rows();
    let targets: Vec<usize> = execution
        .edges()
        .targets()
        .iter()
        .map(|target| *target as usize)
        .collect();

    let mut drive = vec![0.0_f32; rows];
    let mut samples = 0_u64;
    let mut aggregated = 0_u64;
    let mut spikes = 0;
    let mut updates = 0_u64;
    let mut input_deviation = 0.0_f32;
    let mut max_output = 0.0_f32;
    let mut feature_sum = 0.0_f64;
    let mut feature_count = 0_u64;

    for index in 0..tokens {
        let token = index % vocab;
        execution.reset()?;
        let row = &embedding[token * embedding_dim..(token + 1) * embedding_dim];
        let external: Vec<(NeuronId, f32)> = input_ids
            .iter()
            .zip(row)
            .map(|(id, value)| (*id, value * embedding_scale))
            .collect();
        let report = execution.run(&external)?;

        for step in &report.step_reports {
            for (edge, amplitude) in step.delivered.iter().enumerate() {
                drive[targets[edge]] += amplitude.abs();
            }
            samples += 1;
            aggregated += step.aggregated_edges as u64;
            spikes += step.spikes.len();
        }
        updates += report.updates;

        for row in input_rows {
            input_deviation = input_deviation.max(report.outputs[*row].abs());
        }
        for value in &report.outputs {
            max_output = max_output.max(value.abs());
        }
        let raw: Vec<f32> = readout_rows
            .iter()
            .map(|row| report.outputs[*row])
            .collect();
        let offset = raw.iter().sum::<f32>() / raw.len() as f32;
        for value in raw {
            feature_sum += f64::from((value - offset) * (value - offset));
            feature_count += 1;
        }
    }

    let samples = samples.max(1) as f32;
    let strongest = drive.iter().copied().fold(0.0_f32, f32::max);
    Ok(Measurement {
        drive: strongest / samples,
        input_deviation,
        feature_rms: (feature_sum / feature_count.max(1) as f64).sqrt() as f32,
        max_output,
        spikes,
        aggregated_edges: aggregated as f32 / samples,
        updates,
    })
}
