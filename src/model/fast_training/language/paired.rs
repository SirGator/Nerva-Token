//! Auxiliary swapped-assignment loss on paired native readout features.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct PairObjective {
    pub(super) position: usize,
    pub(super) weight: u32,
    pub(super) temperature: f32,
    pub(super) skip_equal: bool,
}

struct AssignmentAdjoint {
    target: usize,
    swapped: usize,
    slope: f32,
}

pub(super) struct PairedAdjoints {
    position: usize,
    rows: Vec<AssignmentAdjoint>,
    pub(super) loss: f32,
}

impl PairObjective {
    pub(super) fn validate(self, sequences: &[Vec<usize>]) -> TokenResult<()> {
        if self.position == 0
            || self.temperature <= 0.0
            || !self.temperature.is_finite()
            || !sequences.len().is_multiple_of(2)
            || sequences.chunks_exact(2).any(|pair| {
                pair.iter().any(|sequence| sequence.len() <= self.position)
                    || (!self.skip_equal && pair[0][self.position] == pair[1][self.position])
            })
        {
            return Err(
                "paired supervision needs adjacent examples with different targets and a positive finite temperature"
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn normalization(self, sequences: &[Vec<usize>]) -> TokenResult<usize> {
        sequences
            .chunks_exact(2)
            .filter(|p| p[0][self.position] != p[1][self.position])
            .count()
            .checked_mul(self.weight as usize)
            .ok_or_else(|| "paired supervision weight sum overflows".into())
    }

    pub(super) fn prepare(
        self,
        model: &mut TokenModel,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        batch: &mut Batch,
        observations: Option<&[f32]>,
    ) -> TokenResult<PairedAdjoints> {
        let mut replays = 0u64;
        let width = model.config.readout_width;
        let head_start = model.embedding.len();
        let mut loss = 0.0;
        let mut rows = Vec::with_capacity(sequences.len());
        let temperature = f64::from(self.temperature);
        let weight = f64::from(self.weight);
        for (index, pair) in sequences.chunks_exact(2).enumerate() {
            let a = pair[0][self.position];
            let b = pair[1][self.position];
            if a == b {
                debug_assert!(self.skip_equal);
                rows.extend((0..2).map(|_| AssignmentAdjoint {
                    target: a,
                    swapped: b,
                    slope: 0.,
                }));
                continue;
            }
            let saved;
            let (first, second): (&[f32], &[f32]) = if let Some(values) = observations {
                // The resident recorder already validated equal sequence
                // lengths and gives [example, period, output] in port order.
                let at = |i: usize| {
                    let start = (i * (pair[0].len() - 1) + self.position - 1) * width;
                    &values[start..start + width]
                };
                (at(index * 2), at(index * 2 + 1))
            } else {
                saved = [
                    collect_features(model, rule, &pair[0][..self.position])?,
                    collect_features(model, rule, &pair[1][..self.position])?,
                ];
                replays += 2;
                (saved[0].as_slice(), saved[1].as_slice())
            };
            let margin = if model.is_direct() {
                // Raw output cells use the same temperature as the CE logits.
                // The pair temperature below is a separate loss parameter.
                let difference = |id: usize| {
                    f64::from(first[id] / model.readout_scale)
                        - f64::from(second[id] / model.readout_scale)
                };
                difference(a) - difference(b)
            } else {
                let row = |id| &model.head[id * width..(id + 1) * width];
                let mut margin = 0.0;
                for (((&x, &y), &wa), &wb) in first.iter().zip(second).zip(row(a)).zip(row(b)) {
                    margin += (f64::from(x) - f64::from(y)) * (f64::from(wa) - f64::from(wb));
                }
                margin
            };
            // The input-independent bias cancels in a swapped assignment.
            // Accumulate the feature difference directly to avoid subtracting
            // nearly identical gradient contributions in the optimizer batch.
            let (value, derivative) = loss_and_slope(margin / temperature);
            let slope = derivative * weight / temperature;
            loss += weight * value;
            if !model.is_direct() {
                let gradients = batch.host.edge_weights_mut();
                for (j, (&x, &y)) in first.iter().zip(second).enumerate() {
                    let amount = (slope * (f64::from(x) - f64::from(y))) as f32;
                    gradients[head_start + a * width + j] += amount;
                    gradients[head_start + b * width + j] -= amount;
                }
            }
            rows.push(AssignmentAdjoint {
                target: a,
                swapped: b,
                slope: slope as f32,
            });
            rows.push(AssignmentAdjoint {
                target: b,
                swapped: a,
                slope: slope as f32,
            });
        }
        let replay_updates = replays
            .saturating_mul(self.position as u64)
            .saturating_mul(model.fast_drive().period as u64)
            .saturating_mul(model.execution.edges().rows() as u64);
        batch.updates = batch.updates.saturating_add(replay_updates);

        Ok(PairedAdjoints {
            position: self.position,
            rows,
            loss: loss as f32,
        })
    }
}

impl PairedAdjoints {
    pub(super) fn add_to(&self, example: usize, position: usize, delta: &mut [f32]) {
        if position == self.position {
            let adjoint = &self.rows[example];
            delta[adjoint.target] += adjoint.slope;
            delta[adjoint.swapped] -= adjoint.slope;
        }
    }
}

fn collect_features(
    model: &mut TokenModel,
    rule: ActivityTrace,
    prefix: &[usize],
) -> TokenResult<Vec<f32>> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let drive = model.fast_drive();
    let mut stream = model.activity_stream(drive.kernel(), rule)?;
    for &token in prefix {
        for tick in 0..drive.period {
            stream.tick(drive.input(token, tick))?;
        }
    }
    stream.observe_features()
}

fn loss_and_slope(margin: f64) -> (f64, f64) {
    if margin >= 0.0 {
        let e = (-margin).exp();
        (e.ln_1p(), -e / (1.0 + e))
    } else {
        let e = margin.exp();
        (-margin + e.ln_1p(), -1.0 / (1.0 + e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_loss_has_the_expected_derivative_and_stays_finite() {
        for margin in [-12.0, -0.5, 0.0, 0.5, 12.0] {
            let epsilon = 1e-5;
            let numerical = (loss_and_slope(margin + epsilon).0
                - loss_and_slope(margin - epsilon).0)
                / (2.0 * epsilon);
            assert!((numerical - loss_and_slope(margin).1).abs() < 1e-9);
        }
        assert_eq!(loss_and_slope(-1000.0), (1000.0, -1.0));
        assert_eq!(loss_and_slope(1000.0), (0.0, 0.0));
    }
}
