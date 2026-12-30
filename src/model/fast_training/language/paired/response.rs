//! Contrast matched answers at their own, possibly different, observation
//! ticks. The labels only seed derivatives. No extra stimulus is introduced.
use super::*;

impl ResponseContrast {
    /// Each row contributes exactly once in a comparison block. The order
    /// lists the two indices of each pair, relative to the block start.
    pub fn validate_order(order: &[usize]) -> TokenResult<()> {
        if order.is_empty() || !order.len().is_multiple_of(2) {
            return Err("response comparison needs a positive even block width".into());
        }
        let mut seen = vec![false; order.len()];
        for &i in order {
            if i >= seen.len() || std::mem::replace(&mut seen[i], true) {
                return Err("expected a permutation of zero-based comparison indices".into());
            }
        }
        Ok(())
    }
}

impl NeuralTokenModel {
    /// Each adjacent pair contributes one swapped-assignment loss per
    /// differing, jointly supervised answer position up to the prefix cap.
    /// Alignment follows positive target masks, never token identities or
    /// prompt lengths. Equal labels and unpaired suffixes have no extra loss.
    ///
    /// The loss is the sum of weighted token and assignment losses divided
    /// by their combined weight. The last return value is the additional
    /// assignment weight. Token counts continue to refer to real transitions.
    /// On CUDA each pair must fit into the supplied padding allowance.
    #[allow(clippy::too_many_arguments)]
    pub fn train_activity_language_responses(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        contrast: ResponseContrast,
        clock: Option<StimulusTiming<'_>>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan, usize)> {
        self.train_activity_language_response_pairs(
            rule,
            sequences,
            config,
            contrast,
            clock,
            max_padding,
            slow_drift_limit,
            false,
            &[0, 1],
        )
    }

    /// Compare paired trajectories at the start of **each** answer. A run
    /// of consecutive positive target weights is one answer. A zero-weight
    /// transition separates runs, even if a prompt is a single token.
    /// Both sides must contain the same nonzero number of runs. A longer
    /// answer on one side never shifts the following comparison.
    #[allow(clippy::too_many_arguments)]
    pub fn train_activity_language_turn_responses(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        contrast: ResponseContrast,
        clock: Option<StimulusTiming<'_>>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
    ) -> TokenResult<(SequenceReport, StructuralPlan, usize)> {
        self.train_activity_language_response_pairs(
            rule,
            sequences,
            config,
            contrast,
            clock,
            max_padding,
            slow_drift_limit,
            true,
            &[0, 1],
        )
    }

    /// Compare answers without changing the order of the forward passes,
    /// gradient accumulation, or local observations. For example, `[0,3,2,1]`
    /// contrasts the first and fourth rows and the third and second rows of
    /// each successive four-row block. The permutation applies to trajectories
    /// after packing turns. Set `per_turn` to restart the prefix on each answer.
    /// On CUDA each whole block must fit in the padding allowance.
    #[allow(clippy::too_many_arguments)]
    pub fn train_activity_language_response_pairs(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        contrast: ResponseContrast,
        clock: Option<StimulusTiming<'_>>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
        per_turn: bool,
        order: &[usize],
    ) -> TokenResult<(SequenceReport, StructuralPlan, usize)> {
        self.train_activity_language_response_pairs_with_loss(
            rule,
            sequences,
            config,
            contrast,
            clock,
            max_padding,
            slow_drift_limit,
            per_turn,
            order,
            ResponsePairLoss::Assignment,
        )
    }

    /// As in [Self::train_activity_language_response_pairs], with a choice
    /// of how the two logit gaps contribute to the auxiliary loss.
    /// The count, mass, masks and neural trajectory are independent of this
    /// choice until the gradients are applied. No target is used as a drive.
    #[allow(clippy::too_many_arguments)]
    pub fn train_activity_language_response_pairs_with_loss(
        &mut self,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        config: NeuralBatchConfig<'_>,
        contrast: ResponseContrast,
        clock: Option<StimulusTiming<'_>>,
        max_padding: usize,
        slow_drift_limit: Option<f64>,
        per_turn: bool,
        order: &[usize],
        loss: ResponsePairLoss,
    ) -> TokenResult<(SequenceReport, StructuralPlan, usize)> {
        let objective = PairObjective {
            position: contrast.prefix,
            weight: contrast.weight,
            temperature: contrast.temperature,
            mode: PairMode::Responses {
                per_turn,
                order,
                loss,
            },
        };
        objective.validate(sequences)?;
        let mass = objective.response_mass(sequences, config.weights)?;
        let mut timing = match clock {
            Some(schedule) => Timing::paused(sequences, schedule, self.inner.fast_drive().period)?,
            None => Timing::default(),
        };
        timing.padding = max_padding;
        let (report, plan) = self.train_direct_batch(
            rule,
            sequences,
            config,
            (mass != 0).then_some(objective),
            timing,
            slow_drift_limit,
        )?;
        Ok((report, plan, mass))
    }
}

/// Positions are one-based indices in the token sequence, one per branch.
#[derive(Clone, Copy)]
struct Site {
    rows: [usize; 2],
    at: [usize; 2],
    labels: [usize; 2],
}

fn spans(mask: &[u32], per_turn: bool) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        if at == mask.len() {
            return None;
        }
        if !per_turn {
            at = mask.len();
            return Some(0..at);
        }
        at += mask[at..].iter().position(|&w| w != 0)?;
        let start = at;
        at += mask[at..].iter().take_while(|&&w| w != 0).count();
        Some(start..at)
    })
}

fn positive(mask: &[u32], range: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
    range.filter_map(move |i| (mask[i] > 0).then_some(i + 1))
}

fn sites<'a>(
    sequences: &'a [Vec<usize>],
    weights: Option<&'a [Vec<u32>]>,
    prefix: usize,
    mode: PairMode<'a>,
) -> TokenResult<impl Iterator<Item = Site> + 'a> {
    let PairMode::Responses {
        per_turn, order, ..
    } = mode
    else {
        return Err("expected a response objective".into());
    };
    let masks = weights.ok_or("response contrast needs an explicit target mask")?;
    if masks.len() != sequences.len()
        || !sequences.len().is_multiple_of(order.len())
        || masks
            .iter()
            .zip(sequences)
            .any(|(m, q)| q.len().checked_sub(1) != Some(m.len()))
    {
        return Err("expected one response mask per sequence in complete comparison blocks".into());
    }
    let pairs = (0..sequences.len())
        .step_by(order.len())
        .flat_map(move |base| {
            order
                .chunks_exact(2)
                .map(move |pair| [base + pair[0], base + pair[1]])
        });
    if per_turn
        && pairs.clone().any(|[i, j]| {
            let n = spans(&masks[i], true).count();
            n == 0 || n != spans(&masks[j], true).count()
        })
    {
        return Err("paired trajectories need equal nonzero answer counts".into());
    }
    Ok(pairs.flat_map(move |[i, j]| {
        spans(&masks[i], per_turn)
            .zip(spans(&masks[j], per_turn))
            .flat_map(move |(left, right)| {
                positive(&masks[i], left)
                    .zip(positive(&masks[j], right))
                    .take(prefix)
                    .filter_map(move |(a, b)| {
                        let labels = [sequences[i][a], sequences[j][b]];
                        (labels[0] != labels[1]).then_some(Site {
                            rows: [i, j],
                            at: [a, b],
                            labels,
                        })
                    })
            })
    }))
}

impl PairObjective<'_> {
    pub(super) fn response_mass(
        self,
        seq: &[Vec<usize>],
        weights: Option<&[Vec<u32>]>,
    ) -> TokenResult<usize> {
        sites(seq, weights, self.position, self.mode)?
            .count()
            .checked_mul(self.weight as usize)
            .ok_or_else(|| "response assignment weight overflow".into())
    }

    pub(super) fn responses(
        self,
        model: &mut TokenModel,
        rule: ActivityTrace,
        sequences: &[Vec<usize>],
        weights: Option<&[Vec<u32>]>,
        timing: Timing<'_>,
        observations: Option<&[f32]>,
    ) -> TokenResult<PairedAdjoints> {
        let active = sites(sequences, weights, self.position, self.mode)?.collect::<Vec<_>>();
        let mut rows: Vec<Vec<_>> = (0..sequences.len()).map(|_| Vec::new()).collect();
        let margins = if let Some(values) = observations {
            observed(model, sequences, timing, values, &active)?
        } else {
            // The CPU survey must neither age the graph for neurogenesis
            // nor contribute any observations to local plasticity.
            let before = model.execution.continuous_tick_point()?;
            let result = replay(model, rule, sequences, timing, &active);
            model.execution.restore_continuous_tick_point(&before)?;
            result?
        };
        let temp = f64::from(self.temperature);
        let weight = f64::from(self.weight);
        let mut loss = 0.;
        let PairMode::Responses {
            loss: objective, ..
        } = self.mode
        else {
            return Err("expected a response objective".into());
        };
        for (site, gaps) in active.into_iter().zip(margins) {
            let (value, slopes) = pair_loss(gaps, objective, temp);
            loss += weight * value;
            for (k, derivative) in slopes.into_iter().enumerate() {
                let slope = (weight * derivative / temp) as f32;
                rows[site.rows[k]].push((
                    site.at[k],
                    AssignmentAdjoint {
                        target: site.labels[k],
                        swapped: site.labels[1 - k],
                        slope,
                    },
                ));
            }
        }
        Ok(PairedAdjoints {
            seeds: PairedRows::Responses(rows),
            loss: loss as f32,
        })
    }
}

// Derivatives are with respect to the temperature-scaled gaps. In the
// separate loss the half-weight cancels the doubled slope argument.
fn pair_loss([x, y]: [f64; 2], objective: ResponsePairLoss, temperature: f64) -> (f64, [f64; 2]) {
    match objective {
        ResponsePairLoss::Assignment => {
            let (loss, slope) = loss_and_slope((x + y) / temperature);
            (loss, [slope; 2])
        }
        ResponsePairLoss::Separate => {
            let (a, dx) = loss_and_slope(2. * x / temperature);
            let (b, dy) = loss_and_slope(2. * y / temperature);
            ((a + b) / 2., [dx, dy])
        }
    }
}

// Read the two target outputs after their true observation times, before
// any padded tail. The graph temperature is applied exactly once.
fn observed(
    model: &TokenModel,
    seq: &[Vec<usize>],
    timing: Timing<'_>,
    values: &[f32],
    active: &[Site],
) -> TokenResult<Vec<[f64; 2]>> {
    let width = model.vocab_size;
    let stride = values.len() / width / seq.len();
    let period = model.fast_drive().period;
    let per_slot = if timing.gaps.is_some() { 1 } else { period };
    let mut result = Vec::with_capacity(active.len());
    let mut next = 0;
    while next < active.len() {
        let mut slots = [0usize; 2];
        let mut from = [0usize; 2];
        let rows = active[next].rows;
        while next < active.len() && active[next].rows == rows {
            let Site { at, labels, .. } = active[next];
            let mut margin = [0.; 2];
            for k in 0..2 {
                let b = rows[k];
                for t in from[k]..at[k] {
                    slots[k] += timing.duration(b, t, period) / per_slot;
                }
                from[k] = at[k];
                if slots[k] == 0 || slots[k] > stride {
                    return Err("response outside resident activity recording".into());
                }
                let base = (b * stride + slots[k] - 1) * width;
                let score = |id: usize| f64::from(values[base + id] / model.readout_scale);
                margin[k] = score(labels[k]) - score(labels[1 - k]);
            }
            result.push(margin);
            next += 1;
        }
    }
    Ok(result)
}

// Replay each participating prefix only once. Keep two scalar logits per
// comparison, independent of the number of unmasked target tokens.
fn replay(
    model: &mut TokenModel,
    rule: ActivityTrace,
    seq: &[Vec<usize>],
    timing: Timing<'_>,
    active: &[Site],
) -> TokenResult<Vec<[f64; 2]>> {
    let period = model.fast_drive().period;
    let mut stream = model.activity_stream(&[1.], rule)?;
    let mut result = vec![[0.; 2]; active.len()];
    let mut start = 0;
    while start < active.len() {
        let rows = active[start].rows;
        let end = start + active[start..].partition_point(|s| s.rows == rows);
        for k in 0..2 {
            let b = rows[k];
            stream.reset_sequence()?;
            let mut drives = timing.drives(b, &seq[b][..seq[b].len() - 1], period);
            let mut from = 0;
            for i in start..end {
                let site = active[i];
                for t in from..site.at[k] {
                    for _ in 0..timing.duration(b, t, period) {
                        stream.tick(drives.next().ok_or("truncated response replay")?)?;
                    }
                }
                from = site.at[k];
                let logits = stream.observe()?.logits;
                result[i][k] =
                    f64::from(logits[site.labels[k]]) - f64::from(logits[site.labels[1 - k]]);
            }
        }
        start = end;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_survives_one_wrong_response_and_matches_equal_gaps() {
        use ResponsePairLoss::{Assignment, Separate};
        for gap in [-1e6, -2., 0., 0.1, 7., 1e6] {
            let a = pair_loss([gap; 2], Assignment, 0.7);
            assert_eq!(a, pair_loss([gap; 2], Separate, 0.7));
            assert!(a.0.is_finite() && a.1[0].is_finite());
        }
        let (old, [dx, dy]) = pair_loss([1000., -1.], Assignment, 1.);
        let (new, [a, b]) = pair_loss([1000., -1.], Separate, 1.);
        assert_eq!(dx, dy);
        assert!(dy.abs() < 1e-10 && a.abs() < 1e-10);
        assert!(b < -0.5 && new.is_finite() && new > old);
    }

    #[test]
    fn logit_derivatives_match_independent_finite_differences() {
        for kind in [ResponsePairLoss::Assignment, ResponsePairLoss::Separate] {
            for gaps in [[0., 0.], [1.3, -0.8], [-0.5, 6.], [-1., -3.]] {
                for t in [0.2, 1., 3.] {
                    let (_, slopes) = pair_loss(gaps, kind, t);
                    for i in 0..2 {
                        let displaced = |delta| {
                            let mut v = gaps;
                            v[i] += delta;
                            pair_loss(v, kind, t).0
                        };
                        let numeric = (displaced(1e-5) - displaced(-1e-5)) / 2e-5;
                        assert!((numeric - slopes[i] / t).abs() < 1e-8);
                    }
                }
            }
        }
    }
}
