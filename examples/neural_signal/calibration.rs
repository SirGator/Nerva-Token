//! A single positive multiplier, determined only on a separate validation book.
use super::{ActivityTrace, LEN, NeuralTokenModel, TokenResult, top};
use std::io::{BufWriter, Write};
use std::path::Path;

fn derivative(data: &[(Vec<f32>, usize)], beta: f64) -> f64 {
    let mut total = 0.;
    for (logits, target) in data {
        let hi = f64::from(logits[top(logits)]);
        let mut mass = 0.;
        let mut first = 0.;
        for &z in logits {
            let w = ((f64::from(z) - hi) * beta).exp();
            mass += w;
            first += w * f64::from(z);
        }
        total += first / mass - f64::from(logits[*target]);
    }
    total
}

fn fit(data: &[(Vec<f32>, usize)]) -> f64 {
    let (mut lo, mut hi) = (0.25, 4.);
    if derivative(data, 1.) == 0. {
        return 1.;
    }
    if derivative(data, lo) >= 0. {
        return lo;
    }
    if derivative(data, hi) <= 0. {
        return hi;
    }
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if derivative(data, mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Default)]
struct Metrics {
    loss: f64,
    hits: usize,
    count: usize,
    confidence: f64,
    gaps: [f64; 10],
}

impl Metrics {
    fn add(&mut self, logits: &[f32], target: usize, beta: f64) {
        let best = top(logits);
        let hi = f64::from(logits[best]);
        let mass: f64 = logits
            .iter()
            .map(|&z| ((f64::from(z) - hi) * beta).exp())
            .sum();
        let p = 1. / mass;
        let hit = usize::from(best == target);
        self.loss += mass.ln() + (hi - f64::from(logits[target])) * beta;
        self.hits += hit;
        self.count += 1;
        self.confidence += p;
        self.gaps[((10. * p) as usize).min(9)] += p - hit as f64;
    }

    fn emit(&self, out: &mut impl Write, mode: &str, beta: f64) -> TokenResult<()> {
        let n = self.count as f64;
        let ece = self.gaps.iter().map(|v| v.abs()).sum::<f64>() / n;
        writeln!(
            out,
            "{mode}\t{beta:.12}\t{}\t{}\t{:.9}\t{:.9}\t{ece:.9}",
            self.count,
            self.hits,
            self.loss / n,
            self.confidence / n
        )?;
        Ok(())
    }
}

pub fn evaluate(
    path: &Path,
    model: &mut NeuralTokenModel,
    rule: ActivityTrace,
    validation: &[Vec<usize>],
    test: &[Vec<usize>],
) -> TokenResult<()> {
    let mut out = BufWriter::new(std::fs::File::create_new(path)?);
    let mut data = Vec::new();
    model.evaluate_activity_language_observed(rule, validation, |_, target, step| {
        data.push((step.logits.clone(), target));
    })?;
    assert_eq!(data.len(), 64 * (LEN - 1));
    let beta = fit(&data);
    drop(data);
    writeln!(out, "split\tmode\tbeta\tscored\thits\tnll\tconfidence\tece")?;
    for (label, rows) in [
        ("validation", validation),
        ("previous", &test[64..320]),
        ("new", &test[320..832]),
    ] {
        let mut native = Metrics::default();
        let mut calibrated = Metrics::default();
        model.evaluate_activity_language_observed(rule, rows, |_, target, step| {
            native.add(&step.logits, target, 1.);
            calibrated.add(&step.logits, target, beta);
        })?;
        assert_eq!(native.count, rows.len() * (LEN - 1));
        assert_eq!(native.hits, calibrated.hits);
        native.emit(&mut out, &format!("{label}\tnative"), 1.)?;
        calibrated.emit(&mut out, &format!("{label}\tcalibrated"), beta)?;
        if label == "validation" {
            assert!(calibrated.loss <= native.loss + 1e-9);
            continue;
        }
        let mut quiet = Metrics::default();
        model.evaluate_activity_language_observed(
            ActivityTrace { scale: 0., ..rule },
            rows,
            |_, target, step| {
                quiet.add(&step.logits, target, beta);
            },
        )?;
        quiet.emit(&mut out, &format!("{label}\tno-write"), beta)?;
        // Each two-token sequence starts from rest and gives exactly one
        // next-token prediction, with the original input and target.
        let pairs = rows
            .iter()
            .flat_map(|row| row.windows(2).map(<[_]>::to_vec))
            .collect::<Vec<_>>();
        let mut single = Metrics::default();
        model.evaluate_activity_language_observed(rule, &pairs, |_, target, step| {
            single.add(&step.logits, target, beta);
        })?;
        assert_eq!(single.count, native.count);
        single.emit(&mut out, &format!("{label}\trestart"), beta)?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::VOCAB;
    use super::*;
    #[test]
    fn scale_minimum_and_bracket_boundaries() {
        let mut logits = vec![-200.; VOCAB];
        logits[0] = 0.;
        logits[1] = 1.;
        let correct = (logits.clone(), 1);
        let wrong = (logits, 0);
        let data = [
            correct.clone(),
            correct.clone(),
            wrong.clone(),
            correct.clone(),
        ];
        assert!((fit(&data) - 3_f64.ln()).abs() < 1e-8);
        assert_eq!(fit(&[correct]), 4.);
        assert_eq!(fit(&[wrong]), 0.25);
        assert_eq!(fit(&[(vec![0.; VOCAB], 0)]), 1.);
    }

    #[test]
    fn stable_confidence_bins_and_top_ties() {
        let mut logits = vec![-1e10; VOCAB];
        logits[0] = 1e10;
        let mut metrics = Metrics::default();
        metrics.add(&logits, 0, 4.);
        assert_eq!(
            (metrics.hits, metrics.loss, metrics.confidence),
            (1, 0., 1.)
        );
        logits[1] = 1e10;
        metrics.add(&logits, 0, 4.);
        assert_eq!(metrics.hits, 1);
        assert!((metrics.loss - 2_f64.ln()).abs() < 1e-12);
        assert_eq!(metrics.gaps[5], 0.5);
    }
}
