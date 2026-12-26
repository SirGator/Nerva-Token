//! A single affine probe over the neuronal responses to all keys.
//! The features supplied here never include gains, key IDs or target positions.

use super::{TokenResult, VALUES};

const RIDGE: f64 = 1.0e-5;

#[derive(Clone)]
pub(super) struct Standardization {
    mean: Vec<f64>,
    scale: Vec<f64>,
}

impl Standardization {
    pub fn fit(rows: &[Vec<f32>]) -> Self {
        let n = rows.len() as f64;
        let mut mean = vec![0.0; rows[0].len()];
        for row in rows {
            for (sum, &x) in mean.iter_mut().zip(row) {
                *sum += f64::from(x);
            }
        }
        for center in &mut mean {
            *center /= n;
        }
        let mut scale = vec![0.0; mean.len()];
        for row in rows {
            for ((sum, &x), center) in scale.iter_mut().zip(row).zip(&mean) {
                *sum += (f64::from(x) - center).powi(2);
            }
        }
        for s in &mut scale {
            *s = if *s > 0.0 { (n / *s).sqrt() } else { 0.0 };
        }
        Self { mean, scale }
    }

    fn normalized<'a>(&'a self, row: &'a [f32]) -> impl Iterator<Item = f64> + 'a {
        row.iter()
            .zip(&self.mean)
            .zip(&self.scale)
            .map(|((&x, center), scale)| (f64::from(x) - center) * scale)
    }

    pub fn activity(&self, row: &[f32]) -> Vec<f32> {
        self.normalized(row)
            .map(|x| x.clamp(-1.0, 1.0) as f32)
            .collect()
    }
}

pub(super) struct Head {
    standard: Standardization,
    weights: Vec<[f64; VALUES]>,
    bias: [f64; VALUES],
}

impl Head {
    /// Import a standardized affine head fitted by an external numerical solver.
    #[allow(dead_code)]
    pub fn from_parameters(
        mean: &[f64],
        scale: &[f64],
        bias: &[f64],
        weights: &[f64],
    ) -> TokenResult<Self> {
        if mean.is_empty()
            || mean.len() != scale.len()
            || bias.len() != VALUES
            || mean.len().checked_mul(VALUES) != Some(weights.len())
            || mean
                .iter()
                .chain(scale)
                .chain(bias)
                .chain(weights)
                .any(|x| !x.is_finite())
            || scale.iter().any(|&s| s < 0.)
        {
            return Err("invalid fitted readout parameters".into());
        }
        Ok(Self {
            standard: Standardization {
                mean: mean.to_vec(),
                scale: scale.to_vec(),
            },
            weights: weights.as_chunks::<VALUES>().0.to_vec(),
            bias: bias.try_into()?,
        })
    }

    pub fn fit(rows: &[Vec<f32>], targets: &[usize]) -> TokenResult<Self> {
        if rows.is_empty() || rows.len() != targets.len() {
            return Err("training responses and targets must be paired".into());
        }
        let standard = Standardization::fit(rows);
        let width = rows[0].len();
        let mut gram = vec![vec![0.0; width]; width];
        let mut weights = vec![[0.0; VALUES]; width];
        let mut bias = [0.0; VALUES];
        let count = rows.len() as f64;
        for (row, &target) in rows.iter().zip(targets) {
            let x: Vec<_> = standard.normalized(row).collect();
            bias[target] += 1.0 / count;
            for (i, &v) in x.iter().enumerate() {
                weights[i][target] += v;
                for (sum, &u) in gram[i].iter_mut().zip(&x[..=i]) {
                    *sum += v * u;
                }
            }
        }
        // Cholesky factor of X^T X + n lambda I. Centered inputs leave the
        // class means as the unpenalized intercept.
        for i in 0..width {
            gram[i][i] += count * RIDGE;
            for j in 0..=i {
                let product = gram[i][..j]
                    .iter()
                    .zip(&gram[j])
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
                let value = gram[i][j] - product;
                gram[i][j] = if i == j {
                    if !value.is_finite() || value <= 0.0 {
                        return Err("invalid regularized training covariance".into());
                    }
                    value.sqrt()
                } else {
                    value / gram[j][j]
                };
            }
        }
        for class in 0..VALUES {
            for i in 0..width {
                let sum = (0..i).map(|k| gram[i][k] * weights[k][class]).sum::<f64>();
                weights[i][class] = (weights[i][class] - sum) / gram[i][i];
            }
            for i in (0..width).rev() {
                let sum = (i + 1..width)
                    .map(|k| gram[k][i] * weights[k][class])
                    .sum::<f64>();
                weights[i][class] = (weights[i][class] - sum) / gram[i][i];
            }
        }
        Ok(Self {
            standard,
            weights,
            bias,
        })
    }

    /// Regularized optimal loss and its gradient with respect to the raw rows.
    /// The caller must pass the same rows and targets used to fit this head.
    /// At the optimum the weight and bias derivatives vanish, so the envelope
    /// theorem leaves only the path through the standardized training features.
    #[allow(dead_code)]
    pub fn fitted_loss_gradient(
        &self,
        rows: &[Vec<f32>],
        targets: &[usize],
    ) -> TokenResult<(f64, Vec<Vec<f32>>)> {
        let width = self.weights.len();
        if rows.is_empty() || rows.len() != targets.len() {
            return Err("training responses and targets must be paired".into());
        }
        let n = rows.len() as f64;
        let mut squared = 0.0;
        let mut sum = vec![0.0; width];
        let mut cross = vec![0.0; width];
        let mut gradients = Vec::with_capacity(rows.len());
        for (row, &target) in rows.iter().zip(targets) {
            if target >= VALUES || row.len() != width || row.iter().any(|v| !v.is_finite()) {
                return Err("invalid fitted readout training example".into());
            }
            let mut residual = self.scores(row);
            residual[target] -= 1.0;
            squared += residual.iter().map(|r| r * r).sum::<f64>();
            let mut g = Vec::with_capacity(width);
            for (j, z) in self.standard.normalized(row).enumerate() {
                let v = self.weights[j]
                    .iter()
                    .zip(&residual)
                    .map(|(w, r)| w * r)
                    .sum::<f64>();
                sum[j] += v;
                cross[j] += v * z;
                g.push(v);
            }
            gradients.push(g);
        }
        let penalty = self.weights.iter().flatten().map(|w| w * w).sum::<f64>();
        let loss = 0.5 * (squared / n + RIDGE * penalty);
        // Per-column Jacobian of z = (x - mean(x)) / std(x). The inverse
        // standard deviation stored by fit is zero for a constant column.
        let mut result = Vec::with_capacity(rows.len());
        for (row, g) in rows.iter().zip(gradients) {
            let mut dx = Vec::with_capacity(width);
            for (j, z) in self.standard.normalized(row).enumerate() {
                let centered = g[j] - (sum[j] + z * cross[j]) / n;
                let value = (self.standard.scale[j] * centered / n) as f32;
                if !value.is_finite() {
                    return Err("non-finite fitted readout gradient".into());
                }
                dx.push(value);
            }
            result.push(dx);
        }
        Ok((loss, result))
    }

    pub fn scores(&self, response: &[f32]) -> [f64; VALUES] {
        let mut scores = self.bias;
        for (value, weights) in self.standard.normalized(response).zip(&self.weights) {
            for (score, coefficient) in scores.iter_mut().zip(weights) {
                *score += value * coefficient;
            }
        }
        assert!(scores.iter().all(|v| v.is_finite()));
        scores
    }

    pub fn predict(&self, response: &[f32]) -> usize {
        let scores = self.scores(response);
        (0..VALUES)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imported_readout_preserves_scores_and_rejects_bad_parameters() -> TokenResult<()> {
        let rows = [vec![-1., 0.], vec![1., 0.], vec![0., 2.]];
        let head = Head::fit(&rows, &[0, 1, 2])?;
        let std = &head.standard;
        let flat = head.weights.as_flattened();
        let imported = Head::from_parameters(&std.mean, &std.scale, &head.bias, flat)?;
        for row in rows {
            assert_eq!(head.scores(&row), imported.scores(&row));
        }
        assert!(Head::from_parameters(&std.mean, &std.scale, &head.bias, &flat[1..]).is_err());
        assert!(Head::from_parameters(&std.mean, &[0., f64::NAN], &head.bias, flat).is_err());
        Ok(())
    }

    #[test]
    fn ridge_handles_duplicate_and_constant_activations() -> TokenResult<()> {
        let rows = vec![
            vec![1.0, 1.0, 4.0, 0.0],
            vec![0.0, 0.0, 4.0, 1.0],
            vec![0.0, 0.0, 4.0, 0.0],
        ];
        let head = Head::fit(&rows, &[0, 1, 2])?;
        assert_eq!(head.standard.activity(&rows[0])[2], 0.0);
        for (target, row) in rows.iter().enumerate() {
            assert_eq!(head.predict(row), target);
        }
        Ok(())
    }

    #[test]
    fn fitted_gradient_matches_refitted_central_differences() -> TokenResult<()> {
        let mut rows = vec![
            vec![-1.0, 0.25, 4.0],
            vec![0.5, 1.0, 4.0],
            vec![-0.5, -0.75, 4.0],
            vec![0.25, 0.5, 4.0],
            vec![1.0, -0.25, 4.0],
            vec![0.5, 1.0, 4.0],
            vec![0.75, 0.0, 4.0],
        ];
        let targets = [0, 1, 2, 0, 1, 1, 2];
        let (loss, gradient) = Head::fit(&rows, &targets)?.fitted_loss_gradient(&rows, &targets)?;
        let objective = |rows: &[Vec<f32>]| -> TokenResult<f64> {
            let head = Head::fit(rows, &targets)?;
            let mut total = 0.0;
            for (row, target) in rows.iter().zip(targets) {
                for (k, score) in head.scores(row).into_iter().enumerate() {
                    total += (score - f64::from(k == target)).powi(2);
                }
            }
            let norm = head
                .weights
                .iter()
                .flatten()
                .map(|w| w.powi(2))
                .sum::<f64>();
            Ok(total / (2.0 * rows.len() as f64) + 0.5e-5 * norm)
        };
        assert!((loss - objective(&rows)?).abs() < 1e-12);
        let step = 1.0 / 4096.0;
        for i in 0..rows.len() {
            assert_eq!(gradient[i][2], 0.0);
            for j in 0..2 {
                let original = rows[i][j];
                rows[i][j] = original + step;
                let plus = objective(&rows)?;
                rows[i][j] = original - step;
                let minus = objective(&rows)?;
                rows[i][j] = original;
                let numeric = (plus - minus) / (2.0 * f64::from(step));
                let analytic = f64::from(gradient[i][j]);
                assert!(
                    (numeric - analytic).abs() < 1e-7,
                    "({i},{j}) {numeric} vs {analytic}"
                );
            }
        }
        Ok(())
    }
}
