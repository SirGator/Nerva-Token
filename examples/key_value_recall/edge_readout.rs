//! A single affine probe over the neuronal responses to all keys.
//! The features supplied here never include gains, key IDs or target positions.

use super::{TokenResult, VALUES};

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
            gram[i][i] += count * 1.0e-5;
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
}
