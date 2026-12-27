//! Replay an externally fitted linear readout on the model's native inputs.
use super::*;

impl TokenModel {
    /// Apply a candidate native full-vocabulary readout without installing
    /// weights or changing optimizer state. Inputs are concatenated, already
    /// normalized [TokenStep::features] rows. Weights are vocabulary-major.
    /// Returns concatenated logits in the same order, using the CPU projection.
    pub fn project_fitted_head(
        &mut self,
        features: &[f32],
        weights: &[f32],
        bias: &[f32],
    ) -> TokenResult<Vec<f32>> {
        let (mut projection, _) = self.sequence_parts();
        if projection.quantized.is_some()
            || weights.len() != projection.head.len()
            || bias.len() != projection.vocab_size
            || features.is_empty()
            || !features.len().is_multiple_of(projection.width)
            || features
                .iter()
                .chain(weights)
                .chain(bias)
                .any(|x| !x.is_finite())
        {
            return Err("invalid native readout dimensions, precision or values".into());
        }
        projection.head = weights;
        projection.head_bias = bias;
        let mut logits = Vec::new();
        for row in features.chunks_exact(projection.width) {
            logits.extend(projection.readout_logits(row)?);
        }
        if logits.iter().any(|x| !x.is_finite()) {
            return Err("non-finite fitted readout projection".into());
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelSize;
    #[test]
    fn native_projection_is_bit_exact_and_rejects_bad_heads() -> TokenResult<()> {
        let mut model = TokenModel::from_size_with_seed(
            ModelSize {
                neurons: 32,
                layers: 4,
                degree: 7,
                steps: 4,
                context_length: 23,
                vocabulary_size: 8,
            },
            13501,
        )?
        .into_model();
        let weights = model.head.clone();
        let bias = model.head_bias.clone();
        let a = model.forward(1)?;
        let b = model.forward(2)?;
        let x = [a.features, b.features].concat();
        assert_eq!(
            model.project_fitted_head(&x, &weights, &bias)?,
            [a.logits, b.logits].concat()
        );
        assert!(model.project_fitted_head(&x, &weights[1..], &bias).is_err());
        assert!(
            model
                .project_fitted_head(&x, &weights, &[f32::NAN; 8])
                .is_err()
        );
        assert!(model.project_fitted_head(&x[1..], &weights, &bias).is_err());
        assert_eq!(
            model.project_fitted_head(&x, &vec![0.; weights.len()], &[1.; 8])?,
            vec![1.; 16]
        );
        assert_eq!(weights, model.head);
        assert_eq!(bias, model.head_bias);
        Ok(())
    }
}
