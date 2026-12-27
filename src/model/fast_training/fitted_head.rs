//! Replay an externally fitted linear readout on the model's native inputs.
use super::*;

impl TokenModel {
    /// Initialize the native FP32 projection before its optimizer has stepped.
    /// Weights are vocabulary-major. The optimizer starts with fresh moments.
    pub fn initialize_fitted_head(&mut self, weights: &[f32], bias: &[f32]) -> TokenResult<()> {
        if self.host_optimizer.steps() != 0 {
            return Err(
                "fitted readout initialization requires an unstepped host optimizer".into(),
            );
        }
        self.validate_fitted_head(weights, bias)?;
        self.head.copy_from_slice(weights);
        self.head_bias.copy_from_slice(bias);
        Ok(())
    }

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
        self.validate_fitted_head(weights, bias)?;
        let (mut projection, _) = self.sequence_parts();
        if features.is_empty()
            || !features.len().is_multiple_of(projection.width)
            || features.iter().any(|x| !x.is_finite())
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

    fn validate_fitted_head(&self, weights: &[f32], bias: &[f32]) -> TokenResult<()> {
        if self.quantized.is_some()
            || weights.len() != self.head.len()
            || bias.len() != self.vocab_size
            || weights.iter().chain(bias).any(|x| !x.is_finite())
        {
            return Err("invalid native readout dimensions, precision or values".into());
        }
        Ok(())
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

    #[test]
    fn fitted_initialization_uses_native_logits_and_can_train() -> TokenResult<()> {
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
        let mut weights = model.head.clone();
        for weight in &mut weights {
            *weight *= -0.5;
        }
        let bias = [0.2; 8];
        let embedding = model.embedding.clone();
        assert!(model.initialize_fitted_head(&weights[..1], &bias).is_err());
        assert_ne!(model.head, weights);
        model.initialize_fitted_head(&weights, &bias)?;
        assert_eq!(model.embedding, embedding);
        assert_eq!(model.host_optimizer.steps(), 0);
        let step = model.forward(1)?;
        assert_eq!(
            step.logits,
            model.project_fitted_head(&step.features, &weights, &bias)?
        );
        let rule = ActivityTrace {
            gate: crate::SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: 0.65,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        };
        model.train_activity_language(rule, &[vec![1, 2, 3]])?;
        assert_ne!(model.head, weights);
        assert!(model.initialize_fitted_head(&weights, &bias).is_err());
        assert_ne!(model.head, weights);
        Ok(())
    }
}
