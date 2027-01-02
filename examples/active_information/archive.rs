use std::path::Path;

use nerva_token::{TokenModel, TokenResult, Tokenizer, load_training_file};

use super::Predictor;

pub struct Model(TokenModel);

pub fn load(root: &Path, seed: u64) -> TokenResult<(Tokenizer, Model)> {
    let path = root.join(format!("char-4096-{seed}")).join("training.nt");
    let (model, tokenizer) = load_training_file(&path)
        .map_err(|error| format!("could not load {}: {error}", path.display()))?;
    Ok((tokenizer, Model(model)))
}

impl Predictor for Model {
    fn shape(&self) -> (usize, usize) {
        let network = self.0.execution().network();
        (network.neuron_count(), network.synapse_count())
    }

    fn predict(&mut self, prefix: &[usize]) -> TokenResult<Vec<f32>> {
        let (&last, preceding) = prefix.split_last().ok_or("prediction needs a prefix")?;
        self.0.reset_state()?;
        for &token in preceding {
            self.0.forward(token)?;
        }
        Ok(self.0.forward(last)?.logits)
    }

    fn fit(&mut self, rows: &[Vec<usize>]) -> TokenResult<()> {
        let Some(first) = rows.first() else {
            return Ok(());
        };
        if first.len() < 2 || rows.iter().any(|row| row.len() != first.len()) {
            return Err(
                "training rows must have the same length and contain a prefix and target".into(),
            );
        }

        // Prediction zero scores token one. Only the last token provides a loss.
        self.0
            .train_batch_supervised_suffix(rows, first.len() - 2)?;
        Ok(())
    }
}
