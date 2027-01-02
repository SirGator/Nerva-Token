//! E-32 through E-34 entry point for the NeuralTokenModel revision.
mod balanced;
mod experiment;
mod single;

use experiment::Predictor;
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, SynapticWriteGate, TokenResult, Tokenizer,
};

struct Direct(NeuralTokenModel, ActivityTrace);

impl Predictor for Direct {
    fn shape(&self) -> (usize, usize) {
        let network = self.0.execution().network();
        (network.neuron_count(), network.synapse_count())
    }

    fn predict(&mut self, prefix: &[usize]) -> TokenResult<Vec<f32>> {
        let mut session = self.0.session(self.1)?;
        session.reset_sequence()?;
        for &token in prefix {
            session.advance_token(token)?;
        }
        Ok(session.observe()?.logits)
    }

    fn fit(&mut self, rows: &[Vec<usize>]) -> TokenResult<()> {
        let mut weights = Vec::new();
        for row in rows {
            if row.len() < 2 {
                return Err("empty prefix".into());
            }
            let mut weight = vec![0; row.len() - 1];
            weight[row.len() - 2] = 1;
            weights.push(weight);
        }
        self.0
            .train_activity_language_weighted(self.1, rows, &weights)?;
        Ok(())
    }
}

fn load(cells: usize, vocab: usize, seed: u64) -> TokenResult<Direct> {
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let config = NeuralTokenConfig {
        seed,
        ..Default::default()
    };
    let model = Direct(NeuralTokenModel::from_size(cells, vocab, 4, config)?, rule);
    assert_eq!(model.shape(), (cells, cells * 4));
    Ok(model)
}

fn main() -> TokenResult<()> {
    let (args, strict) = experiment::arguments();
    // Fixed alphabet, independent of validation and test labels.
    let tokenizer = Tokenizer::from_text(" !'(),-.0123456789:;?abcdefghijklmnopqrstuvwxyz");
    if !strict && args == ["--balanced"] {
        return balanced::run(&tokenizer, |seed| {
            load(balanced::CELLS, tokenizer.vocab_size(), seed)
        });
    }
    let (directory, size, draw, one) = match &args[..] {
        [directory, size, draw] => (directory, size, draw, false),
        [flag, directory, size, draw] if flag == "--single" && !strict => {
            (directory, size, draw, true)
        }
        _ => return Err("expected [--disjoint|--single] CORPUS NEURONS DRAW or --balanced".into()),
    };
    let root = std::path::Path::new(directory);
    let cells = size.parse()?;
    let load = |seed| load(cells, tokenizer.vocab_size(), seed);
    if one {
        single::compare(root, draw.parse()?, &tokenizer, load)
    } else {
        experiment::compare("direct", root, draw.parse()?, true, strict, |seed| {
            Ok((tokenizer.clone(), load(seed)?))
        })
    }
}
