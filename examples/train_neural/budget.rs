//! Limits for the trainer's default direct graph and two-edge relay growth.
use nerva_token::{NeuralTokenModel, NeuralTokenSize, TokenResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Budget {
    pub parameters: u128,
    pub visits: u128,
}

impl Budget {
    pub fn fit(self, ceiling: NeuralTokenSize) -> TokenResult<NeuralTokenSize> {
        ceiling.validate()?;
        if let Some(size) = ceiling.fit_neuron_budget(self.parameters, self.visits) {
            return Ok(size);
        }
        let minimum = NeuralTokenSize {
            neurons: NeuralTokenSize::minimum_neurons(ceiling.vocabulary_size, ceiling.degree)
                .ok_or("invalid direct graph")?,
            ..ceiling
        };
        Err(format!(
            "smallest seed needs {} neurons, {} parameters and {} edge visits per token",
            minimum.neurons,
            minimum.parameter_count().ok_or("invalid minimum size")?,
            minimum
                .backbone_cost()
                .ok_or("invalid minimum cost")?
                .edge_visits_per_token,
        )
        .into())
    }

    fn allows(self, cost: Cost) -> bool {
        cost.parameters <= self.parameters && cost.visits <= self.visits
    }

    pub fn check(self, model: &NeuralTokenModel) -> TokenResult<()> {
        if self.allows(Cost::current(model)?) {
            Ok(())
        } else {
            Err("trained graph exceeds the specified budget".into())
        }
    }

    /// The growth rule can add one relay and two new edges. Only count
    /// pruning savings after they have actually been committed.
    pub fn permits_relay(self, model: &NeuralTokenModel) -> TokenResult<bool> {
        let mut cost = Cost::current(model)?;
        cost.parameters += 2 + u128::from(model.trainable_cell_biases() > 0);
        cost.visits += 2 * u128::from(model.ticks_per_token());
        Ok(self.allows(cost))
    }
}

pub(super) struct Cost {
    pub parameters: u128,
    pub visits: u128,
}

impl Cost {
    /// This trainer has only plastic edges, shared memory and either a
    /// shared bias or one offset per cell. Count the live, irregular graph.
    pub fn current(model: &NeuralTokenModel) -> TokenResult<Self> {
        let cost = model.backbone_cost().ok_or("backbone costs overflowed")?;
        Ok(Self {
            parameters: cost.synapse_weights + 1 + model.trainable_cell_biases().max(1) as u128,
            visits: cost.edge_visits_per_token,
        })
    }
}
