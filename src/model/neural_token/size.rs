//! Allocation-free sizing of the direct, fixed-outdegree seed graph.
use super::{INHIBITORY_PERIOD, NeuralTokenConfig, NeuralTokenModel, TICKS};
use crate::{BackboneCost, TokenResult};

/// Initial shape of [NeuralTokenModel::from_size]. The two port populations
/// belong to the neuron count. Regional graphs and later edits have different
/// constraints and must be counted separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuralTokenSize {
    pub neurons: usize,
    pub vocabulary_size: usize,
    pub degree: usize,
    /// Train one bias per cell in place of the shared bias.
    pub cell_biases: bool,
}

impl NeuralTokenSize {
    /// Number of recurrent ticks used by the default seed constructor.
    pub const TICKS_PER_TOKEN: usize = TICKS;

    /// Minimum N for V input ports, V output ports and the seed's interior.
    /// Each port needs d distinct interior targets. Of every five interior
    /// neurons, four are excitatory. Each output needs one of their slots.
    pub fn minimum_neurons(vocabulary_size: usize, degree: usize) -> Option<usize> {
        if vocabulary_size == 0 || degree == 0 {
            return None;
        }
        let needed = vocabulary_size.div_ceil(degree);
        // The last group stops at its last required excitatory neuron.
        let interior = degree.max(needed.checked_add((needed - 1) / (INHIBITORY_PERIOD - 1))?);
        let neurons = vocabulary_size.checked_mul(2)?.checked_add(interior)?;
        neurons.checked_mul(degree)?;
        (neurons <= u32::MAX as usize).then_some(neurons)
    }

    /// Checks the same graph limits as the seed constructor, without allocation.
    pub fn validate(self) -> TokenResult<()> {
        let minimum = Self::minimum_neurons(self.vocabulary_size, self.degree).ok_or(
            "direct seed graph needs a positive vocabulary and degree within graph limits",
        )?;
        if self.neurons < minimum {
            return Err(format!(
                "direct seed graph needs at least {minimum} neurons for vocabulary {} and degree {}",
                self.vocabulary_size, self.degree
            ).into());
        }
        if self.neurons > u32::MAX as usize || self.neurons.checked_mul(self.degree).is_none() {
            return Err("direct seed graph exceeds graph limits".into());
        }
        Ok(())
    }

    fn costs(self) -> (u128, u128) {
        // Cell memory remains shared. Per-cell biases freeze the common bias.
        (
            self.degree as u128 + u128::from(self.cell_biases),
            if self.cell_biases { 1 } else { 2 },
        )
    }

    /// Trainable scalar count of the seed before any structural changes.
    pub fn parameter_count(self) -> Option<u128> {
        let (per_neuron, shared) = self.costs();
        self.validate().ok()?;
        Some(self.neurons as u128 * per_neuron + shared)
    }

    /// Work at the default number of ticks per token and synaptic storage.
    pub fn backbone_cost(self) -> Option<BackboneCost> {
        self.validate().ok()?;
        BackboneCost::from_counts(
            self.neurons as u64,
            self.neurons as u128 * self.degree as u128,
            TICKS as u64,
        )
    }

    /// Largest valid seed up to this neuron count within both budgets.
    /// At fixed degree, both costs are affine, so no search is required.
    pub fn fit_neuron_budget(self, max_parameters: u128, max_edge_visits: u128) -> Option<Self> {
        self.validate().ok()?;
        let (per_neuron, shared) = self.costs();
        let neurons = (self.neurons as u128)
            .min(max_parameters.checked_sub(shared)? / per_neuron)
            .min(max_edge_visits / (self.degree as u128 * TICKS as u128))
            as usize;
        let size = Self { neurons, ..self };
        size.validate().ok()?;
        Some(size)
    }

    /// Construct the seed and enable the same bias policy used for sizing.
    pub fn build(self, options: NeuralTokenConfig) -> TokenResult<NeuralTokenModel> {
        let mut model =
            NeuralTokenModel::from_size(self.neurons, self.vocabulary_size, self.degree, options)?;
        if self.cell_biases {
            model.enable_trainable_cell_biases()?;
        }
        Ok(model)
    }
}

impl NeuralTokenModel {
    /// Counts the current graph, including changes made during training.
    pub fn backbone_cost(&self) -> Option<BackboneCost> {
        self.inner.backbone_cost()
    }
}
