//! Preserve the initial topology for training restarts and the archive format.
use super::*;

/// A direct continuous lane stores its short-term state outside the network.
/// Between edits only long-term synapse magnitudes can change in that graph.
/// The graph and template always change together on a structural commit.
pub(super) enum RebuildTemplate {
    Complete(Network),
    Direct(Vec<Weight>),
}

impl RebuildTemplate {
    pub(super) fn capture(network: &Network, direct: bool) -> Self {
        if direct {
            let mut initial = Vec::with_capacity(network.synapse_count());
            for edge in network.synapses() {
                // An authoritative weight edit also clears unpublished
                // learning mass and can remove a support timestamp. Imported
                // graphs using these fields need the complete original.
                if edge.learning_weight_residual().to_bits() != 0
                    || edge.recruitment_support_since().is_some()
                {
                    return Self::Complete(network.clone());
                }
                initial.push(edge.weight());
            }
            Self::Direct(initial)
        } else {
            Self::Complete(network.clone())
        }
    }

    /// Materialize only for an archive, graph edit or legacy rebuild. The
    /// sparse edge order is the stable ascending synapse ID order.
    pub(super) fn materialize(&self, execution: &IterativeExecution) -> TokenResult<Network> {
        match self {
            Self::Complete(graph) => Ok(graph.clone()),
            Self::Direct(initial) => {
                let current = execution.network();
                if current.synapse_count() != initial.len() {
                    return Err("direct topology changed without refreshing its template".into());
                }
                let mut graph = current.clone();
                for (syn, &weight) in graph.synapses_mut().zip(initial) {
                    if syn.weight().get().to_bits() != weight.get().to_bits() {
                        syn.set_weight(weight)?;
                    }
                }
                Ok(graph)
            }
        }
    }

    /// Legacy readout experiments edit their permanent masks in both copies.
    pub(super) fn complete_mut(&mut self) -> TokenResult<&mut Network> {
        match self {
            Self::Complete(graph) => Ok(graph),
            Self::Direct(_) => Err("direct ports cannot use external output masks".into()),
        }
    }
}
