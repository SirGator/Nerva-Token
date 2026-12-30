//! Direct ports and a recurrent interior with independent contact budgets.
use super::*;
use nerva::framework::contacts::{Balance, sample_contacts};

/// Exact number of plastic synapses in each projection at initialization.
/// Development can subsequently cross these boundaries. The construction
/// imposes no token-pair mapping and no cycle through all neurons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionalContacts {
    pub input_to_core: usize,
    pub core_to_core: usize,
    pub core_to_output: usize,
    pub output_to_core: usize,
}

impl RegionalContacts {
    pub fn total(self) -> Option<usize> {
        self.input_to_core
            .checked_add(self.core_to_core)?
            .checked_add(self.core_to_output)?
            .checked_add(self.output_to_core)
    }
}

impl NeuralTokenModel {
    /// Build a new seed with the same cells and port order as [Self::seed_graph].
    /// The peripheral populations have balanced outgoing drive and feedback.
    /// Each output receives at least one excitatory contact. Recurrent input
    /// counts are balanced across the core. The graph remains fully trainable.
    pub fn regional_graph(
        neurons: usize,
        vocab: usize,
        contacts: RegionalContacts,
        seed: u64,
    ) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
        Self::regional_graph_with_input_feedback(neurons, vocab, contacts, seed, 0)
    }

    /// Reassign a part of the core's recurrent budget to synapses from
    /// the core to the input neurons. The external drive of a token is
    /// unchanged. All new edges learn and transmit like other core edges.
    /// Each receptor receives exactly `per_input` distinct predecessors.
    /// At zero this reproduces [Self::regional_graph] exactly.
    pub fn regional_graph_with_input_feedback(
        neurons: usize,
        vocab: usize,
        contacts: RegionalContacts,
        seed: u64,
        per_input: usize,
    ) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
        let n_ports = vocab.checked_mul(2).ok_or("port count overflows")?;
        let width = neurons
            .checked_sub(n_ports)
            .ok_or("missing interior cells")?;
        let count = contacts.total().ok_or("contact budget overflows")?;
        let feedback = vocab
            .checked_mul(per_input)
            .ok_or("input feedback count overflows")?;
        if per_input > width || feedback > contacts.core_to_core {
            return Err("input feedback exceeds the distinct sources or recurrent budget".into());
        }
        if vocab == 0
            || width == 0
            || neurons > u32::MAX as usize
            || contacts.input_to_core < vocab
            || contacts.core_to_output < vocab
            || contacts.output_to_core < vocab
            || contacts.input_to_core > width.saturating_mul(vocab)
            || contacts.core_to_output > width.saturating_mul(vocab)
            || contacts.output_to_core > width.saturating_mul(vocab)
            || contacts.core_to_core > width.saturating_mul(width - 1)
        {
            return Err("invalid regional contact budget or missing port coverage".into());
        }
        let mut graph = seed_cells(neurons, n_ports)?;
        let ids = |start: usize, end: usize| {
            (start..end)
                .map(|id| NeuronId(id as u64))
                .collect::<Vec<_>>()
        };
        let inputs = ids(0, vocab);
        let outputs = ids(vocab, n_ports);
        let core = ids(n_ports, neurons);
        let (negative, positive): (Vec<_>, Vec<_>) = core
            .iter()
            .copied()
            .partition(|id| inhibitory(id.get() as usize, n_ports));
        let out = contacts.core_to_output;
        // Reserve one excitatory afferent per output, even at low budgets.
        // Multiplication in u128 also covers the largest supported graph.
        let inhib =
            ((out as u128 * negative.len() as u128 / width as u128) as usize).min(out - vocab);
        let excit = out - inhib;
        let span = (0.9 / (count as f32 / neurons as f32)).min(1.0);
        let mut rng = SplitMix64::new(seed);
        for (src, dst, budget, balance) in [
            (&inputs, &core, contacts.input_to_core, Balance::Outgoing),
            (&outputs, &core, contacts.output_to_core, Balance::Outgoing),
            (
                &core,
                &core,
                contacts.core_to_core - feedback,
                Balance::Incoming,
            ),
            (&positive, &outputs, excit, Balance::Incoming),
            (&negative, &outputs, inhib, Balance::Incoming),
            (&core, &inputs, feedback, Balance::Incoming),
        ] {
            let projection_seed = rng.next_u64();
            if budget == 0 {
                continue;
            }
            for (source, target) in sample_contacts(src, dst, budget, balance, projection_seed)? {
                // Reallocating contacts at fixed total count keeps both the
                // endpoints and weights of the common part of each projection.
                let key = (source.get() << 32) | target.get();
                let mut weights = SplitMix64::new(seed ^ key);
                graph.add_synapse(Synapse::new(
                    SynapseId(graph.synapse_count() as u64 + 1),
                    source,
                    target,
                    Weight::new(weights.range(0.35 * span, span))?,
                    1,
                    true,
                )?)?;
            }
        }
        debug_assert_eq!(graph.synapse_count(), count);
        Ok((graph, inputs, outputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BUDGET: RegionalContacts = RegionalContacts {
        input_to_core: 79,
        core_to_core: 65,
        core_to_output: 83,
        output_to_core: 29,
    };

    #[test]
    fn exact_counts_for_every_route_and_feedback_on_each_output() -> TokenResult<()> {
        let (graph, inputs, outputs) = NeuralTokenModel::regional_graph(64, 8, BUDGET, 13)?;
        graph.validate_indices()?;
        let (reference, a, b) = NeuralTokenModel::seed_graph(64, 8, 4, 13)?;
        assert_eq!((&a, &b), (&inputs, &outputs));
        assert!(reference.neurons().eq(graph.neurons()));
        assert_eq!(graph.synapse_count(), 256);
        let mut routes = [0; 4];
        let mut pairs = BTreeSet::new();
        for edge in graph.synapses() {
            let (i, j) = (edge.pre(), edge.post());
            assert!(pairs.insert((i, j)) && i != j && edge.is_plastic());
            match (i.get(), j.get()) {
                (0..=7, 16..) => routes[0] += 1,
                (16.., 16..) => routes[1] += 1,
                (16.., 8..=15) => routes[2] += 1,
                (8..=15, 16..) => routes[3] += 1,
                _ => panic!("invalid projection"),
            }
        }
        assert_eq!(routes, [79, 65, 83, 29]);
        for &id in &outputs {
            assert!(
                graph
                    .incoming_synapses(id)?
                    .any(|s| graph.neuron(s.pre()).unwrap().polarity() == Polarity::Excitatory)
            );
            assert!(graph.outgoing_synapses(id)?.next().is_some());
        }
        for &id in &inputs {
            assert!(graph.outgoing_synapses(id)?.next().is_some());
        }
        let mut model =
            NeuralTokenModel::from_network(graph, inputs, outputs, NeuralTokenConfig::default())?;
        let rule = super::super::tests::rule()?;
        model.train_activity_language(rule, &[vec![1, 3, 7, 2]])?;
        let mut restored = NeuralTokenModel::from_checkpoint(&model.training_checkpoint()?)?;
        let mut session = restored.session(rule)?;
        assert!(session.push_token(2)?.logits.iter().all(|v| v.is_finite()));
        assert_eq!(session.ticks(), 4);
        Ok(())
    }

    #[test]
    fn reallocating_core_edges_preserves_all_other_contacts() -> TokenResult<()> {
        let bigger = RegionalContacts {
            input_to_core: 100,
            core_to_core: 44,
            ..BUDGET
        };
        let collect = |budget| -> TokenResult<BTreeMap<_, _>> {
            let (g, _, _) = NeuralTokenModel::regional_graph(64, 8, budget, 73)?;
            Ok(g.synapses()
                .map(|s| ((s.pre(), s.post()), s.weight()))
                .collect())
        };
        let old = collect(BUDGET)?;
        let new = collect(bigger)?;
        let mut removed = 0;
        for (&key, &value) in &old {
            if let Some(&next) = new.get(&key) {
                assert_eq!(next, value);
            } else {
                assert!(key.0.get() >= 16 && key.1.get() >= 16);
                removed += 1;
            }
        }
        assert_eq!(removed, 21);
        assert!(
            new.keys()
                .filter(|k| !old.contains_key(k))
                .all(|k| k.0.get() < 8 && k.1.get() >= 16)
        );
        Ok(())
    }

    #[test]
    fn feedback_exchanges_only_core_edges_at_a_fixed_budget() -> TokenResult<()> {
        let (original, inputs, outputs) = NeuralTokenModel::regional_graph(64, 8, BUDGET, 13)?;
        let edges = |g: &Network| -> BTreeMap<_, _> {
            g.synapses()
                .map(|s| ((s.pre(), s.post()), s.weight()))
                .collect()
        };
        let before = edges(&original);
        let mut previous = BTreeSet::new();
        for n in [0, 1, 4, 8] {
            let (g, x, y) =
                NeuralTokenModel::regional_graph_with_input_feedback(64, 8, BUDGET, 13, n)?;
            assert_eq!((&inputs, &outputs), (&x, &y));
            assert!(g.neurons().eq(original.neurons()));
            assert_eq!(g.synapse_count(), original.synapse_count());
            g.validate_indices()?;
            let after = edges(&g);
            assert_eq!(after.len(), before.len());
            let mut added = BTreeSet::new();
            for (&pair, &w) in &after {
                if let Some(old) = before.get(&pair) {
                    assert_eq!(*old, w);
                } else {
                    assert!(pair.0.get() >= 16 && x.contains(&pair.1));
                    added.insert(pair);
                }
            }
            assert!(previous.is_subset(&added));
            assert_eq!(added.len(), 8 * n);
            previous = added;
            assert!(
                before
                    .keys()
                    .filter(|k| !after.contains_key(k))
                    .all(|(i, j)| i.get() >= 16 && j.get() >= 16)
            );
            for id in x {
                let afferents = g.incoming_synapses(id)?.collect::<Vec<_>>();
                assert_eq!(afferents.len(), n);
                assert!(afferents.iter().all(|s| s.is_plastic()));
            }
        }
        // 9 per input would consume 72 of 65 recurrent synapses.
        for n in [9, usize::MAX] {
            assert!(
                NeuralTokenModel::regional_graph_with_input_feedback(64, 8, BUDGET, 13, n).is_err()
            );
        }
        let dense = RegionalContacts {
            core_to_core: 48 * 47,
            ..BUDGET
        };
        assert!(
            NeuralTokenModel::regional_graph_with_input_feedback(64, 8, dense, 13, 49).is_err()
        );
        Ok(())
    }

    #[test]
    fn sparse_and_saturated_interiors_and_invalid_budgets() -> TokenResult<()> {
        for width in 1..=12 {
            let vocab = 3;
            let full = RegionalContacts {
                input_to_core: vocab * width,
                output_to_core: vocab * width,
                core_to_output: vocab * width,
                core_to_core: width * (width - 1),
            };
            let (graph, _, _) =
                NeuralTokenModel::regional_graph(2 * vocab + width, vocab, full, 12)?;
            assert_eq!(Some(graph.synapse_count()), full.total());
            assert!(
                NeuralTokenModel::regional_graph(
                    2 * vocab + width,
                    vocab,
                    RegionalContacts {
                        core_to_output: full.core_to_output + 1,
                        ..full
                    },
                    12
                )
                .is_err()
            );
        }
        for invalid in [
            RegionalContacts {
                output_to_core: 7,
                ..BUDGET
            },
            RegionalContacts {
                core_to_core: usize::MAX,
                ..BUDGET
            },
        ] {
            assert!(NeuralTokenModel::regional_graph(64, 8, invalid, 1).is_err());
        }
        Ok(())
    }
}
