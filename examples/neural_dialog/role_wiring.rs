//! Only initial afferents change. All groups disappear before the first tick.
use super::{N, SplitMix64, TokenResult, shuffle};
use nerva::core::{Network, NeuronId, Synapse};
use nerva::framework::contacts::sample_even_contacts;

fn targets(
    seed: u64,
    mode: &str,
    inputs: &[NeuronId],
    mut core: Vec<NeuronId>,
) -> TokenResult<Vec<Vec<NeuronId>>> {
    if inputs.len() != 8 || core.len() != 32 {
        return Err("expected eight inputs and 32 core cells".into());
    }
    let mut rng = SplitMix64::new(seed ^ 0x85e9_1d4b_8512_a876);
    shuffle(&mut rng, &mut core);
    let mut rows = vec![vec![]; inputs.len()];
    let mut project = |from: &[NeuronId], to: &[NeuronId], count| -> TokenResult<()> {
        for (src, dst) in sample_even_contacts(from, to, count, rng.next_u64())? {
            let i = inputs.iter().position(|&id| id == src).unwrap();
            rows[i].push(dst);
        }
        Ok(())
    };
    match mode {
        "even" => project(inputs, &core, 96)?,
        "aligned" | "sham" => {
            let (letters, selectors) = inputs.split_at(N);
            project(letters, &core[..16], 48)?;
            project(selectors, &core[16..24], 16)?;
            project(letters, &core[24..], 24)?;
            project(selectors, &core[24..], 8)?;
        }
        _ => return Err("expected original, even, aligned or sham".into()),
    }
    for row in &mut rows {
        // Preserve the receptor's set of initial weights. Mix their
        // assignment to private and shared targets independently of delay.
        shuffle(&mut rng, row);
    }
    if mode == "sham" {
        let mut letters: Vec<_> = (0..N).collect();
        shuffle(&mut rng, &mut letters);
        rows.swap(letters[0], N);
        rows.swap(letters[1], N + 1);
    }
    Ok(rows)
}

pub(super) fn install(
    graph: &mut Network,
    inputs: &[NeuronId],
    mode: &str,
    seed: u64,
) -> TokenResult<()> {
    if mode == "original" {
        return Ok(());
    }
    let core = graph.neuron_ids().skip(2 * inputs.len()).collect();
    let rows = targets(seed, mode, inputs, core)?;
    for (&source, row) in inputs.iter().zip(rows) {
        let ids = graph.outgoing_synapse_ids(source).to_vec();
        if ids.len() != row.len() {
            return Err("incompatible input budget".into());
        }
        for (id, target) in ids.into_iter().zip(row) {
            let old = graph.remove_synapse(id)?;
            graph.add_synapse(Synapse::new(
                id,
                source,
                target,
                old.weight(),
                old.delay_us(),
                old.is_plastic(),
            )?)?;
        }
    }
    graph.validate_indices()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::{NeuralTokenModel, RegionalContacts};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn only_initial_receptor_destinations_change() -> TokenResult<()> {
        let config = RegionalContacts {
            input_to_core: 96,
            core_to_core: 192,
            core_to_output: 96,
            output_to_core: 16,
        };
        for seed in 16465..16485 {
            let (original, inputs, _) = NeuralTokenModel::regional_graph(48, 8, config, seed)?;
            let mut reference = Vec::new();
            for mode in ["even", "aligned", "sham"] {
                let mut g = original.clone();
                install(&mut g, &inputs, mode, seed)?;
                assert_eq!(g.synapse_count(), 400);
                let mut incoming = BTreeMap::<_, [usize; 2]>::new();
                for s in g.synapses() {
                    let before = original.synapse(s.id()).unwrap();
                    assert_eq!((s.pre(), s.weight()), (before.pre(), before.weight()));
                    if s.pre().get() < 8 {
                        assert!(s.post().get() >= 16);
                        incoming.entry(s.post()).or_default()[usize::from(s.pre().get() >= 6)] += 1;
                    } else {
                        assert_eq!(s, before);
                    }
                }
                let mut rows = vec![];
                for &src in &inputs {
                    let row: BTreeSet<_> = g.outgoing_synapses(src)?.map(Synapse::post).collect();
                    assert_eq!(row.len(), 12);
                    rows.push(row);
                }
                assert_eq!(incoming.len(), 32);
                if mode == "even" {
                    assert!(incoming.values().all(|d| d[0] + d[1] == 3));
                } else if mode == "aligned" {
                    for (counts, expected) in [([3, 0], 16), ([0, 2], 8), ([3, 1], 8)] {
                        assert_eq!(
                            incoming.values().filter(|&&d| d == counts).count(),
                            expected
                        );
                    }
                    rows.sort();
                    reference = rows;
                } else {
                    rows.sort();
                    assert_eq!(reference, rows);
                }
            }
        }
        Ok(())
    }
}
