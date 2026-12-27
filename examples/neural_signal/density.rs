//! Width and edge budget controls on otherwise identical regional networks.
use super::{Corpus, NeuralTokenModel, TokenResult, VOCAB, prose};
use nerva::core::{Network, NeuronId};
use nerva_token::RegionalContacts;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy)]
pub struct Density {
    cells: usize,
    scale: usize,
}

impl Density {
    pub fn new(cells: usize, scale: usize) -> TokenResult<Self> {
        if !matches!(cells, 526 | 1000 | 1730) || !matches!(scale, 1 | 2) {
            return Err("unsupported density control".into());
        }
        Ok(Self { cells, scale })
    }

    pub fn gain(self) -> f32 {
        3000. * self.scale as f32 / self.cells as f32
    }

    pub fn build(self, seed: u64) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
        let k = self.scale;
        NeuralTokenModel::regional_graph(
            self.cells,
            VOCAB,
            RegionalContacts {
                input_to_core: 5400 * k,
                core_to_output: 5400 * k,
                core_to_core: 3040 * k,
                output_to_core: 2160 * k,
            },
            seed,
        )
    }
}

pub const HEADER: &str = "\tneurons\tedges\ttwo_step_paths\treached_pairs\tmax_incoming";

/// All sampled graphs use ordered distinct rows [inputs, outputs, interior].
/// Count two-edge routes and unique destinations without a dense adjacency.
pub fn columns(model: &NeuralTokenModel) -> String {
    let graph = model.execution().edges();
    let mut successors = vec![vec![]; graph.rows()];
    let mut incoming = vec![0; graph.rows()];
    for (&source, &target) in graph.sources().iter().zip(graph.targets()) {
        successors[source as usize].push(target as usize);
        incoming[target as usize] += 1;
    }
    let mut paths = 0usize;
    let mut pairs = 0usize;
    for core in &successors[..VOCAB] {
        let mut reached = BTreeSet::new();
        for &row in core {
            for &target in &successors[row] {
                if (VOCAB..2 * VOCAB).contains(&target) {
                    paths += 1;
                    reached.insert(target);
                }
            }
        }
        pairs += reached.len();
    }
    format!(
        "\t{}\t{}\t{paths}\t{pairs}\t{}",
        graph.rows(),
        graph.len(),
        incoming.iter().max().unwrap()
    )
}

pub fn books(dir: &Path) -> TokenResult<Corpus> {
    let mut data = prose::with_counts(dir, 2048, 256, 2368)?;
    data.test.drain(..1856);
    Ok(data)
}

#[test]
fn reference_matches_broad_and_larger_budgets_keep_more_short_paths() -> TokenResult<()> {
    for n in [526, 1000, 1730] {
        let mut previous = 0;
        for k in [1, 2] {
            let spec = Density::new(n, k)?;
            let (graph, inputs, outputs) = spec.build(14501)?;
            if n == 1000 && k == 1 {
                assert_eq!(spec.gain(), 3.);
                assert_eq!(graph, super::regions::build("broad", 14501)?.0);
            }
            assert_eq!(graph.synapse_count(), k * 16000);
            let mut paths = 0usize;
            for &id in &inputs {
                for &e in graph.outgoing_synapse_ids(id) {
                    let core = graph.synapse(e).unwrap().post();
                    for &f in graph.outgoing_synapse_ids(core) {
                        paths += usize::from(outputs.contains(&graph.synapse(f).unwrap().post()));
                    }
                }
            }
            let m = NeuralTokenModel::from_network(graph, inputs, outputs, Default::default())?;
            let metadata: Vec<usize> = columns(&m)
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(metadata[..3], [n, k * 16000, paths]);
            assert!(paths > previous && metadata[3] <= VOCAB * VOCAB);
            previous = paths;
        }
    }
    Ok(())
}
