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
    vocab: usize,
}

impl Density {
    pub fn new(cells: usize, scale: usize) -> TokenResult<Self> {
        if !matches!(cells, 526 | 1000 | 1730) || !matches!(scale, 1 | 2) {
            return Err("unsupported density control".into());
        }
        Self::for_width(cells, scale, VOCAB)
    }

    /// Keep a 1,000-cell reference with its own port budget per vocabulary.
    pub fn for_width(cells: usize, scale: usize, vocab: usize) -> TokenResult<Self> {
        if !(1..500).contains(&vocab) || cells <= 2 * vocab || !matches!(scale, 1 | 2) {
            return Err("unsupported regional width or reference".into());
        }
        Ok(Self {
            cells,
            scale,
            vocab,
        })
    }

    pub fn gain(self) -> f32 {
        3000. * self.scale as f32 / self.cells as f32
    }

    pub fn factors(self, arm: &str) -> TokenResult<ProjectionScale> {
        let k = self.scale as f32;
        let r = (self.cells - 2 * self.vocab) as f32 / ((1000 - 2 * self.vocab) as f32 * k);
        let [input, lateral, output, feedback] = match arm {
            "raw" => [1.; 4],
            "uniform" => [(r / k).sqrt(); 4],
            "target" => [r, r, 1. / k, r],
            "loop" => [1., r, 1., r / k],
            _ => return Err("unknown projection initialization".into()),
        };
        Ok(ProjectionScale {
            vocab: self.vocab as u64,
            input,
            lateral,
            output,
            feedback,
        })
    }

    pub fn build(self, seed: u64) -> TokenResult<(Network, Vec<NeuronId>, Vec<NeuronId>)> {
        let k = self.scale;
        NeuralTokenModel::regional_graph(
            self.cells,
            self.vocab,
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

#[derive(Clone, Copy)]
pub struct ProjectionScale {
    vocab: u64,
    input: f32,
    lateral: f32,
    output: f32,
    feedback: f32,
}

impl ProjectionScale {
    pub fn multiplier(self, source: NeuronId, target: NeuronId) -> f32 {
        if source.get() < self.vocab {
            self.input
        } else if source.get() < 2 * self.vocab {
            self.feedback
        } else if target.get() < 2 * self.vocab {
            self.output
        } else {
            self.lateral
        }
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

#[test]
fn scaled_starts_preserve_loop_product_relative_to_the_reference() -> TokenResult<()> {
    for cells in [526, 1000, 1730] {
        for k in [1, 2] {
            for mode in ["uniform", "target", "loop"] {
                let profile = Density::new(cells, k)?.factors(mode)?;
                let width = (cells - 2 * VOCAB) as f32;
                let input = NeuronId(0);
                let out = NeuronId(VOCAB as u64);
                let core = NeuronId((2 * VOCAB) as u64);
                let ratio = 730. * (k * k) as f32 / width
                    * profile.multiplier(out, core)
                    * profile.multiplier(core, out);
                assert!((ratio - 1.).abs() < 1e-6);
                if mode == "loop" {
                    assert_eq!(profile.multiplier(input, core), 1.);
                    assert_eq!(profile.multiplier(core, out), 1.);
                }
                if mode != "uniform" {
                    assert!(
                        (profile.multiplier(core, core) * 730. * k as f32 / width - 1.).abs()
                            < 1e-6
                    );
                }
            }
        }
    }
    Ok(())
}

pub fn balance_books(dir: &Path) -> TokenResult<Corpus> {
    let mut data = prose::with_counts(dir, 2048, 256, 2880)?;
    data.test.drain(..2368);
    Ok(data)
}

#[test]
#[ignore = "requires NERVA_PROSE_DIR with the three pinned source books"]
fn new_balance_windows_use_the_same_training_but_no_previous_test_block() -> TokenResult<()> {
    let dir = std::env::var("NERVA_PROSE_DIR")?;
    let previous = prose::with_counts(dir.as_ref(), 2048, 256, 2368)?;
    let next = balance_books(dir.as_ref())?;
    assert_eq!(next.vocab, previous.vocab);
    assert_eq!(next.train, previous.train);
    assert_eq!(next.validation, previous.validation);
    assert_eq!(next.test.len(), 512);
    assert!(next.test.iter().all(|block| !previous.test.contains(block)));
    Ok(())
}
