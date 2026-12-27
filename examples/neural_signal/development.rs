//! H108. Matched direct training with selectively enabled structural plasticity.
use super::{ActivityTrace, NeuralTokenModel, TokenResult, TrainingPhase, VOCAB};
use nerva::core::SynapseId;
use nerva::development::{ActivityFormation, ActivityFormationConfig, FormationSelection};
use nerva::framework::contacts::{Balance, sample_contacts};
use nerva::primitives::Weight;
use nerva::training::{GradientGrowth, GradientPruning, LocalOja};
use nerva_token::{NeuralBatchConfig, SequenceReport};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};

pub const HEADER: &str = "\tdevelopment\tcells\tedges\tbirths\tremoved_cells\trelay_edges\tremoved\tformed\tsurviving\twindows\tobservations\tforward_contacts";

#[derive(Default)]
pub struct Development {
    mode: String,
    pub endpoints: bool,
    seed: u64,
    births: usize,
    removed_cells: usize,
    relay_edges: usize,
    removed: usize,
    formed: BTreeSet<SynapseId>,
    windows: usize,
    observations: usize,
    contacts: u64,
    edits: Option<BufWriter<std::fs::File>>,
}

impl Development {
    pub fn new(mode: &str, seed: u64, endpoints: bool) -> TokenResult<Self> {
        let supported = if endpoints {
            matches!(
                mode,
                "oja" | "random" | "random-target" | "random-source" | "formation" | "within"
            )
        } else {
            matches!(mode, "fixed" | "oja" | "growth" | "formation" | "full")
        };
        if !supported {
            return Err("unsupported development mode".into());
        }
        Ok(Self {
            mode: mode.into(),
            endpoints,
            seed,
            ..Default::default()
        })
    }

    /// Record structural decisions by stable ID, including source and
    /// destination for additions. No additional forward pass is needed.
    pub fn record_edits(&mut self, path: &str) -> TokenResult<()> {
        let mut file = BufWriter::new(std::fs::File::create_new(path)?);
        writeln!(file, "update\tevent\tid\tsource\ttarget")?;
        self.edits = Some(file);
        Ok(())
    }

    pub fn header(&self) -> String {
        if self.endpoints {
            format!("{HEADER}\treceivers\tmax_received")
        } else {
            HEADER.to_owned()
        }
    }

    fn window(&self, model: &NeuralTokenModel, update: usize) -> TokenResult<ActivityFormation> {
        let lane = model.execution();
        let core = &lane.neuron_ids()[2 * VOCAB..];
        let ids = sample_contacts(
            core,
            model.output_ids(),
            32 * VOCAB,
            Balance::Incoming,
            self.seed ^ ((update as u64) << 32),
        )?;
        let window = ActivityFormation::from_candidates(
            lane,
            ids,
            ActivityFormationConfig {
                radius: 2048.,
                candidates_per_target: 32,
                min_samples: 352,
                min_covariance: 1e-8,
                max_new_synapses: 16,
                initial_weight: Weight::new(0.02)?,
                delay_us: 1,
            },
        )?;
        let seed = self.seed ^ ((update as u64) << 32) ^ 0x71a1_c32d_19d5_1ce3;
        let selection = match self.mode.as_str() {
            "within" => return Ok(window.centered_per_recording()),
            "random" => FormationSelection::Random { seed },
            "random-source" => FormationSelection::RandomSource { seed },
            "random-target" => FormationSelection::RandomTarget { seed },
            _ => FormationSelection::Covariance,
        };
        Ok(window.with_selection(selection))
    }

    pub fn train(
        &mut self,
        model: &mut NeuralTokenModel,
        rule: ActivityTrace,
        rows: &[Vec<usize>],
        update: usize,
        #[cfg(feature = "cuda")] device: Option<&nerva::compute::CudaCompute>,
    ) -> TokenResult<SequenceReport> {
        let phase = model.phase_scheduler().unwrap().phase();
        let development = phase == TrainingPhase::Development;
        let editing = phase != TrainingPhase::FineTuning;
        let relay = matches!(self.mode.as_str(), "growth" | "full");
        let monitor = !matches!(self.mode.as_str(), "fixed" | "oja" | "growth")
            && editing
            && update.is_multiple_of(16);
        let edges = model.execution().edges().len();
        let growth = (relay && development).then_some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: 1064,
            initial_weight: Weight::new(0.02)?,
        });
        let pruning = (relay && editing).then_some(GradientPruning {
            max_weight: Weight::new(if development { 0.01 } else { 0.07 })?,
            max_importance: if development { 1e-5 } else { 1e-4 },
            max_removals: if development { 1 } else { 4 },
        });
        let local = (self.mode != "fixed").then_some(LocalOja {
            learning_rate: 0.0005,
        });
        let mut window = monitor.then(|| self.window(model, update)).transpose()?;
        let (report, plan) = model.train_activity_language_batch(
            rule,
            rows,
            NeuralBatchConfig {
                #[cfg(feature = "cuda")]
                device,
                weights: None,
                growth,
                pruning,
                local,
                formation: window.as_mut(),
            },
        )?;
        if let Some(writer) = &mut self.edits {
            for id in &plan.removed_synapses {
                writeln!(writer, "{update}\tprune\t{}\t-\t-", id.get())?;
            }
            for id in &plan.removed_neurons {
                writeln!(writer, "{update}\tretire\t{}\t-\t-", id.get())?;
            }
            for n in &plan.neurons {
                writeln!(writer, "{update}\tbirth\t{}\t-\t-", n.id().get())?;
            }
            for s in &plan.synapses {
                writeln!(
                    writer,
                    "{update}\trelay\t{}\t{}\t{}",
                    s.id().get(),
                    s.pre().get(),
                    s.post().get()
                )?;
            }
        }
        if let Some(mut observer) = window {
            assert_eq!(observer.samples(), 352);
            self.observations += observer.samples();
            self.windows += 1;
            let ceiling = model
                .execution()
                .edges()
                .synapse_ids()
                .iter()
                .max()
                .copied();
            let added = model.form_activity_synapses(&mut observer)?;
            assert!(added <= if development { 16 } else { 8 });
            let before = self.formed.len();
            for &id in model.execution().edges().synapse_ids() {
                if Some(id) > ceiling {
                    let syn = model.execution().network().synapse(id).unwrap();
                    assert!(syn.pre().get() >= 2 * VOCAB as u64);
                    assert!(model.output_ids().contains(&syn.post()));
                    assert!(self.formed.insert(id));
                    if let Some(writer) = &mut self.edits {
                        writeln!(
                            writer,
                            "{update}\tform\t{}\t{}\t{}",
                            id.get(),
                            syn.pre().get(),
                            syn.post().get()
                        )?;
                    }
                }
            }
            assert_eq!(self.formed.len() - before, added);
        }
        assert!(
            plan.removed_neurons
                .iter()
                .all(|id| id.get() >= 2 * VOCAB as u64)
        );
        if let Some(writer) = &mut self.edits {
            writer.flush()?;
        }
        self.removed_cells += plan.removed_neurons.len();
        assert!(development || plan.neurons.is_empty());
        assert!(editing || plan.is_empty());
        self.births += plan.neurons.len();
        self.relay_edges += plan.synapses.len();
        self.removed += plan.removed_synapses.len();
        self.contacts += 4 * report.tokens as u64 * edges as u64;
        Ok(report)
    }

    pub fn summary(&self, model: &NeuralTokenModel) -> String {
        let lane = model.execution();
        let (cells, edges) = (lane.edges().rows(), lane.edges().len());
        assert_eq!(cells, 1000 + self.births - self.removed_cells);
        assert_eq!(
            edges,
            16000 + self.relay_edges + self.formed.len() - self.removed
        );
        assert!(
            model
                .input_ids()
                .iter()
                .chain(model.output_ids())
                .enumerate()
                .all(|(i, id)| id.get() == i as u64)
        );
        let mut receivers = BTreeMap::new();
        for &id in &self.formed {
            if let Some(s) = lane.network().synapse(id) {
                *receivers.entry(s.post()).or_insert(0usize) += 1;
            }
        }
        let surviving: usize = receivers.values().sum();
        let endpoints = if self.endpoints {
            format!(
                "\t{}\t{}",
                receivers.len(),
                receivers.values().max().copied().unwrap_or(0)
            )
        } else {
            String::new()
        };
        format!(
            "\t{}\t{cells}\t{edges}\t{}\t{}\t{}\t{}\t{}\t{surviving}\t{}\t{}\t{}{endpoints}",
            self.mode,
            self.births,
            self.removed_cells,
            self.relay_edges,
            self.removed,
            self.formed.len(),
            self.windows,
            self.observations,
            self.contacts
        )
    }
}
