//! H101. Matrix vs direct token ports with matched examples, graph and phase clock.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;
#[path = "fast_language/prose.rs"]
mod prose;

use corpus::{Corpus, LEN};
use nerva::core::continuous::ContinuousParams;
use nerva::primitives::Weight;
use nerva::training::{
    GradientGrowth, GradientPruning, LocalOja, PhaseBudgets, PhaseScheduler, TrainingPhase,
    TransitionConfig,
};
use nerva_token::{
    ActivityTrace, NeuralTokenConfig, NeuralTokenModel, OutputHomeostasis, SplitMix64,
    SynapticWriteGate, TokenConfig, TokenModel, TokenResult, TokenStep,
};
use std::io::{self, Write};
use std::time::Instant;

const VOCAB: usize = 135;
const BATCH: usize = 4;
const VERB: usize = 19;
const ANIMAL: usize = 10;

enum Model {
    Matrix(TokenModel),
    Direct(NeuralTokenModel),
}

// Both public interfaces expose the same operations. A Direct model never
// needs to export a TokenModel, even for training or free generation.
macro_rules! using {
    ($model:expr, $m:ident, $body:expr) => {
        match $model {
            Model::Matrix($m) => $body,
            Model::Direct($m) => $body,
        }
    };
}

fn build(seed: u64, arm: &str) -> TokenResult<Model> {
    let options = NeuralTokenConfig {
        seed,
        ..Default::default()
    };
    let (graph, inputs, outputs) = NeuralTokenModel::seed_graph(1000, VOCAB, 16, seed)?;
    let mut model = match arm {
        "matrix" => Model::Matrix(TokenModel::from_network(
            VOCAB,
            TokenConfig {
                embedding_dim: VOCAB,
                readout_width: VOCAB,
                hidden_width: 1000 - 2 * VOCAB,
                backbone_learning_rate: options.learning_rate,
                head_learning_rate: 0.003,
                calibration_tokens: 2,
                seed,
                ..Default::default()
            },
            graph,
            inputs,
            outputs,
            ContinuousParams {
                memory: 0.3,
                ..Default::default()
            },
            options.input_amplitude,
        )?),
        "direct" | "fixed" | "bias" => {
            let mut model = NeuralTokenModel::from_network(graph, inputs, outputs, options)?;
            if arm == "bias" {
                model.enable_trainable_cell_biases()?;
            }
            Model::Direct(model)
        }
        _ => return Err("unknown arm".into()),
    };
    let scheduler = PhaseScheduler::new(TransitionConfig {
        stability_windows: u32::MAX,
        yield_windows: u32::MAX,
        max_development_evaluations: 1,
        max_consolidation_evaluations: 1,
        ..Default::default()
    })?;
    using!(&mut model, m, m.use_phase_scheduler(scheduler));
    Ok(model)
}

fn top(step: &TokenStep) -> usize {
    assert_eq!(step.logits.len(), VOCAB);
    assert!(step.logits.iter().all(|x| x.is_finite()));
    step.logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn histogram(counts: &[usize; VOCAB]) -> String {
    let (id, count) = counts.iter().enumerate().max_by_key(|(_, n)| *n).unwrap();
    let distinct = counts.iter().filter(|&&n| n > 0).count();
    format!("{distinct}\t{id}\t{count}")
}

fn pairs(hits: &[bool]) -> usize {
    hits.as_chunks::<2>()
        .0
        .iter()
        .filter(|pair| pair[0] && pair[1])
        .count()
}

struct Pilot<'a> {
    model: Model,
    trace: ActivityTrace,
    prefix: String,
    stories: bool,
    structure: bool,
    homeostasis: Option<OutputHomeostasis>,
    focus_verb: bool,
    data: &'a Corpus,
    updates: usize,
    changes: [usize; 4],
    training_seconds: f64,
}

impl Pilot<'_> {
    fn phase(&self) -> TrainingPhase {
        using!(&self.model, m, m.phase_scheduler().unwrap().phase())
    }
    fn train(&mut self, rows: &[Vec<usize>]) -> TokenResult<()> {
        let start = Instant::now();
        let phase = self.phase();
        let development = phase == TrainingPhase::Development;
        let growth = (self.structure && development).then_some(GradientGrowth {
            minimum_descent: 0.,
            max_neurons: 1064,
            initial_weight: Weight::new(0.02)?,
        });
        let pruning =
            (self.structure && phase != TrainingPhase::FineTuning).then_some(GradientPruning {
                max_weight: Weight::new(if development { 0.01 } else { 0.07 })?,
                max_importance: if development { 1e-5 } else { 1e-4 },
                // PhaseSettings halves this cap during consolidation.
                max_removals: if development { 1 } else { 4 },
            });
        let local = Some(LocalOja {
            learning_rate: 0.0005,
        });
        let (report, plan) = if let Some(config) = self.homeostasis {
            let Model::Direct(model) = &mut self.model else {
                return Err("homeostasis requires direct ports".into());
            };
            let report = if self.focus_verb {
                let mut weights = vec![vec![1; LEN - 1]; rows.len()];
                for sequence in &mut weights {
                    sequence[VERB - 1] = 64;
                }
                model.train_activity_language_homeostatic_weighted(
                    self.trace, rows, &weights, config,
                )?
            } else {
                model.train_activity_language_homeostatic(self.trace, rows, config)?
            };
            (report, Default::default())
        } else {
            using!(
                &mut self.model,
                m,
                m.train_activity_language_with_structure(self.trace, rows, growth, pruning, local)
            )?
        };
        self.training_seconds += start.elapsed().as_secs_f64();
        assert_eq!(report.tokens, BATCH * (LEN - 1));
        assert!(report.loss.is_finite());
        if !self.structure || phase == TrainingPhase::FineTuning {
            assert!(plan.is_empty());
        }
        assert!(plan.neurons.len() <= usize::from(development));
        assert!(plan.removed_synapses.len() <= if development { 1 } else { 2 });
        self.updates += 1;
        self.changes[0] += plan.neurons.len();
        self.changes[1] += plan.synapses.len();
        self.changes[2] += plan.removed_neurons.len();
        self.changes[3] += plan.removed_synapses.len();
        Ok(())
    }

    fn generate(&mut self) -> TokenResult<String> {
        let mut hits = 0;
        let mut exact = 0;
        let mut counts = [0; VOCAB];
        let mut verbs = Vec::new();
        for row in &self.data.test {
            using!(&mut self.model, m, m.reset_state())?;
            using!(&mut self.model, m, m.clear_synaptic_trace());
            let mut stream = using!(&mut self.model, m, m.activity_stream(&[1.; 4], self.trace))?;
            let mut predicted = 0;
            let mut matched = 0;
            let mut verb = false;
            for at in 1..LEN {
                let input = if at <= ANIMAL + 1 {
                    row[at - 1]
                } else {
                    predicted
                };
                for tick in 0..4 {
                    stream.tick((tick == 0).then_some(input))?;
                }
                if at <= ANIMAL {
                    continue;
                }
                predicted = top(&stream.observe()?);
                counts[predicted] += 1;
                let correct = predicted == row[at];
                matched += usize::from(correct);
                if at == VERB {
                    verb = correct;
                }
                if self.stories && predicted == corpus::EOS {
                    break;
                }
            }
            hits += matched;
            exact += usize::from(matched == LEN - ANIMAL - 1);
            verbs.push(verb);
        }
        let pairs = if self.stories {
            pairs(&verbs).to_string()
        } else {
            "NA".into()
        };
        Ok(format!("{hits}\t{exact}\t{pairs}\t{}", histogram(&counts)))
    }

    fn score(&mut self, stage: &str) -> TokenResult<f32> {
        let rows = if stage == "validation" {
            &self.data.validation
        } else {
            &self.data.test
        };
        let trace = if stage == "no-write" {
            ActivityTrace {
                scale: 0.,
                ..self.trace
            }
        } else {
            self.trace
        };
        let mut hits = 0;
        let mut verbs = Vec::new();
        let mut chars = 0;
        let mut counts = [0; VOCAB];
        let observe = |position, token: usize, step: &TokenStep| {
            let prediction = top(step);
            counts[prediction] += 1;
            let correct = prediction == token;
            hits += usize::from(correct);
            if self.stories && position == VERB {
                verbs.push(correct);
            }
            if !self.stories {
                chars += self.data.vocab[token].len();
            }
        };
        let report = using!(
            &mut self.model,
            m,
            m.evaluate_activity_language_observed(trace, rows, observe)
        )?;
        assert!(report.loss.is_finite());
        assert_eq!(report.tokens, rows.len() * (LEN - 1));
        let metrics = if self.stories {
            let matched = verbs.iter().filter(|&&b| b).count();
            format!("NA\t{matched}\t{}", pairs(&verbs))
        } else {
            format!("{chars}\tNA\tNA")
        };
        let free = if stage == "test" {
            self.generate()?
        } else {
            "NA\tNA\tNA\tNA\tNA\tNA".into()
        };
        let net = using!(&self.model, m, m.execution().network());
        let [born, formed, removed, pruned] = self.changes;
        let cells = net.neuron_count();
        let edges = net.synapse_count();
        assert_eq!(cells, 1000 + born - removed);
        assert_eq!(edges, 16000 + formed - pruned);
        let learned = net.synapses().filter(|s| s.is_plastic()).count()
            + match &self.model {
                Model::Matrix(_) => 2 + VOCAB * (2 * VOCAB + 1),
                Model::Direct(m) if m.trainable_cell_biases() > 0 => {
                    assert_eq!(m.trainable_cell_biases(), cells);
                    cells + 1
                }
                Model::Direct(_) => 2,
            };
        println!(
            "{}\t{stage}\t{:?}\t{}\t{}\t{cells}\t{edges}\t{learned}\t{born}\t{formed}\t{removed}\t{pruned}\t{}\t{:.9}\t{hits}\t{metrics}\t{free}\t{}\t{:.6}",
            self.prefix,
            self.phase(),
            self.updates,
            self.updates * BATCH * (LEN - 1),
            report.tokens,
            report.loss,
            histogram(&counts),
            self.training_seconds
        );
        io::stdout().flush()?;
        Ok(report.loss)
    }
}

/// Descriptive frequency controls. Each within-block training target occurs once.
fn frequencies(data: &Corpus, label: &str) {
    let mut before = [0usize; VOCAB];
    let mut after = [0usize; VOCAB];
    let mut transitions = vec![[0usize; VOCAB]; VOCAB];
    for row in &data.train {
        for p in row.windows(2) {
            before[p[0]] += 1;
            after[p[1]] += 1;
            transitions[p[0]][p[1]] += 1;
        }
    }
    let n = after.iter().sum::<usize>();
    let unigram = after.map(|c| (c + 1) as f64 / (n + VOCAB) as f64);
    for arm in ["unigram", "bigram"] {
        let mut nll = 0.;
        let mut hits = 0;
        let mut counts = [0usize; VOCAB];
        for row in &data.test {
            for pair in row.windows(2) {
                let x = pair[0];
                let p = |y: usize| {
                    if arm == "unigram" {
                        unigram[y]
                    } else {
                        (transitions[x][y] as f64 + 10. * unigram[y]) / (before[x] as f64 + 10.)
                    }
                };
                let winner = (0..VOCAB).max_by(|&a, &b| p(a).total_cmp(&p(b))).unwrap();
                counts[winner] += 1;
                hits += usize::from(winner == pair[1]);
                nll -= p(pair[1]).ln();
            }
        }
        let scored = counts.iter().sum::<usize>();
        println!(
            "{label}\t{arm}\t{n}\t{scored}\t{:.9}\t{hits}\t{}",
            nll / scored as f64,
            histogram(&counts)
        );
    }
}

fn main() -> TokenResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, dir] = args.as_slice()
        && mode == "--frequencies"
    {
        println!("data\tarm\ttrain_targets\tscored\tnll\thits\ttypes\tmode\tcount");
        frequencies(&corpus::build(256, 64, 64), "stories");
        frequencies(&prose::books(dir.as_ref())?, "books");
        return Ok(());
    }
    let [seed, arm, corpus, rest @ ..] = args.as_slice() else {
        return Err("expected SEED matrix|direct|fixed|bias|rest-<strength>|focus-<strength> stories|books [DIR]".into());
    };
    let seed: u64 = seed.parse()?;
    let focus_verb = arm.starts_with("focus-");
    let homeostasis = arm
        .strip_prefix("rest-")
        .or_else(|| arm.strip_prefix("focus-"))
        .map(str::parse::<f32>)
        .transpose()?
        .map(|strength| OutputHomeostasis { strength, ticks: 4 });
    let data = match (corpus.as_str(), rest) {
        ("stories", []) => corpus::build(256, 64, 64),
        ("books", [dir]) => prose::books(dir.as_ref())?,
        _ => return Err("expected stories or books DIR".into()),
    };
    if data.vocab.len() != VOCAB || !(13501..=13503).contains(&seed) {
        return Err("invalid pilot corpus or seed".into());
    }
    let stories = corpus == "stories";
    if focus_verb && !stories {
        return Err("verb supervision requires the tagged story corpus".into());
    }
    if !stories {
        for (split, rows) in [
            ("train", &data.train),
            ("validation", &data.validation),
            ("test", &data.test),
        ] {
            let chars: usize = rows.iter().flatten().map(|&id| data.vocab[id].len()).sum();
            eprintln!(
                "{split}: {} tokens, {chars} normalized characters",
                rows.len() * LEN
            );
        }
    }
    let trace = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut pilot = Pilot {
        model: build(seed, if homeostasis.is_some() { "fixed" } else { arm })?,
        trace,
        prefix: format!("{corpus}\t{seed}\t{arm}"),
        stories,
        structure: arm != "fixed" && homeostasis.is_none(),
        homeostasis,
        focus_verb,
        data: &data,
        updates: 0,
        changes: [0; 4],
        training_seconds: 0.,
    };
    println!(
        "data\tseed\tarm\tstage\tphase\tupdates\ttrain_targets\tcells\tedges\tlearned\tborn\tformed\tremoved\tpruned\tscored\tnll\thits\tchars\tverbs\tpairs\tfree_hits\tfree_exact\tfree_pairs\tfree_types\tfree_mode\tfree_count\ttypes\tmode\tcount\ttrain_seconds"
    );
    pilot.score("validation")?;
    let mut indices: Vec<_> = (0..data.train.len()).collect();
    let mut rng = SplitMix64::new(94100);
    for epoch in 1..=16 {
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            indices.swap(i, j);
        }
        let order = if stories {
            pair_order::paired(&indices)
        } else {
            indices.clone()
        };
        for batch in order.as_chunks::<BATCH>().0 {
            let rows: Vec<_> = batch.iter().map(|&i| data.train[i].clone()).collect();
            pilot.train(&rows)?;
        }
        if matches!(epoch, 4 | 8 | 16) {
            let loss = pilot.score("validation")?;
            if epoch != 16 {
                let event = using!(
                    &mut pilot.model,
                    m,
                    m.observe_training_quality(-loss, PhaseBudgets::default())
                )?;
                assert!(event.is_some());
            }
        }
    }
    assert_eq!(pilot.phase(), TrainingPhase::FineTuning);
    pilot.score("test")?;
    pilot.score("no-write")?;
    Ok(())
}
