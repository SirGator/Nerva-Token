mod attention;

pub use nerva::framework::mechanism::WindowAttentionSelection;

use super::{SequenceModel, TokenModel};
use crate::{
    AssociativeKeyProjection, AssociativeReadout, AttentionReadout, MultiScaleReadout,
    SequenceReport, TokenResult,
    generation::greedy_from_logits,
    memory::{
        ProjectedAssociation, associative_input, mix_associative_features, mix_features,
        score_prediction_suffix,
    },
};
use nerva::{
    core::NeuronId,
    framework::mechanism::{
        ContinuousGraph, Effects, ExecutionMode, MapMechanismError, Mechanism, MemoryState,
        PlanBudget, PlanSpec, PortRegistry, TypedPlan,
    },
};
use std::error::Error;

type Drive = Vec<(NeuronId, f32)>;
type TokenPlan<'r, 'a> = TypedPlan<'r, 'a, Drive, Vec<f32>, Box<dyn Error>>;
type Scores = (SequenceReport, usize);

/// Context variant used by a declarative Token inference plan.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum DeclarativeReadout {
    #[default]
    Backbone,
    MultiScale(MultiScaleReadout),
    Associative {
        options: AssociativeReadout,
        key_projection: AssociativeKeyProjection,
    },
    Attention {
        options: AttentionReadout,
        selection: WindowAttentionSelection,
    },
}

impl From<Option<MultiScaleReadout>> for DeclarativeReadout {
    fn from(memory: Option<MultiScaleReadout>) -> Self {
        memory.map_or(Self::Backbone, Self::MultiScale)
    }
}

struct AssociativeProjection(AssociativeKeyProjection);

impl Mechanism for AssociativeProjection {
    type Input = [f32];
    type Output = ProjectedAssociation;
    type State = ();
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<()> {
        Ok(())
    }

    fn transition(&self, features: &[f32], _: &()) -> TokenResult<(ProjectedAssociation, ())> {
        Ok((associative_input(features, self.0)?, ()))
    }
}

struct Readout<'m, 'a>(&'m SequenceModel<'a>);

impl Mechanism for Readout<'_, '_> {
    type Input = [f32];
    type Output = Vec<f32>;
    type State = ();
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<()> {
        Ok(())
    }

    fn transition(&self, activity: &[f32], _: &()) -> TokenResult<(Vec<f32>, ())> {
        let raw = self.0.gather_readout(std::iter::once(activity));
        Ok((self.0.normalize_readout_rows(&raw)?, ()))
    }
}

impl TokenModel {
    /// Greedy generation through a bounded declarative plan on the CPU.
    /// Each request starts with independent continuous graph and memory state.
    /// The graph must use continuous dynamics and a built-in halting policy.
    pub fn greedy_declarative(
        &mut self,
        prompt: &[usize],
        count: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<usize>> {
        if prompt.is_empty() || prompt.iter().any(|&token| token >= self.vocab_size()) {
            return Err("generation requires a nonempty prompt of vocabulary tokens".into());
        }

        self.with_declarative_plan(readout.into(), |model, plan| {
            with_logits(model, plan, |forward| {
                greedy_from_logits(prompt, count, forward)
            })
        })
    }

    /// Score next-token predictions after warming up a fresh declarative session.
    /// The suffix starts at the given prediction index, with index zero scoring
    /// the second token in the sequence. Returns the report and correct count.
    pub fn evaluate_declarative_suffix(
        &mut self,
        tokens: &[usize],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<(SequenceReport, usize)> {
        self.validate_prediction_suffix(tokens, first_supervised_prediction)?;
        self.with_declarative_plan(readout.into(), |model, plan| {
            score_sequence(model, plan, tokens, first_supervised_prediction)
        })
    }

    /// Score independent sequences in input order using one validated CPU plan.
    /// Each sequence starts its graph and memory at the same fresh state and seed
    /// as a single call to `evaluate_declarative_suffix`.
    pub fn evaluate_declarative_batch(
        &mut self,
        sequences: &[Vec<usize>],
        first_supervised_prediction: usize,
        readout: impl Into<DeclarativeReadout>,
    ) -> TokenResult<Vec<Scores>> {
        for sequence in sequences {
            self.validate_prediction_suffix(sequence, first_supervised_prediction)?;
        }
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        self.with_declarative_plan(readout.into(), |model, plan| {
            sequences
                .iter()
                .map(|tokens| score_sequence(model, plan, tokens, first_supervised_prediction))
                .collect()
        })
    }

    fn with_declarative_plan<T>(
        &mut self,
        readout: DeclarativeReadout,
        run: impl FnOnce(&SequenceModel<'_>, &TokenPlan<'_, '_>) -> TokenResult<T>,
    ) -> TokenResult<T> {
        let graph = ContinuousGraph::new(&self.execution, self.execution.noise_stream_state())?;
        let (model, _) = self.sequence_parts();
        let mut registry: PortRegistry<'_, Box<dyn Error>> = PortRegistry::default();
        registry.register_borrowed::<Drive, _>(
            "graph".into(),
            MapMechanismError::new(graph, Box::<dyn Error>::from),
        )?;
        registry.register_borrowed::<Vec<f32>, _>("readout".into(), Readout(&model))?;

        let mut chain = vec![
            PlanSpec::Call("graph".into()),
            PlanSpec::Call("readout".into()),
        ];
        let budget = register_context(readout, &model, &mut registry, &mut chain)?;

        let plan = registry.compile_bounded::<Drive, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        run(&model, &plan)
    }
}

fn register_context<'a>(
    readout: DeclarativeReadout,
    model: &SequenceModel<'a>,
    registry: &mut PortRegistry<'a, Box<dyn Error>>,
    chain: &mut Vec<PlanSpec>,
) -> TokenResult<PlanBudget> {
    let backbone = PlanBudget {
        calls: 2,
        node_visits: 3,
    };
    let width = model.width;
    let (context, budget) = match readout {
        DeclarativeReadout::Attention { options, selection } => {
            return attention::append_attention(options, selection, model, registry, chain);
        }
        DeclarativeReadout::Backbone => return Ok(backbone),
        DeclarativeReadout::MultiScale(options) => {
            let memory = options.build(width)?;
            if options.mix == 0.0 {
                return Ok(backbone);
            }
            let scales = memory.retentions().len();
            registry.register_borrowed::<Vec<f32>, _>(
                "memory".into(),
                MapMechanismError::new(memory, Box::<dyn Error>::from),
            )?;
            registry.register_join(
                "mix".into(),
                move |features: &Vec<f32>, state: &MemoryState| {
                    let mut mixed = features.clone();
                    mix_features(&mut mixed, state, options.mix, scales);
                    Ok(mixed)
                },
            )?;
            (
                PlanSpec::Call("memory".into()),
                PlanBudget {
                    calls: 4,
                    node_visits: 6,
                },
            )
        }
        DeclarativeReadout::Associative {
            options,
            key_projection,
        } => {
            let memory = options.build_with_projection(width, key_projection)?;
            if options.mix == 0.0 {
                return Ok(backbone);
            }
            registry.register_borrowed::<Vec<f32>, _>(
                "projection".into(),
                AssociativeProjection(key_projection),
            )?;
            registry.register_borrowed::<ProjectedAssociation, _>(
                "memory".into(),
                MapMechanismError::new(memory, Box::<dyn Error>::from),
            )?;
            registry.register_join(
                "mix".into(),
                move |features: &Vec<f32>, context: &Vec<f32>| {
                    let mut mixed = features.clone();
                    mix_associative_features(&mut mixed, context, options.mix);
                    Ok(mixed)
                },
            )?;
            (
                PlanSpec::Sequence(vec![
                    PlanSpec::Call("projection".into()),
                    PlanSpec::Call("memory".into()),
                ]),
                PlanBudget {
                    calls: 5,
                    node_visits: 8,
                },
            )
        }
    };
    chain.push(PlanSpec::Parallel {
        branches: vec![PlanSpec::Sequence(vec![]), context],
        join: "mix".into(),
    });
    Ok(budget)
}

fn with_logits<T>(
    model: &SequenceModel<'_>,
    plan: &TokenPlan<'_, '_>,
    run: impl FnOnce(&mut dyn FnMut(usize) -> TokenResult<Vec<f32>>) -> TokenResult<T>,
) -> TokenResult<T> {
    let mut session = plan.session().map_err(|error| error.to_string())?;
    run(&mut |token| {
        let features = session
            .run(model.token_input(token)?)
            .map_err(|error| error.to_string())?;
        model.readout_logits(&features)
    })
}

fn score_sequence(
    model: &SequenceModel<'_>,
    plan: &TokenPlan<'_, '_>,
    tokens: &[usize],
    first_supervised_prediction: usize,
) -> TokenResult<Scores> {
    with_logits(model, plan, |forward| {
        score_prediction_suffix(tokens, first_supervised_prediction, |token| {
            // Continuous graph execution emits no spikes.
            Ok((forward(token)?, 0))
        })
    })
}
