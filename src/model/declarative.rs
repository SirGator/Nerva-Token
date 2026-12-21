use super::{SequenceModel, TokenModel};
use crate::{MultiScaleReadout, TokenResult, generation::greedy_from_logits, memory::mix_features};
use nerva::{
    core::NeuronId,
    framework::mechanism::{
        ContinuousGraph, Effects, ExecutionMode, MapMechanismError, Mechanism, MemoryState,
        PlanBudget, PlanSpec, PortRegistry,
    },
};
use std::error::Error;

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
        memory: Option<MultiScaleReadout>,
    ) -> TokenResult<Vec<usize>> {
        if prompt.is_empty() || prompt.iter().any(|&token| token >= self.vocab_size()) {
            return Err("generation requires a nonempty prompt of vocabulary tokens".into());
        }

        type Drive = Vec<(NeuronId, f32)>;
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
        let budget = if let Some(options) = memory {
            let memory = options.build(model.width)?;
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
            chain.push(PlanSpec::Parallel {
                branches: vec![PlanSpec::Sequence(vec![]), PlanSpec::Call("memory".into())],
                join: "mix".into(),
            });
            PlanBudget {
                calls: 4,
                node_visits: 6,
            }
        } else {
            PlanBudget {
                calls: 2,
                node_visits: 3,
            }
        };

        let plan = registry.compile_bounded::<Drive, Vec<f32>>(
            &PlanSpec::Sequence(chain),
            ExecutionMode::TokenInference,
            budget,
        )?;
        let mut session = plan.session().map_err(|error| error.to_string())?;
        greedy_from_logits(prompt, count, |token| {
            let features = session
                .run(model.token_input(token)?)
                .map_err(|error| error.to_string())?;
            model.readout_logits(&features)
        })
    }
}
