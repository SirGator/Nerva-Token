use crate::{
    AttentionReadout, TokenResult,
    attention::{AttentionScales, project},
};
use nerva::{
    compute::tensor::{attention::KeyValueWindow, positions::Rotary},
    framework::mechanism::{
        Effects, KeyValueRow, MapMechanismError, Mechanism, PlanBudget, PlanSpec, PortRegistry,
        WindowAttention, WindowAttentionInput, WindowAttentionSelection, WindowMemory,
    },
};
use std::{borrow::Borrow, error::Error, rc::Rc};

struct Projection<'a> {
    scales: Option<&'a AttentionScales>,
    rotary: Option<Rotary>,
}

struct ProjectedRow {
    features: Vec<f32>,
    query: Vec<f32>,
    write: KeyValueRow,
}

impl Borrow<KeyValueRow> for ProjectedRow {
    fn borrow(&self) -> &KeyValueRow {
        &self.write
    }
}

impl Mechanism for Projection<'_> {
    type Input = [f32];
    type Output = ProjectedRow;
    type State = usize;
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<usize> {
        Ok(0)
    }

    fn transition(&self, features: &[f32], position: &usize) -> TokenResult<(ProjectedRow, usize)> {
        let next = position
            .checked_add(1)
            .ok_or("attention position overflows")?;
        let rotate = |row: Vec<f32>| -> TokenResult<Vec<f32>> {
            match &self.rotary {
                Some(rotary) => Ok(rotary.forward(&row, *position)?),
                None => Ok(row),
            }
        };
        let key = rotate(project(features, self.scales, 1))?;
        let query = if self.scales.is_some() && *position != 0 {
            rotate(project(features, self.scales, 0))?
        } else {
            key.clone()
        };
        let write = KeyValueRow {
            key,
            value: project(features, self.scales, 2),
        };
        Ok((
            ProjectedRow {
                features: features.to_vec(),
                query,
                write,
            },
            next,
        ))
    }
}

struct ReadoutInput {
    features: Vec<f32>,
    attention: WindowAttentionInput,
}

struct AttentionResidual {
    attention: WindowAttention,
    mix: f32,
    projected_values: bool,
}

impl Mechanism for AttentionResidual {
    type Input = ReadoutInput;
    type Output = Vec<f32>;
    type State = ();
    type Error = Box<dyn Error>;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> TokenResult<()> {
        Ok(())
    }

    fn transition(&self, input: &ReadoutInput, _: &()) -> TokenResult<(Vec<f32>, ())> {
        let mut features = input.features.clone();
        let context;
        let values = if input.attention.window.len() == 1 {
            if !self.projected_values {
                return Ok((features, ()));
            }
            input.attention.window.get(0).expect("one visible entry").1
        } else {
            (context, ()) = self.attention.transition(&input.attention, &())?;
            &context
        };
        for (feature, &value) in features.iter_mut().zip(values) {
            *feature = (1.0 - self.mix) * *feature + self.mix * value;
        }
        Ok((features, ()))
    }
}

pub(super) fn append_attention<'a>(
    options: AttentionReadout,
    selection: WindowAttentionSelection,
    model: &super::SequenceModel<'a>,
    registry: &mut PortRegistry<'a, Box<dyn Error>>,
    chain: &mut Vec<PlanSpec>,
) -> TokenResult<PlanBudget> {
    let width = model.width;
    options.validate(width)?;
    if options.mix == 0.0 || options.window.get() == 1 {
        return Ok(PlanBudget {
            calls: 2,
            node_visits: 3,
        });
    }
    let scales = model.attention_scales;
    let rotary = options
        .rotary_base
        .map(|base| Rotary::new(width, base))
        .transpose()?;
    registry.register_borrowed::<Vec<f32>, _>(
        "attention_projection".into(),
        Projection { scales, rotary },
    )?;
    registry.register_borrowed::<ProjectedRow, _>(
        "attention_window".into(),
        MapMechanismError::new(
            WindowMemory::new(options.window, width, width)?,
            Box::<dyn Error>::from,
        ),
    )?;
    registry.register_join(
        "attention_inputs".into(),
        |row: &ProjectedRow, window: &Rc<KeyValueWindow>| {
            Ok(ReadoutInput {
                features: row.features.clone(),
                attention: WindowAttentionInput {
                    query: row.query.clone(),
                    window: Rc::clone(window),
                },
            })
        },
    )?;
    registry.register(
        "attention_residual".into(),
        AttentionResidual {
            attention: WindowAttention::new(selection, model.attention_relative_bias.to_vec())?,
            mix: options.mix,
            projected_values: scales.is_some(),
        },
    )?;
    chain.extend([
        PlanSpec::Call("attention_projection".into()),
        PlanSpec::Parallel {
            branches: vec![
                PlanSpec::Sequence(vec![]),
                PlanSpec::Call("attention_window".into()),
            ],
            join: "attention_inputs".into(),
        },
        PlanSpec::Call("attention_residual".into()),
    ]);
    Ok(PlanBudget {
        calls: 6,
        node_visits: 8,
    })
}
