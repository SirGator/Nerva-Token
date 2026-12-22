use super::{AssociativeReadout, ProjectedAssociation, coordinate_association};
use crate::TokenResult;
use std::num::NonZeroUsize;

/// Discrete vocabulary roles for a fixed coordinate address space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyedRole {
    #[default]
    Hold,
    Write(usize),
    Read(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct KeyedRecallAddresses {
    pub capacity: NonZeroUsize,
    pub roles: Vec<KeyedRole>,
}

/// An associative readout with explicit keys and differentiable stored values.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyedAssociativeReadout {
    pub options: AssociativeReadout,
    pub addresses: KeyedRecallAddresses,
}

impl KeyedRecallAddresses {
    pub(crate) fn validate(&self, vocabulary: usize) -> TokenResult<()> {
        if self.roles.len() != vocabulary {
            return Err("keyed recall requires one role per vocabulary token".into());
        }
        if self.roles.iter().any(|role| match role {
            KeyedRole::Hold => false,
            KeyedRole::Write(index) | KeyedRole::Read(index) => *index >= self.capacity.get(),
        }) {
            return Err("keyed recall address exceeds capacity".into());
        }
        Ok(())
    }

    pub(crate) fn input(&self, token: usize, features: &[f32]) -> ProjectedAssociation {
        let (write, query) = match self.roles[token] {
            KeyedRole::Hold => (None, None),
            KeyedRole::Write(key) => (Some(key), None),
            KeyedRole::Read(key) => (None, Some(key)),
        };
        coordinate_association(self.capacity, write, query, features)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::framework::mechanism::{
        AssociativeWriteRule, ExecutionMode, GatedAssociativeMemory, LinearAssociativeMemory,
        Mechanism, RecurrentTape,
    };

    #[test]
    fn replacing_an_address_changes_only_its_column_and_backpropagates() -> TokenResult<()> {
        use KeyedRole::*;
        let capacity = NonZeroUsize::new(2).unwrap();
        let addresses = KeyedRecallAddresses {
            capacity,
            roles: vec![Write(0), Write(1), Hold, Read(0), Read(1)],
        };
        addresses.validate(5)?;
        assert!(addresses.validate(4).is_err());
        assert!(
            KeyedRecallAddresses {
                capacity: NonZeroUsize::MIN,
                ..addresses.clone()
            }
            .validate(5)
            .is_err()
        );
        let engine = GatedAssociativeMemory(
            LinearAssociativeMemory::new(capacity, NonZeroUsize::MIN, 1.0)?
                .with_write_rule(AssociativeWriteRule::Delta),
        );
        let sequence = [
            (0, 4.0),
            (1, 8.0),
            (2, 91.0),
            (0, 10.0),
            (4, 92.0),
            (3, 93.0),
        ];
        let encode = |sequence: [(usize, f32); 6]| {
            sequence.map(|(token, value)| addresses.input(token, &[value]))
        };
        let inputs = encode(sequence);
        let tape = RecurrentTape::record(
            &engine,
            &inputs,
            engine.initial_state()?,
            ExecutionMode::Research,
            inputs.len(),
        )?;
        assert_eq!(
            tape.outputs(),
            &[
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![4.0],
                vec![6.0]
            ]
        );
        let gradients = tape.backward(
            &[
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![4.0],
                vec![8.0],
            ],
            &[0.0, 0.0],
        )?;
        assert_eq!(
            gradients[0].association.write.as_ref().unwrap().value,
            [2.0]
        );
        assert_eq!(
            gradients[1].association.write.as_ref().unwrap().value,
            [2.0]
        );
        assert_eq!(
            gradients[3].association.write.as_ref().unwrap().value,
            [4.0]
        );
        let objective = |inputs: [ProjectedAssociation; 6]| -> TokenResult<f32> {
            let tape = RecurrentTape::record(
                &engine,
                &inputs,
                engine.initial_state()?,
                ExecutionMode::Research,
                inputs.len(),
            )?;
            Ok(4.0 * tape.outputs()[4][0] + 8.0 * tape.outputs()[5][0])
        };
        let epsilon = 0.125;
        for index in [0, 1, 3] {
            let mut plus = sequence;
            let mut minus = sequence;
            plus[index].1 += epsilon;
            minus[index].1 -= epsilon;
            let numeric = (objective(encode(plus))? - objective(encode(minus))?) / (2.0 * epsilon);
            assert_eq!(
                numeric,
                gradients[index].association.write.as_ref().unwrap().value[0]
            );
        }
        Ok(())
    }
}
