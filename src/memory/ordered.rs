use super::{AssociativeReadout, ProjectedAssociation};
use crate::TokenResult;
use nerva::framework::mechanism::{
    AssociativeInput, GatedAssociativeInput, KeyValueRow, Mechanism, OrderedAddressEvent,
    OrderedAddressState, OrderedAddresses,
};

/// A causal readout whose stored features have discrete, bounded addresses.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderedAssociativeReadout {
    pub options: AssociativeReadout,
    pub addresses: OrderedRecallAddresses,
}

/// The marker issues the initial query and closes the write phase. The next
/// tokens advance recall, regardless of which tokens the model generates.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderedRecallAddresses {
    pub order: OrderedAddresses,
    pub marker: usize,
    pub write_mask: Vec<bool>,
}

impl OrderedRecallAddresses {
    pub(crate) fn validate(&self, vocabulary: usize) -> TokenResult<()> {
        if self.marker >= vocabulary || self.write_mask.len() != vocabulary {
            return Err(
                "ordered recall requires a vocabulary marker and one write flag per token".into(),
            );
        }
        Ok(())
    }

    pub(crate) fn input(
        &self,
        token: usize,
        features: &[f32],
        cursor: &OrderedAddressState,
    ) -> (ProjectedAssociation, OrderedAddressState) {
        let event = if cursor.is_recalling() {
            OrderedAddressEvent::Recall
        } else if token == self.marker {
            OrderedAddressEvent::BeginRecall
        } else if self.write_mask[token] {
            OrderedAddressEvent::Store
        } else {
            OrderedAddressEvent::Hold
        };
        let (address, next) = self.order.transition(&event, cursor).unwrap();
        let basis = |index: Option<usize>| {
            let mut row = vec![0.0; self.order.capacity.get()];
            if let Some(index) = index {
                row[index] = 1.0;
            }
            row
        };
        let input = GatedAssociativeInput {
            association: AssociativeInput {
                query: basis(address.query),
                write: address.write.map(|index| KeyValueRow {
                    key: basis(Some(index)),
                    value: features.to_vec(),
                }),
            },
            strength: None,
        };
        (
            ProjectedAssociation {
                input,
                norm: 0.0,
                query_norm: None,
            },
            next,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::framework::mechanism::{
        AssociativeWriteRule, ExecutionMode, GatedAssociativeMemory, LinearAssociativeMemory,
        OrderedReadOrder, RecurrentTape,
    };
    use std::num::NonZeroUsize;

    #[test]
    fn marker_recalls_distinct_slots_and_gradients_reach_the_original_writes() -> TokenResult<()> {
        let capacity = NonZeroUsize::new(2).unwrap();
        let addresses = OrderedRecallAddresses {
            order: OrderedAddresses {
                capacity,
                read_order: OrderedReadOrder::InOrder,
            },
            marker: 4,
            write_mask: vec![true, true, true, false, false],
        };
        let engine = GatedAssociativeMemory(
            LinearAssociativeMemory::new(capacity, NonZeroUsize::MIN, 1.0)?
                .with_write_rule(AssociativeWriteRule::Delta),
        );
        let mut cursor = OrderedAddressState::default();
        let mut inputs = Vec::new();
        for (token, value) in [
            (0, 6.0),
            (1, -8.0),
            (3, 100.0),
            (4, 101.0),
            (4, 102.0),
            (0, 103.0),
        ] {
            let (input, next) = addresses.input(token, &[value], &cursor);
            inputs.push(input);
            cursor = next;
        }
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
                vec![3.0],
                vec![-4.0],
                vec![0.0]
            ]
        );
        let grads = tape.backward(
            &[
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![2.0],
                vec![6.0],
                vec![0.0],
            ],
            &[0.0, 0.0],
        )?;
        assert_eq!(grads[0].association.write.as_ref().unwrap().value, [1.0]);
        assert_eq!(grads[1].association.write.as_ref().unwrap().value, [3.0]);
        assert!(
            grads[2..]
                .iter()
                .all(|grad| grad.association.write.is_none())
        );
        Ok(())
    }
}
