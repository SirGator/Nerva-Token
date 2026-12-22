use crate::{
    AddressedAssociativeReadout, AssociativeAddresses, AssociativeKeyProjection,
    AssociativeReadout, AssociativeWriteGate, AssociativeWriteRule, AttentionReadout,
    DeclarativeReadout, DiscardedMassBudget, GatedAssociativeReadout, MultiScaleReadout,
    TokenResult, WindowAttentionSelection,
};
use nerva::framework::mechanism::{AssociationProjectionShape, LinearAssociationProjection};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

#[derive(Serialize, Deserialize)]
pub(super) enum Operation {
    Backbone,
    MultiScale(Vec<f32>, f32),
    Associative(f32, f32, bool, bool, NonZeroUsize),
    Attention(NonZeroUsize, f32, Option<f64>, Selection),
    Cascade(usize),
    Parallel(f32),
    Conditional(f32),
    SoftGate(f32, f32),
    GatedAssociative(f32, f32, bool, bool, NonZeroUsize, AssociativeWriteGate),
    AddressedAssociative(f32, f32, bool, Addresses, Option<AssociativeWriteGate>),
}

#[derive(Serialize, Deserialize)]
pub(super) enum Addresses {
    BlockMean(NonZeroUsize),
    BlockAffine(NonZeroUsize),
    Linear(Projection, Option<Projection>),
}

#[derive(Serialize, Deserialize)]
pub(super) struct Projection(NonZeroUsize, NonZeroUsize, Vec<f32>);

impl From<&LinearAssociationProjection> for Projection {
    fn from(map: &LinearAssociationProjection) -> Self {
        let shape = map.shape();
        Self(shape.input, shape.output, map.coefficients().to_vec())
    }
}

impl Projection {
    fn decode(self) -> TokenResult<LinearAssociationProjection> {
        let Self(input, output, weights) = self;
        Ok(LinearAssociationProjection::new(
            AssociationProjectionShape { input, output },
            weights,
        )?)
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Selection {
    Dense,
    TopK(NonZeroUsize),
    Mass(f64),
}

const MAX_DEPTH: usize = 64;

pub(super) fn encode(context: &DeclarativeReadout) -> TokenResult<Vec<Operation>> {
    let mut pending = vec![(context, 1)];
    let mut operations = Vec::new();
    while let Some((context, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err("declarative context nesting exceeds 64 levels".into());
        }
        let next = depth + 1;
        operations.push(match context {
            DeclarativeReadout::Backbone => Operation::Backbone,
            DeclarativeReadout::MultiScale(options) => {
                Operation::MultiScale(options.retentions.clone(), options.mix)
            }
            DeclarativeReadout::Associative {
                options,
                key_projection,
            } => {
                let (affine, block) = match key_projection {
                    AssociativeKeyProjection::BlockMean(block) => (false, *block),
                    AssociativeKeyProjection::BlockAffine(block) => (true, *block),
                };
                Operation::Associative(
                    options.retention,
                    options.mix,
                    options.write_rule == AssociativeWriteRule::Delta,
                    affine,
                    block,
                )
            }
            DeclarativeReadout::GatedAssociative(readout) => {
                let (affine, block) = match readout.key_projection {
                    AssociativeKeyProjection::BlockMean(block) => (false, block),
                    AssociativeKeyProjection::BlockAffine(block) => (true, block),
                };
                Operation::GatedAssociative(
                    readout.options.retention,
                    readout.options.mix,
                    readout.options.write_rule == AssociativeWriteRule::Delta,
                    affine,
                    block,
                    readout.gate.clone(),
                )
            }
            DeclarativeReadout::AddressedAssociative(readout) => {
                let addresses = match &readout.addresses {
                    AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(block)) => {
                        Addresses::BlockMean(*block)
                    }
                    AssociativeAddresses::Block(AssociativeKeyProjection::BlockAffine(block)) => {
                        Addresses::BlockAffine(*block)
                    }
                    AssociativeAddresses::Linear { key, query } => {
                        Addresses::Linear(key.into(), query.as_ref().map(Projection::from))
                    }
                };
                Operation::AddressedAssociative(
                    readout.options.retention,
                    readout.options.mix,
                    readout.options.write_rule == AssociativeWriteRule::Delta,
                    addresses,
                    readout.gate.clone(),
                )
            }
            DeclarativeReadout::Attention { options, selection } => Operation::Attention(
                options.window,
                options.mix,
                options.rotary_base,
                match selection {
                    WindowAttentionSelection::Dense => Selection::Dense,
                    WindowAttentionSelection::TopK(keys) => Selection::TopK(*keys),
                    WindowAttentionSelection::Mass(budget) => {
                        Selection::Mass(budget.max_discarded())
                    }
                },
            ),
            DeclarativeReadout::Cascade(stages) => {
                pending.extend(stages.iter().rev().map(|stage| (stage, next)));
                Operation::Cascade(stages.len())
            }
            DeclarativeReadout::Parallel {
                left,
                right,
                right_weight,
            } => {
                pending.extend([(right.as_ref(), next), (left.as_ref(), next)]);
                Operation::Parallel(*right_weight)
            }
            DeclarativeReadout::Conditional {
                min_rms,
                when_high,
                when_low,
            } => {
                pending.extend([(when_low.as_ref(), next), (when_high.as_ref(), next)]);
                Operation::Conditional(*min_rms)
            }
            DeclarativeReadout::SoftGate {
                rms_center,
                rms_width,
                when_high,
                when_low,
            } => {
                pending.extend([(when_low.as_ref(), next), (when_high.as_ref(), next)]);
                Operation::SoftGate(*rms_center, *rms_width)
            }
        });
    }
    Ok(operations)
}

pub(super) fn decode(operations: Vec<Operation>) -> TokenResult<DeclarativeReadout> {
    let mut operations = operations.into_iter();
    let result = read_node(&mut operations, 1)?;
    if operations.len() != 0 {
        return Err("unexpected operations after declarative context root".into());
    }
    Ok(result)
}

fn read_node(
    operations: &mut std::vec::IntoIter<Operation>,
    depth: usize,
) -> TokenResult<DeclarativeReadout> {
    use DeclarativeReadout as Readout;
    if depth > MAX_DEPTH {
        return Err("declarative context nesting exceeds 64 levels".into());
    }
    let next = depth + 1;
    Ok(
        match operations
            .next()
            .ok_or("truncated declarative context tree")?
        {
            Operation::Backbone => Readout::Backbone,
            Operation::MultiScale(retentions, mix) => {
                Readout::MultiScale(MultiScaleReadout { retentions, mix })
            }
            Operation::Associative(retention, mix, delta, affine, block) => Readout::Associative {
                options: AssociativeReadout {
                    retention,
                    mix,
                    write_rule: if delta {
                        AssociativeWriteRule::Delta
                    } else {
                        AssociativeWriteRule::Additive
                    },
                },
                key_projection: if affine {
                    AssociativeKeyProjection::BlockAffine(block)
                } else {
                    AssociativeKeyProjection::BlockMean(block)
                },
            },
            Operation::Attention(window, mix, rotary_base, selection) => Readout::Attention {
                options: AttentionReadout {
                    window,
                    mix,
                    rotary_base,
                },
                selection: match selection {
                    Selection::Dense => WindowAttentionSelection::Dense,
                    Selection::TopK(keys) => WindowAttentionSelection::TopK(keys),
                    Selection::Mass(value) => WindowAttentionSelection::Mass(
                        DiscardedMassBudget::new(value)
                            .ok_or("invalid declarative attention mass budget")?,
                    ),
                },
            },
            Operation::Cascade(count) => {
                if count > operations.len() {
                    return Err("truncated declarative cascade".into());
                }
                Readout::Cascade(
                    (0..count)
                        .map(|_| read_node(operations, next))
                        .collect::<TokenResult<_>>()?,
                )
            }
            Operation::Parallel(right_weight) => Readout::Parallel {
                left: Box::new(read_node(operations, next)?),
                right: Box::new(read_node(operations, next)?),
                right_weight,
            },
            Operation::Conditional(min_rms) => Readout::Conditional {
                min_rms,
                when_high: Box::new(read_node(operations, next)?),
                when_low: Box::new(read_node(operations, next)?),
            },
            Operation::SoftGate(rms_center, rms_width) => Readout::SoftGate {
                rms_center,
                rms_width,
                when_high: Box::new(read_node(operations, next)?),
                when_low: Box::new(read_node(operations, next)?),
            },
            Operation::GatedAssociative(retention, mix, delta, affine, block, gate) => {
                Readout::GatedAssociative(GatedAssociativeReadout {
                    options: AssociativeReadout {
                        retention,
                        mix,
                        write_rule: if delta {
                            AssociativeWriteRule::Delta
                        } else {
                            AssociativeWriteRule::Additive
                        },
                    },
                    key_projection: if affine {
                        AssociativeKeyProjection::BlockAffine(block)
                    } else {
                        AssociativeKeyProjection::BlockMean(block)
                    },
                    gate,
                })
            }
            Operation::AddressedAssociative(retention, mix, delta, addresses, gate) => {
                let addresses = match addresses {
                    Addresses::BlockMean(block) => {
                        AssociativeAddresses::Block(AssociativeKeyProjection::BlockMean(block))
                    }
                    Addresses::BlockAffine(block) => {
                        AssociativeAddresses::Block(AssociativeKeyProjection::BlockAffine(block))
                    }
                    Addresses::Linear(key, query) => AssociativeAddresses::Linear {
                        key: key.decode()?,
                        query: query.map(Projection::decode).transpose()?,
                    },
                };
                Readout::AddressedAssociative(AddressedAssociativeReadout {
                    options: AssociativeReadout {
                        retention,
                        mix,
                        write_rule: if delta {
                            AssociativeWriteRule::Delta
                        } else {
                            AssociativeWriteRule::Additive
                        },
                    },
                    addresses,
                    gate,
                })
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_rejects_malformed_and_overdeep_trees() {
        assert!(decode(vec![Operation::Cascade(usize::MAX)]).is_err());
        assert!(decode(vec![Operation::Backbone, Operation::Backbone]).is_err());
        let mut deep: Vec<_> = (0..MAX_DEPTH).map(|_| Operation::Cascade(1)).collect();
        deep.push(Operation::Backbone);
        assert!(decode(deep).is_err());
        assert!(
            decode(vec![Operation::Attention(
                NonZeroUsize::MIN,
                0.5,
                None,
                Selection::Mass(f64::NAN),
            )])
            .is_err()
        );
    }
}
