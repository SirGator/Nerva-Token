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
    Associative(f32, f32, u8, bool, NonZeroUsize),
    Attention(NonZeroUsize, f32, Option<f64>, Selection),
    Cascade(usize),
    Parallel(f32),
    Conditional(f32),
    SoftGate(f32, f32),
    GatedAssociative(f32, f32, u8, bool, NonZeroUsize, AssociativeWriteGate),
    AddressedAssociative(f32, f32, u8, Addresses, Option<AssociativeWriteGate>),
    AssociativeReadBeforeWrite(f32, f32, u8, bool, NonZeroUsize),
    AddressedAssociativeReadBeforeWrite(f32, f32, u8, Addresses, Option<AssociativeWriteGate>),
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

// Postcard encoded the former bool as one byte, so tags 0 and 1 retain the old format.
fn encode_write_rule(rule: AssociativeWriteRule) -> u8 {
    match rule {
        AssociativeWriteRule::Additive => 0,
        AssociativeWriteRule::Delta => 1,
        AssociativeWriteRule::NormalizedDelta => 2,
    }
}

fn decode_write_rule(tag: u8) -> TokenResult<AssociativeWriteRule> {
    match tag {
        0 => Ok(AssociativeWriteRule::Additive),
        1 => Ok(AssociativeWriteRule::Delta),
        2 => Ok(AssociativeWriteRule::NormalizedDelta),
        _ => Err("unknown associative memory write rule".into()),
    }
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
                    encode_write_rule(options.write_rule),
                    affine,
                    block,
                )
            }
            DeclarativeReadout::AssociativeReadBeforeWrite { options, key_projection } => {
                let (affine, block) = match key_projection {
                    AssociativeKeyProjection::BlockMean(block) => (false, *block),
                    AssociativeKeyProjection::BlockAffine(block) => (true, *block),
                };
                Operation::AssociativeReadBeforeWrite(
                    options.retention, options.mix, encode_write_rule(options.write_rule), affine, block,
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
                    encode_write_rule(readout.options.write_rule),
                    affine,
                    block,
                    readout.gate.clone(),
                )
            }
            DeclarativeReadout::AddressedAssociative(readout)
            | DeclarativeReadout::AddressedAssociativeReadBeforeWrite(readout) => {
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
                let operation = if matches!(context, DeclarativeReadout::AddressedAssociativeReadBeforeWrite(_)) {
                    Operation::AddressedAssociativeReadBeforeWrite
                } else {
                    Operation::AddressedAssociative
                };
                operation(
                    readout.options.retention,
                    readout.options.mix,
                    encode_write_rule(readout.options.write_rule),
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
            Operation::AssociativeReadBeforeWrite(retention, mix, rule, affine, block) => {
                Readout::AssociativeReadBeforeWrite {
                    options: AssociativeReadout { retention, mix, write_rule: decode_write_rule(rule)? },
                    key_projection: if affine {
                        AssociativeKeyProjection::BlockAffine(block)
                    } else {
                        AssociativeKeyProjection::BlockMean(block)
                    },
                }
            }
            Operation::Associative(retention, mix, rule, affine, block) => Readout::Associative {
                options: AssociativeReadout {
                    retention,
                    mix,
                    write_rule: decode_write_rule(rule)?,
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
            Operation::GatedAssociative(retention, mix, rule, affine, block, gate) => {
                Readout::GatedAssociative(GatedAssociativeReadout {
                    options: AssociativeReadout {
                        retention,
                        mix,
                        write_rule: decode_write_rule(rule)?,
                    },
                    key_projection: if affine {
                        AssociativeKeyProjection::BlockAffine(block)
                    } else {
                        AssociativeKeyProjection::BlockMean(block)
                    },
                    gate,
                })
            }
            operation @ (Operation::AddressedAssociative(..)
            | Operation::AddressedAssociativeReadBeforeWrite(..)) => {
                let (retention, mix, rule, addresses, gate, before) = match operation {
                    Operation::AddressedAssociative(r, m, w, a, g) => (r, m, w, a, g, false),
                    Operation::AddressedAssociativeReadBeforeWrite(r, m, w, a, g) => (r, m, w, a, g, true),
                    _ => unreachable!(),
                };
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
                let readout = AddressedAssociativeReadout {
                    options: AssociativeReadout {
                        retention,
                        mix,
                        write_rule: decode_write_rule(rule)?,
                    },
                    addresses,
                    gate,
                };
                if before {
                    Readout::AddressedAssociativeReadBeforeWrite(readout)
                } else {
                    Readout::AddressedAssociative(readout)
                }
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

#[cfg(test)]
mod write_rule_tests {
    use super::*;

    #[test]
    fn write_rule_tags_preserve_legacy_bytes_and_round_trip_normalized_delta() -> TokenResult<()> {
        for (legacy, rule) in [
            (false, AssociativeWriteRule::Additive),
            (true, AssociativeWriteRule::Delta),
        ] {
            let bytes = postcard::to_stdvec(&legacy)?;
            assert_eq!(bytes, postcard::to_stdvec(&encode_write_rule(rule))?);
            assert_eq!(decode_write_rule(postcard::from_bytes(&bytes)?)?, rule);
        }
        let readout = DeclarativeReadout::Associative {
            options: AssociativeReadout {
                retention: 1.0,
                mix: 0.75,
                write_rule: AssociativeWriteRule::NormalizedDelta,
            },
            key_projection: AssociativeKeyProjection::BlockMean(NonZeroUsize::MIN),
        };
        let bytes = postcard::to_stdvec(&encode(&readout)?)?;
        let decoded = decode(postcard::from_bytes(&bytes)?)?;
        let DeclarativeReadout::Associative { options, .. } = decoded else {
            panic!("expected associative readout");
        };
        assert_eq!(options.write_rule, AssociativeWriteRule::NormalizedDelta);
        assert!(decode_write_rule(3).is_err());
        Ok(())
    }
}
