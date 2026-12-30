//! Acute intervention on a frozen graph. Both branches leave the trained
//! model and the external one-neuron stimulus unchanged.
use super::*;
use nerva::core::SynapseId;
use nerva_token::SplitMix64;

fn select(m: &NeuralTokenInference, which: &str) -> TokenResult<Vec<SynapseId>> {
    let groups = separation::port_groups(m)?;
    let edges = m.execution().edges();
    let mut feedback = Vec::new();
    let mut control = Vec::new();
    let seed = match which {
        "feedback" => None,
        _ => Some(
            which
                .strip_prefix("core:")
                .ok_or("expected feedback or core:SEED")?
                .parse::<u64>()?,
        ),
    };
    for (i, &id) in edges.synapse_ids().iter().enumerate() {
        if edges.enabled()[i]
            && edges.channels()[i].carries_amplitude()
            && groups[edges.sources()[i] as usize] == 1
        {
            match groups[edges.targets()[i] as usize] {
                0 => feedback.push(id),
                1 if seed.is_some() => control.push(id),
                _ => {}
            }
        }
    }
    if feedback.is_empty() {
        return Err("no enabled core to input contacts".into());
    }
    if let Some(seed) = seed {
        if control.len() < feedback.len() {
            return Err("too few enabled core contacts for a matched block".into());
        }
        // Independent of storage order and token identities.
        control.sort_unstable();
        let mut rng = SplitMix64::new(seed);
        for i in 0..feedback.len() {
            let j = i + (rng.next_u64() % (control.len() - i) as u64) as usize;
            control.swap(i, j);
        }
        control.truncate(feedback.len());
        Ok(control)
    } else {
        Ok(feedback)
    }
}

pub(super) fn branch(
    checkpoint: &NeuralTokenCheckpoint,
    which: &str,
) -> TokenResult<NeuralTokenInference> {
    let ids = select(&NeuralTokenInference::from_checkpoint(checkpoint)?, which)?;
    eprintln!("blocked {which} {}", ids.len());
    NeuralTokenInference::from_checkpoint_blocking(checkpoint, &ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::{NeuralTokenModel, RegionalContacts};
    use std::collections::BTreeSet;

    fn graph(n: usize) -> TokenResult<NeuralTokenCheckpoint> {
        let c = RegionalContacts {
            input_to_core: 64,
            core_to_core: 96,
            core_to_output: 64,
            output_to_core: 8,
        };
        let (g, mut x, mut y) =
            NeuralTokenModel::regional_graph_with_input_feedback(24, 4, c, 509, n)?;
        x.reverse();
        y.rotate_left(2);
        NeuralTokenModel::from_network(g, x, y, Default::default())?.inference_checkpoint()
    }

    fn inputs(m: &mut NeuralTokenInference) -> TokenResult<Vec<Vec<f32>>> {
        let roles = separation::port_groups(m)?;
        let mut lane = m.tick_stream(rule()?)?;
        lane.reset_sequence()?;
        let mut probes = Vec::new();
        for token in [Some(1), None, None, Some(2), None] {
            lane.tick(token)?;
            probes.push(
                lane.execution()
                    .outputs()
                    .iter()
                    .zip(&roles)
                    .filter_map(|(&x, &group)| (group == 0).then_some(x))
                    .collect(),
            );
        }
        Ok(probes)
    }

    #[test]
    fn block_uses_real_port_ids_and_feedback_arrives_after_two_synapses() -> TokenResult<()> {
        let cp = graph(4)?;
        let mut m = NeuralTokenInference::from_checkpoint(&cp)?;
        let a = select(&m, "feedback")?;
        let b = select(&m, "core:99")?;
        assert_eq!((a.len(), b.len()), (16, 16));
        assert_eq!(b, select(&m, "core:99")?);
        assert_ne!(b, select(&m, "core:100")?);
        assert_eq!(a.iter().chain(&b).collect::<BTreeSet<_>>().len(), 32);
        let mut removed = branch(&cp, "feedback")?;
        let mut control = branch(&cp, "core:99")?;
        for model in [&removed, &control] {
            assert_eq!(
                model
                    .execution()
                    .edges()
                    .enabled()
                    .iter()
                    .filter(|v| !**v)
                    .count(),
                16
            );
        }
        let base = inputs(&mut m)?;
        let cut = inputs(&mut removed)?;
        let sham = inputs(&mut control)?;
        assert_eq!(&base[..2], &cut[..2]);
        assert_ne!(base[2], cut[2]);
        assert_eq!(&base[..3], &sham[..3]);
        assert_eq!(
            base,
            inputs(&mut NeuralTokenInference::from_checkpoint(&cp)?)?
        );
        Ok(())
    }

    #[test]
    fn reject_empty_and_unmatched_interventions() -> TokenResult<()> {
        assert!(branch(&graph(0)?, "feedback").is_err());
        let cp = graph(16)?;
        for tag in ["core:2", "core", "inputs", "feedback:1"] {
            assert!(branch(&cp, tag).is_err());
        }
        Ok(())
    }
}
