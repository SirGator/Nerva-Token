//! Same local rule and observation windows as the small sentence experiments.
//! No book identifiers, textual labels or statistics enter the rule.
use super::*;
use nerva::runtime::iterative::RoutingConfig;
#[path = "cross.rs"]
pub(crate) mod cross;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) const TEST: [u32; 4] = [135, 205, 2376, 2680];
pub(crate) const BATCH: usize = 16;
pub(crate) const WINDOWS: usize = 80;
const FIRST_NEW: u64 = 32001;
const CORE: usize = 256;
const V: usize = 135;
pub(crate) type Base = (Network, Vec<NeuronId>, Vec<NeuronId>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Study {
    Fixed,
    Local,
    Structure,
    Random,
    RandomReset,
    Cross(cross::Plan),
}

impl Study {
    pub(crate) fn parse(args: &[String]) -> TokenResult<(Option<Self>, &[String])> {
        if let [flag, name, args @ ..] = args
            && flag == "--cross"
        {
            return Ok((Some(Self::Cross(cross::Plan::parse(name)?)), args));
        }
        if let [flag, name, args @ ..] = args
            && flag == "--paired"
        {
            return Ok((
                Some(match name.as_str() {
                    "fixed" => Self::Fixed,
                    "local" => Self::Local,
                    "structure" => Self::Structure,
                    "random" => Self::Random,
                    "random-reset" => Self::RandomReset,
                    _ => return Err("unrecognized growth comparison".into()),
                }),
                args,
            ));
        }
        Ok((None, args))
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Local => "local",
            Self::Structure => "structure",
            Self::Random => "random",
            Self::RandomReset => "random-reset",
            Self::Cross(arm) => arm.name(),
        }
    }

    fn randomized(self) -> bool {
        matches!(self, Self::Random | Self::RandomReset)
    }

    fn reset(self) -> bool {
        matches!(self, Self::Structure | Self::RandomReset)
    }

    /// The matched random arm runs a separate sign template, on the same
    /// observations, whose cost is included in wall time. Neither model sees
    /// the other's learned weights or absolute activities.
    pub(crate) fn grow(
        self,
        seed: u64,
        base: Base,
        train: &[Vec<usize>],
        order: &[usize],
        audit: &Path,
        routing: RoutingConfig,
    ) -> TokenResult<NeuralTokenModel> {
        if matches!(self, Self::Fixed | Self::Cross(_))
            || base.0.synapse_count() != 32000
            || base.1.len() != V
            || order.len() < BATCH * WINDOWS
        {
            return Err("wrong local book graph or amount of data".into());
        }
        let rows = |index: usize| -> TokenResult<Vec<Vec<usize>>> {
            order[index * BATCH..(index + 1) * BATCH]
                .iter()
                .map(|&i| {
                    train
                        .get(i)
                        .filter(|r| r.len() == 23 && r.iter().all(|&id| id < V))
                        .cloned()
                        .ok_or_else(|| "invalid local book block".into())
                })
                .collect()
        };
        let mut template = if self.randomized() {
            Some(start(seed, base.clone(), rows(0)?, routing)?)
        } else {
            None
        };
        let mut net = start(seed, base, rows(0)?, routing)?;
        let mut births = vec![Vec::new(); V];
        for window in 0..WINDOWS {
            net.rows = rows(window)?;
            let signs = if let Some(reference) = &mut template {
                reference.rows.clone_from(&net.rows);
                let signs = reference.epoch(0, None)?;
                if signs != net.epoch(0, Some(&signs))? {
                    return Err("unmatched formation schedule".into());
                }
                signs
            } else {
                net.epoch(0, None)?
            };
            for (record, sign) in births.iter_mut().zip(signs) {
                if sign.is_some() {
                    record.push(window + 1);
                }
            }
        }
        let mut file = BufWriter::new(std::fs::File::create_new(audit)?);
        writeln!(file, "receiver\toffset\tcontacts")?;
        for (j, moments) in births.into_iter().enumerate() {
            write!(file, "{}\t{}\t", j + V, net.offsets[j])?;
            for (i, t) in moments.into_iter().enumerate() {
                let id = SynapseId(FIRST_NEW + (j * WINDOWS + i) as u64);
                let syn = net.graph.synapse(id).ok_or("missing recruited contact")?;
                let sign = match net.graph.neuron(syn.pre()).unwrap().polarity() {
                    Polarity::Excitatory => "E",
                    Polarity::Inhibitory => "I",
                };
                if i > 0 {
                    write!(file, ",")?;
                }
                write!(
                    file,
                    "{t}:{}:{sign}:{}",
                    syn.pre().get(),
                    syn.weight().get()
                )?;
            }
            writeln!(file)?;
        }
        file.flush()?;
        handoff(net, self.reset())
    }
}

fn start(
    seed: u64,
    base: Base,
    rows: Vec<Vec<usize>>,
    routing: RoutingConfig,
) -> TokenResult<Development> {
    let cfg = Config {
        seed,
        gain: 1,
        rate: 0.003,
        shift: 0,
    };
    let mut net = Development::from_graph(cfg, rows, CORE, base, FIRST_NEW, WINDOWS)?;
    if net.graph.synapse_count() != 21200 {
        return Err("unexpected number of preserved synapses".into());
    }
    net.ticks = 4;
    net.use_release = true;
    net.routing = routing;
    net.temperature = 0.02;
    net.scale = Some(0.5);
    Ok(net)
}

fn handoff(mut net: Development, reset: bool) -> TokenResult<NeuralTokenModel> {
    if reset {
        for syn in net
            .graph
            .synapses_mut()
            .filter(|s| s.id().get() >= FIRST_NEW)
        {
            syn.set_weight(Weight::ZERO)?;
        }
        net.offsets.fill(0.);
    }
    net.build(net.graph.clone(), 0.008)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density::Density;

    #[test]
    fn regional_growth_and_reset_preserve_ports_and_template_signs() -> TokenResult<()> {
        let seed = 105;
        let base = Density::new(526, 2)?.build(seed)?;
        let rows = vec![vec![1, 32, 115, 130, 0], vec![129, 2, 63, 18, 3]];
        let mut local = start(
            seed,
            base.clone(),
            rows.clone(),
            RoutingConfig::soft(0., 0.5),
        )?;
        let mut random = start(seed, base.clone(), rows, RoutingConfig::soft(0., 0.5))?;
        for _ in 0..2 {
            let signs = local.epoch(0, None)?;
            assert_eq!(signs, random.epoch(0, Some(&signs))?);
        }
        assert_eq!((&local.input, &local.output), (&base.1, &base.2));
        let before = local.graph.synapse_count();
        assert!(before > 21200 && before <= 21200 + 2 * V);
        let warm = local.build(local.graph.clone(), 0.008)?;
        let cold = handoff(local, true)?;
        assert_eq!(warm.ticks_per_token(), 4);
        assert_eq!(cold.temperature(), 0.02);
        let w = warm.execution();
        let c = cold.execution();
        assert!(w.continuous_bias_offsets().values().any(|&v| v != 0.));
        assert!(c.continuous_bias_offsets().values().all(|&v| v == 0.));
        assert_eq!(c.network().synapse_count(), before);
        for edge in c.network().synapses() {
            let origin = w.network().synapse(edge.id()).unwrap();
            assert_eq!((origin.pre(), origin.post()), (edge.pre(), edge.post()));
            if edge.id().get() >= FIRST_NEW {
                assert_eq!(edge.weight(), Weight::ZERO);
                let other = random.graph.synapse(edge.id()).unwrap();
                assert_eq!(edge.post(), other.post());
                assert_eq!(
                    c.network().neuron(edge.pre()).unwrap().polarity(),
                    random.graph.neuron(other.pre()).unwrap().polarity()
                );
            } else {
                assert_eq!(edge, base.0.synapse(edge.id()).unwrap());
            }
        }
        Ok(())
    }

    #[test]
    fn formation_observes_only_released_positive_activity_when_thresholded() -> TokenResult<()> {
        let seed = 105;
        let base = Density::new(526, 2)?.build(seed)?;
        let rows = vec![vec![1, 32, 115, 130, 0], vec![129, 2, 63, 18, 3]];
        let signed = start(
            seed,
            base.clone(),
            rows.clone(),
            RoutingConfig::soft(0., 0.5),
        )?;
        let cutoff = RoutingConfig::sparse(0., 0.5, 0.5_f32.next_up());
        let positive = start(seed, base, rows, cutoff)?;
        let old = signed.capture()?;
        let new = positive.capture()?;
        assert!(old.x[2 * V..].iter().flatten().any(|&v| v < 0.));
        assert!(new.x[2 * V..].iter().flatten().any(|&v| v > 0.));
        assert!(new.x.iter().flatten().all(|&v| v.is_finite() && v >= 0.));
        assert_eq!(positive.routing, cutoff);
        Ok(())
    }

    #[test]
    fn reject_port_swap_and_occupied_identifiers() -> TokenResult<()> {
        let mut base = Density::new(526, 2)?.build(17)?;
        let cfg = Config {
            seed: 17,
            gain: 1,
            rate: 0.003,
            shift: 0,
        };
        assert!(
            Development::from_graph(cfg, vec![vec![1, 2]], CORE, base.clone(), 32000, 80).is_err()
        );
        base.1.swap(0, 1);
        assert!(start(17, base, vec![vec![1, 2]], RoutingConfig::soft(0., 0.5)).is_err());
        Ok(())
    }
}
