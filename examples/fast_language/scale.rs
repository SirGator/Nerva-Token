//! Shared H99/H100 ring. Preserve H99’s excitatory prefix of 128 cells.
use nerva::core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId};
use nerva::math::Position3D;
use nerva::primitives::Weight;
use nerva_token::{TokenConfig, TokenResult};

pub fn network(neurons: usize, degree: usize, config: &TokenConfig) -> TokenResult<Network> {
    let mut net = Network::new();
    for i in 0..neurons {
        let polarity = if i >= 128 && i % 4 == 2 {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            NeuronId(i as u64),
            Position3D::new((i % 1024) as f32, (i / 1024) as f32, 0.),
            polarity,
            None,
            config.cell,
            SimTime::ZERO,
        )?)?;
    }
    let weight = Weight::new(0.1)?;
    for source in 0..neurons {
        for offset in 1..=degree {
            net.add_synapse(Synapse::new(
                SynapseId((source * degree + offset) as u64),
                NeuronId(source as u64),
                NeuronId(((source + offset) % neurons) as u64),
                weight,
                1,
                true,
            )?)?;
        }
    }
    Ok(net)
}

pub fn peak_rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let count = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(count.parse()?)
}
