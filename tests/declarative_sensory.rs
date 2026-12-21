use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    core::{SimTime, continuous::ContinuousParams},
};
use nerva_token::{MultiScaleReadout, TokenConfig, TokenModel, TokenResult, greedy_with_memory};

#[test]
fn sensory_graph_supports_isolated_declarative_token_inference() -> TokenResult<()> {
    let mut sensory = NervousSystem::new(SystemConfig::default())?;
    sensory.spawn_region(RegionConfig::new(12))?;
    let ids: Vec<_> = sensory
        .network()
        .neurons()
        .map(|neuron| neuron.id())
        .collect();
    sensory.schedule_external_input(SimTime(10), ids[0], 30.0)?;
    sensory.run_until(SimTime(100))?;

    let sensory_graph = sensory.network().clone();
    assert!(sensory_graph.synapse_count() > 0);
    let mut model = TokenModel::from_network(
        6,
        TokenConfig {
            embedding_dim: 2,
            readout_width: 2,
            ..TokenConfig::default()
        },
        sensory_graph.clone(),
        ids[..2].to_vec(),
        ids[10..].to_vec(),
        ContinuousParams::default(),
        0.45,
    )?;

    let token_graph = model.execution().network().clone();
    let edges = |network: &nerva::core::Network| {
        network
            .synapses()
            .map(|edge| {
                (
                    edge.id(),
                    edge.pre(),
                    edge.post(),
                    edge.weight(),
                    edge.is_enabled(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        token_graph
            .neurons()
            .map(|neuron| neuron.id())
            .collect::<Vec<_>>(),
        ids
    );
    assert_eq!(edges(&token_graph), edges(&sensory_graph));

    let memory = MultiScaleReadout {
        retentions: vec![0.2, 0.8],
        mix: 0.6,
    };
    let prompt = [0, 3, 5, 2];
    let time = model.execution().state().time();
    let activity = model.execution().outputs().to_vec();
    let generated = model.greedy_declarative(&prompt, 8, Some(memory.clone()))?;
    model.greedy_declarative(&[4, 1], 3, Some(memory.clone()))?;
    assert_eq!(
        generated,
        model.greedy_declarative(&prompt, 8, Some(memory.clone()))?
    );
    assert_eq!(model.execution().state().time(), time);
    assert_eq!(model.execution().outputs(), activity);
    assert_eq!(model.execution().network(), &token_graph);
    assert_eq!(
        generated,
        greedy_with_memory(&mut model, &prompt, 8, memory)?
    );
    assert_eq!(sensory.network(), &sensory_graph);
    Ok(())
}
