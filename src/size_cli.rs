//! Report costs before allocating either kind of token graph.
use nerva_token::{BackboneCost, ModelSize, NeuralTokenSize, TokenResult};

const USAGE: &str = "size requires N L d K C V [max_parameters max_edge_visits_per_token] or size direct N V d [max_parameters max_edge_visits_per_token] [--cell-bias]";
const NO_FIT: &str = "no valid model size fits both budgets";

fn budgets(args: &[String]) -> TokenResult<Option<(u128, u128)>> {
    match args {
        [] => Ok(None),
        [parameters, visits] => Ok(Some((parameters.parse()?, visits.parse()?))),
        _ => Err(USAGE.into()),
    }
}

fn report(parameters: u128, cost: BackboneCost) {
    println!("parameters={parameters}");
    println!("synapses={}", cost.synapse_weights);
    println!("edge_visits_per_token={}", cost.edge_visits_per_token);
    println!("neuron_updates_per_token={}", cost.neuron_updates_per_token);
    println!("fp32_synapse_bytes={}", cost.fp32_weight_bytes);
    println!("fp16_synapse_bytes={}", cost.fp16_weight_bytes);
}

fn direct(args: &[String]) -> TokenResult<()> {
    let (args, cell_biases) = match args {
        [rest @ .., flag] if flag == "--cell-bias" => (rest, true),
        _ => (args, false),
    };
    let [neurons, vocabulary, degree, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let mut size = NeuralTokenSize {
        neurons: neurons.parse()?,
        vocabulary_size: vocabulary.parse()?,
        degree: degree.parse()?,
        cell_biases,
    };
    size.validate()?;
    let minimum = NeuralTokenSize::minimum_neurons(size.vocabulary_size, size.degree)
        .ok_or("invalid direct graph")?;
    if let Some((parameters, visits)) = budgets(rest)? {
        size = size.fit_neuron_budget(parameters, visits).ok_or(NO_FIT)?;
    }
    let capacity = NeuralTokenSize::maximum_vocabulary(size.neurons, size.degree)
        .ok_or("invalid direct graph")?;
    let parameters = size.parameter_count().ok_or("invalid direct graph")?;
    let cost = size.backbone_cost().ok_or("backbone costs overflowed")?;
    println!(
        "neurons={} vocabulary={} degree={} steps={} cell_biases={cell_biases}",
        size.neurons,
        size.vocabulary_size,
        size.degree,
        NeuralTokenSize::TICKS_PER_TOKEN
    );
    println!("minimum_neurons={minimum}");
    println!("maximum_vocabulary={capacity}");
    match size.cuda_stream_bytes() {
        Some(bytes) => println!("cuda_stream_bytes={bytes}"),
        None => println!("cuda_stream_bytes=unsupported"),
    }
    report(parameters, cost);
    Ok(())
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    if let [command, rest @ ..] = args
        && command == "direct"
    {
        return direct(rest);
    }
    let [
        neurons,
        layers,
        degree,
        steps,
        context,
        vocabulary,
        rest @ ..,
    ] = args
    else {
        return Err(USAGE.into());
    };
    let mut size = ModelSize {
        neurons: neurons.parse()?,
        layers: layers.parse()?,
        degree: degree.parse()?,
        steps: steps.parse()?,
        context_length: context.parse()?,
        vocabulary_size: vocabulary.parse()?,
    };
    if let Some((parameters, visits)) = budgets(rest)? {
        size = size.fit_neuron_budget(parameters, visits).ok_or(NO_FIT)?;
    }
    let parameters = size.parameter_count().ok_or("invalid model size")?;
    let cost = size.backbone_cost().ok_or("backbone costs overflowed")?;
    println!(
        "neurons={} layers={} degree={} steps={} context={} vocabulary={}",
        size.neurons,
        size.layers,
        size.degree,
        size.steps,
        size.context_length,
        size.vocabulary_size,
    );
    report(parameters, cost);
    Ok(())
}
