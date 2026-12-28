//! Shared free generation for word and BPE direct checkpoints.
use nerva_token::{
    ActivityTrace, NeuralTokenInference, NeuralTokenSession, SplitMix64, TokenResult,
};

pub enum Backend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(Box<nerva::compute::CudaCompute>),
}

impl Backend {
    pub fn from_args(args: &[String]) -> TokenResult<(Self, &[String])> {
        match args {
            [d, n, command, ..] if d == "--device" => {
                if !matches!(
                    command.as_str(),
                    "train"
                        | "generate"
                        | "--complete"
                        | "--stream-words"
                        | "--score-stories"
                        | "--draw-stories"
                ) {
                    return Err("--device requires direct training or generation".into());
                }
                #[cfg(feature = "cuda")]
                {
                    let device = nerva::compute::CudaCompute::new(n.parse()?)?;
                    let device = if command == "train" {
                        device.with_activity_index_reuse()
                    } else {
                        device
                    };
                    return Ok((Self::Cuda(Box::new(device)), &args[2..]));
                }
                #[cfg(not(feature = "cuda"))]
                return Err(format!("device {n} requires the cuda feature").into());
            }
            _ => Ok((Self::Cpu, args)),
        }
    }

    pub fn session<'a>(
        &'a self,
        model: &'a mut NeuralTokenInference,
        rule: ActivityTrace,
    ) -> TokenResult<NeuralTokenSession<'a>> {
        match self {
            Self::Cpu => model.session(rule),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => model.cuda_session(device, rule),
        }
    }
}

pub type Draw = (f32, f32, u64);

pub fn sampling(args: &[String]) -> TokenResult<Option<Draw>> {
    match args {
        [] => Ok(None),
        [t, p, seed] => Ok(Some((t.parse()?, p.parse()?, seed.parse()?))),
        _ => Err("expected optional TEMPERATURE TOP_P SEED".into()),
    }
}

pub fn generate(
    session: &mut NeuralTokenSession<'_>,
    prompt: &[usize],
    count: usize,
    draw: Option<Draw>,
    stop: Option<usize>,
) -> TokenResult<Vec<usize>> {
    session.reset_sequence()?;
    for &id in prompt {
        session.advance_token(id)?;
    }
    let mut rng = draw.map(|(temp, p, seed)| (temp, p, SplitMix64::new(seed)));
    let mut output = Vec::new();
    for _ in 0..count {
        let id = match &mut rng {
            Some((temp, p, rng)) => session.sample_next(*temp, *p, rng)?,
            None => session.greedy_next()?,
        };
        output.push(id);
        if Some(id) == stop {
            break;
        }
    }
    Ok(output)
}
