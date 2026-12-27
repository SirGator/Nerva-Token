//! Fixed graph controls for the optimizer of intrinsic cell coefficients.
use super::{NeuralTokenModel, TokenResult};
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Cells {
    bias: Option<f32>,
    // None leaves the shared coefficient active. Some(None) means local SGD.
    memory: Option<Option<f32>>,
}

fn rate(name: &str) -> TokenResult<Option<f32>> {
    Ok(match name {
        "sgd" => None,
        "slow" => Some(0.1),
        "adam" => Some(1.0),
        _ => return Err("expected sgd, slow or adam for a local cell parameter".into()),
    })
}

fn label(value: Option<f32>) -> &'static str {
    match value {
        None => "sgd",
        Some(0.1) => "slow",
        Some(_) => "adam",
    }
}

impl Cells {
    pub(super) fn parse(args: &[String]) -> TokenResult<(Option<Self>, &[String])> {
        if let [flag, bias, memory, rest @ ..] = args
            && flag == "--cells"
        {
            let memory = match memory.as_str() {
                "shared" => None,
                local => Some(rate(local)?),
            };
            return Ok((
                Some(Self {
                    bias: rate(bias)?,
                    memory,
                }),
                rest,
            ));
        }
        Ok((None, args))
    }

    pub(super) fn apply(self, model: &mut NeuralTokenModel) -> TokenResult<()> {
        if self.memory.is_some() {
            model.set_trainable_cell_memory(|_| 0.3)?;
        }
        let memory = self.memory.flatten();
        if self.bias.is_some() || memory.is_some() {
            model.use_cell_adam(self.bias, memory)?;
        }
        Ok(())
    }

    pub(super) fn header() -> String {
        let mut out = "\tbias_rule\tmemory_rule\tmoments\tmoment_bytes".to_string();
        for group in ["input", "core", "output"] {
            write!(
                out,
                "\t{group}_bias_rms\t{group}_memory_mean\t{group}_memory_rms"
            )
            .unwrap();
        }
        out
    }

    pub(super) fn describe(self, model: &NeuralTokenModel) -> String {
        let (n, bytes) = model.cell_optimizer_storage();
        let mut s = format!(
            "\t{}\t{}\t{n}\t{bytes}",
            label(self.bias),
            self.memory.map_or("shared", label)
        );
        let graph = model.execution();
        let p = graph.continuous_params().unwrap();
        let (b, m) = (
            graph.continuous_bias_offsets(),
            graph.continuous_memory_offsets(),
        );
        let ports = model.input_ids().len();
        let ids = graph.neuron_ids();
        assert_eq!(&ids[..ports], model.input_ids());
        assert_eq!(&ids[ports..2 * ports], model.output_ids());
        for rows in [&ids[..ports], &ids[2 * ports..], &ids[ports..2 * ports]] {
            let (mut sq_bias, mut total, mut sq_memory) = (0., 0., 0.);
            let size = rows.len() as f64;
            for id in rows {
                sq_bias += f64::from(p.bias + b[id]).powi(2);
                let current = p.memory + m.get(id).copied().unwrap_or(0.);
                total += f64::from(current);
                sq_memory += f64::from(current - 0.3).powi(2);
            }
            write!(
                s,
                "\t{:.10}\t{:.10}\t{:.10}",
                (sq_bias / size).sqrt(),
                total / size,
                (sq_memory / size).sqrt()
            )
            .unwrap();
        }
        s
    }
}

#[test]
fn profiles_have_identical_starting_values_and_only_differ_in_the_update() -> TokenResult<()> {
    use super::{NeuralTokenConfig, trace};
    let mut baseline = None;
    for bias in ["sgd", "slow", "adam"] {
        for memory in ["shared", "sgd", "slow", "adam"] {
            let args = ["--cells", bias, memory, "end"].map(String::from);
            let (profile, rest) = Cells::parse(&args)?;
            assert_eq!(rest, ["end"]);
            let profile = profile.unwrap();
            let mut model = NeuralTokenModel::from_size(64, 8, 7, NeuralTokenConfig::default())?;
            model.enable_trainable_cell_biases()?;
            profile.apply(&mut model)?;
            let info = profile.describe(&model);
            assert_eq!(
                info.split('\t').count(),
                Cells::header().split('\t').count()
            );
            let seq = [vec![2, 3, 7, 6, 0], vec![3, 4, 0, 1, 1]];
            let before = model.evaluate_activity_language(trace()?, &seq)?;
            assert_eq!(baseline.get_or_insert(before.clone()), &before);
            model.train_activity_language(trace()?, &seq)?;
            let count = usize::from(bias != "sgd") + usize::from(matches!(memory, "slow" | "adam"));
            assert_eq!(model.cell_optimizer_storage().0, count * 64);
        }
    }
    assert!(Cells::parse(&["--cells", "invalid", "shared"].map(String::from)).is_err());
    Ok(())
}
