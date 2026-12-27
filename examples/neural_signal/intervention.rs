//! Counterfactual token perturbation and matched projection knockouts at rest.
use super::{
    LEN, NeuralTokenConfig, NeuralTokenModel, TokenResult, VOCAB, density::Density, prose, trace,
};
use nerva::primitives::Weight;
use std::path::Path;

const WIDTH: usize = 16;
const CHANGE: usize = 10;
const STEPS: usize = 4;
pub const HEADER: &str = "seed\tcells\tk\tarm\tdisabled\tposition\tregion\tobservations\tmean_abs\tsaturation\tchange_rms\tcentered_logit_rms";

#[derive(Clone, Copy, Default)]
struct Response {
    count: usize,
    near_limit: usize,
    total: f64,
    energy: f64,
    centered: f64,
}

impl Response {
    fn include(&mut self, baseline: &[f32], other: &[f32]) {
        assert_eq!(baseline.len(), other.len());
        let delta = || {
            baseline
                .iter()
                .zip(other)
                .map(|(&a, &b)| f64::from(a) - f64::from(b))
        };
        let center = delta().sum::<f64>() / baseline.len() as f64;
        for (&value, d) in baseline.iter().zip(delta()) {
            self.count += 1;
            self.near_limit += usize::from(value.abs() >= 0.95);
            self.total += f64::from(value.abs());
            self.energy += d * d;
            self.centered += (d - center).powi(2);
        }
    }

    fn columns(self, temp: Option<f32>) -> String {
        let n = self.count as f64;
        let change = (self.energy / n).sqrt();
        let centered = temp.map_or_else(
            || "NA".to_string(),
            |t| format!("{:.9e}", (self.centered / n).sqrt() / f64::from(t)),
        );
        format!(
            "{}\t{:.9e}\t{:.9e}\t{change:.9e}\t{centered}",
            self.count,
            self.total / n,
            self.near_limit as f64 / n
        )
    }
}

fn trajectory(model: &mut NeuralTokenModel, input: &[usize]) -> TokenResult<Vec<Vec<f32>>> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let mut stream = model.activity_stream(&[1.; STEPS], trace()?)?;
    let mut rows = Vec::new();
    for &token in &input[..LEN - 1] {
        for tick in 0..STEPS {
            stream.tick((tick == 0).then_some(token))?;
        }
        let state = stream.execution().outputs();
        if state.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite probe".into());
        }
        rows.push(state.to_vec());
    }
    Ok(rows)
}

pub fn probe(seed: u64, cells: usize, scale: usize, arm: &str, books: &Path) -> TokenResult<()> {
    let contrast = match arm {
        "intact" => (false, false),
        "no-feedback" => (true, false),
        "no-lateral" => (false, true),
        "both" => (true, true),
        _ => return Err("unknown intervention".into()),
    };
    let spec = Density::new(cells, scale)?;
    let (mut graph, input, output) = spec.build(seed)?;
    let mut disabled = 0;
    for syn in graph.synapses_mut() {
        let a = syn.pre().get() as usize;
        let b = syn.post().get() as usize;
        if b >= 2 * VOCAB
            && ((contrast.0 && (VOCAB..2 * VOCAB).contains(&a)) || (contrast.1 && a >= 2 * VOCAB))
        {
            syn.set_enabled(false);
            disabled += 1;
        }
        syn.set_weight(Weight::new(syn.weight().get() * spec.gain())?)?;
    }
    assert_eq!(
        disabled,
        scale * (2160 * usize::from(contrast.0) + 3040 * usize::from(contrast.1))
    );
    let config = NeuralTokenConfig {
        temperature: 0.02,
        learning_rate: 0.008,
        seed,
        ..Default::default()
    };
    let mut model = NeuralTokenModel::from_network(graph, input, output, config)?;
    model.enable_trainable_cell_biases()?;
    let corpus = prose::with_counts(books, 2048, 256, 0)?;
    let prompts = &corpus.validation[..WIDTH];
    let mut core = [Response::default(); LEN - 1];
    let mut outputs = core;
    for (i, prompt) in prompts.iter().enumerate() {
        let mut other = prompt.clone();
        other[CHANGE] = (1..WIDTH)
            .map(|j| prompts[(i + j) % WIDTH][CHANGE])
            .find(|&x| x != prompt[CHANGE])
            .ok_or("no distinct cue")?;
        let a = trajectory(&mut model, prompt)?;
        let b = trajectory(&mut model, &other)?;
        assert_eq!(a[..CHANGE], b[..CHANGE]);
        for (t, (u, v)) in a.iter().zip(&b).enumerate() {
            core[t].include(&u[2 * VOCAB..], &v[2 * VOCAB..]);
            outputs[t].include(&u[VOCAB..2 * VOCAB], &v[VOCAB..2 * VOCAB]);
        }
    }
    println!("{HEADER}");
    for i in [0, 3, 7, 9, 10, 11, 12, 15, 21] {
        for (name, row) in [
            ("core", core[i].columns(None)),
            ("output", outputs[i].columns(Some(model.temperature()))),
        ] {
            println!(
                "{seed}\t{cells}\t{scale}\t{arm}\t{disabled}\t{}\t{name}\t{row}",
                i + 1
            );
        }
    }
    Ok(())
}

#[test]
fn remove_only_the_shared_component_of_a_logit_shift() {
    let mut r = Response::default();
    r.include(&[-1., 0.], &[-0.5, 0.5]);
    assert_eq!(r.centered, 0.);
    assert_eq!(r.near_limit, 1);
    assert_eq!(r.energy, 0.5);
    r.include(&[0., 0.], &[0.5, -0.5]);
    assert_eq!(r.centered, 0.5);
    assert_eq!(r.energy, 1.);
}
