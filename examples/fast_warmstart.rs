//! H98. Common Fast training after fitting a native output projection.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;
#[path = "fast_language/pair_scores.rs"]
mod pair_scores;

use nerva_token::{
    ActivityTrace, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use pair_scores::VERB;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

const STORIES: usize = 256;
const WIDTH: usize = 250;
const BATCH: usize = 4;
const EPOCH: usize = STORIES / BATCH;
const INTERIM: [usize; 7] = [1, 4, 16, 64, 256, 512, 960];

#[derive(Clone, Copy)]
enum Arm {
    Random,
    Raw,
    All,
    AllSlow,
}

impl Arm {
    fn parse(name: &str) -> TokenResult<Self> {
        Ok(match name {
            "random" => Self::Random,
            "raw" => Self::Raw,
            "all" => Self::All,
            "all-slow" => Self::AllSlow,
            _ => return Err("unknown warm-start arm".into()),
        })
    }

    fn fit(self) -> Option<&'static str> {
        match self {
            Self::Random => None,
            Self::Raw => Some("raw"),
            Self::All | Self::AllSlow => Some("all"),
        }
    }

    fn rate(self) -> f32 {
        match self {
            Self::AllSlow => 0.1,
            _ => 1.,
        }
    }
}

fn load_head(path: &Path, vocabulary: usize) -> TokenResult<(Vec<f32>, Vec<f32>)> {
    let rows = std::fs::read_to_string(path)?;
    let mut weights = Vec::with_capacity(WIDTH * vocabulary);
    let mut bias = Vec::with_capacity(vocabulary);
    for row in rows.lines() {
        let row: Vec<f32> = row.split('\t').map(str::parse).collect::<Result<_, _>>()?;
        if row.len() != WIDTH + 1 {
            return Err("expected 250 fitted weights followed by bias per token".into());
        }
        weights.extend_from_slice(&row[..WIDTH]);
        bias.push(row[WIDTH]);
    }
    if bias.len() != vocabulary {
        return Err("wrong vocabulary size in fitted head".into());
    }
    Ok((weights, bias))
}

struct Rows {
    features: Vec<f32>,
    logits: Vec<f32>,
    labels: Vec<usize>,
}

fn validation_rows(
    model: &mut TokenModel,
    rule: ActivityTrace,
    stories: &[Vec<usize>],
) -> TokenResult<Rows> {
    let mut rows = Rows {
        features: Vec::new(),
        logits: Vec::new(),
        labels: Vec::new(),
    };
    model.evaluate_activity_language_observed(rule, stories, |_, target, step| {
        rows.features.extend_from_slice(&step.features);
        rows.logits.extend_from_slice(&step.logits);
        rows.labels.push(target);
    })?;
    Ok(rows)
}

fn native_nll(logits: &[f32], targets: &[usize], width: usize) -> f64 {
    logits
        .chunks_exact(width)
        .zip(targets)
        .map(|(row, &target)| {
            let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum = row.iter().map(|&v| (f64::from(v) - max).exp()).sum::<f64>();
            max - f64::from(row[target]) + sum.ln()
        })
        .sum::<f64>()
        / targets.len() as f64
}

fn first_update(
    pilot: &mut Pilot,
    batch: &[Vec<usize>],
    stories: &[Vec<usize>],
    fit: (Vec<f32>, Vec<f32>),
    fixed_input: bool,
) -> TokenResult<()> {
    let before = validation_rows(&mut pilot.model, pilot.rule, stories)?;
    if fixed_input {
        let drives = (0..pilot.model.vocab_size())
            .map(|token| pilot.model.token_drive(token))
            .collect::<TokenResult<Vec<_>>>()?;
        let report = pilot
            .model
            .train_activity_language_fixed_input(pilot.rule, batch)?;
        assert_eq!(report.tokens, BATCH * (corpus::LEN - 1));
        for (token, expected) in drives.iter().enumerate() {
            assert_eq!(&pilot.model.token_drive(token)?, expected);
        }
    } else {
        pilot.model.train_activity_language(pilot.rule, batch)?;
    }
    let after = validation_rows(&mut pilot.model, pilot.rule, stories)?;
    let frozen = pilot
        .model
        .project_fitted_head(&after.features, &fit.0, &fit.1)?;
    let rms = (before
        .features
        .iter()
        .zip(&after.features)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        / before.features.len() as f64)
        .sqrt();
    let vocab = fit.1.len();
    assert_eq!(before.labels, after.labels);
    let initial = native_nll(&before.logits, &before.labels, vocab);
    let changed_features = native_nll(&frozen, &after.labels, vocab);
    let joint = native_nll(&after.logits, &after.labels, vocab);
    println!("seed\tarm\tinitial_nll\tupdated_features_nll\tjoint_update_nll\tfeature_rms");
    println!(
        "{}\t{initial:.9}\t{changed_features:.9}\t{joint:.9}\t{rms:.9}",
        pilot.prefix,
    );
    Ok(())
}

struct Pilot {
    model: TokenModel,
    rule: ActivityTrace,
    verbs: Vec<usize>,
    prefix: String,
    fit_targets: usize,
    joint_targets: usize,
}

impl Pilot {
    fn score(
        &mut self,
        phase: &str,
        update: usize,
        stories: &[Vec<usize>],
        rule: ActivityTrace,
    ) -> TokenResult<()> {
        let start = Instant::now();
        let score = pair_scores::measure(&mut self.model, stories, rule, &self.verbs)?;
        let nonverb_nll = (f64::from(score.report.loss) * score.report.tokens as f64
            - score.verb_nll * stories.len() as f64)
            / (score.report.tokens - stories.len()) as f64;
        println!(
            "{}\t{phase}\t{update}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{nonverb_nll:.9}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9}",
            self.prefix,
            self.fit_targets,
            self.joint_targets,
            score.report.tokens,
            score.report.loss,
            score.verb_nll,
            score.verbs,
            score.restricted,
            score.paired,
            score.preferred,
            score.assigned,
            score.switched,
            start.elapsed().as_secs_f64(),
        );
        io::stdout().flush()?;
        Ok(())
    }

    fn train(&mut self, update: usize, batch: &[Vec<usize>]) -> TokenResult<()> {
        let start = Instant::now();
        let report = self.model.train_activity_language(self.rule, batch)?;
        self.joint_targets += report.tokens;
        println!(
            "{}\ttrain\t{update}\t{}\t{}\t{}\t{:.9}\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t{:.9}",
            self.prefix,
            self.fit_targets,
            self.joint_targets,
            report.tokens,
            report.loss,
            start.elapsed().as_secs_f64(),
        );
        io::stdout().flush()?;
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let mut arguments: Vec<_> = std::env::args().skip(1).collect();
    let flag = arguments.last().map(String::as_str);
    let fixed_input = flag == Some("--first-update-fixed-input");
    let diagnose = fixed_input || flag == Some("--first-update");
    if diagnose {
        arguments.pop();
    }
    let [seed, arm, heads] = arguments.as_slice() else {
        return Err("expected SEED random|raw|all|all-slow HEAD_DIRECTORY [--first-update|--first-update-fixed-input]".into());
    };
    let init = Arm::parse(arm)?;
    let data = corpus::build(STORIES, 64, 64);
    let size = ModelSize {
        neurons: 1000,
        layers: 4,
        degree: 16,
        steps: 4,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let mut model = TokenModel::from_size_with_width_scaled_head(
        size,
        seed.parse()?,
        1e-4 * init.rate(),
        (0.003 * 64.0 / WIDTH as f32) * init.rate(),
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let fitted = if let Some(fit) = init.fit() {
        let path = Path::new(heads).join(format!("{seed}-{fit}.tsv"));
        let (weights, bias) = load_head(&path, data.vocab.len())?;
        model.initialize_fitted_head(&weights, &bias)?;
        Some((weights, bias))
    } else {
        None
    };
    let (fit_targets, updates) = if fitted.is_some() {
        (STORIES * (corpus::LEN - 1), 960)
    } else {
        (0, 1024)
    };
    let mut verbs: Vec<_> = data.train.iter().map(|seq| seq[VERB]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    assert_eq!(verbs.len(), 8);
    for split in [&data.train, &data.validation, &data.test] {
        assert!(split.chunks_exact(2).all(|pair| {
            pair[0]
                .iter()
                .zip(&pair[1])
                .enumerate()
                .filter_map(|(i, (a, b))| (a != b).then_some(i))
                .eq([10, VERB])
        }));
    }
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let mut pilot = Pilot {
        model,
        rule,
        verbs,
        prefix: format!("{seed}\t{arm}"),
        fit_targets,
        joint_targets: 0,
    };
    if !diagnose {
        println!(
            "seed\tarm\tphase\tupdate\tfit_targets\tjoint_targets\tscored_targets\tnll\tverb_nll\tnonverb_nll\tverbs\trestricted\tpaired\tpreferred\tassigned\tswitched\tseconds"
        );
        pilot.score("validation", 0, &data.validation, rule)?;
        pilot.score("test", 0, &data.test, rule)?;
    }

    let mut indices: Vec<_> = (0..STORIES).collect();
    let mut rng = SplitMix64::new(94100);
    let mut order = Vec::new();
    for update in 0..updates {
        let block = update % EPOCH;
        if block == 0 {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
            order = pair_order::paired(&indices);
        }
        let batch: Vec<_> = order[block * BATCH..(block + 1) * BATCH]
            .iter()
            .map(|&i| data.train[i].clone())
            .collect();
        if diagnose {
            let fitted = fitted.ok_or("first-update diagnosis requires a fitted start")?;
            return first_update(&mut pilot, &batch, &data.validation, fitted, fixed_input);
        }
        pilot.train(update + 1, &batch)?;
        if INTERIM.contains(&(update + 1)) || update + 1 == updates {
            pilot.score("validation", update + 1, &data.validation, rule)?;
        }
    }
    pilot.score("test", updates, &data.test, rule)?;
    pilot.score(
        "test-no-write",
        updates,
        &data.test,
        ActivityTrace { scale: 0., ..rule },
    )?;
    Ok(())
}
