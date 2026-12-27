//! H99. The same Fast graph with learned, direct, and distributed output.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/pair_order.rs"]
mod pair_order;
#[path = "fast_language/pair_scores.rs"]
mod pair_scores;

use nerva_token::{
    ActivityTrace, GraphOutput, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use pair_scores::VERB;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const K: usize = 4;
const BATCH: usize = 4;
const TRAIN: usize = 256;
const ANIMAL: usize = 10;

struct Run {
    neurons: u64,
    seed: u64,
    arm: String,
    updates: usize,
}

impl Run {
    fn parse() -> TokenResult<Self> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let [neurons, seed, arm, updates] = args.as_slice() else {
            return Err("expected NEURONS SEED OUTPUT_ARM UPDATES".into());
        };
        let run = Self {
            neurons: neurons.parse()?,
            seed: seed.parse()?,
            arm: arm.clone(),
            updates: updates.parse()?,
        };
        if !matches!(
            run.arm.as_str(),
            "a" | "a32"
                | "b"
                | "b0"
                | "c"
                | "c0"
                | "b-loop"
                | "b-loop0"
                | "c-loop"
                | "c-loop0"
                | "a-pair"
                | "b-pair"
                | "c-pair"
        ) || run.neurons < 540
            || !run.neurons.is_multiple_of(4)
            || run.updates == 0
            || !run.updates.is_multiple_of(4)
        {
            return Err("invalid size, output arm, or update count".into());
        }
        Ok(run)
    }

    fn output(&self) -> Option<GraphOutput> {
        match self.arm.as_str() {
            "a32" => Some(GraphOutput::Learned { width: 32 }),
            "b" | "b0" | "b-loop" | "b-loop0" | "b-pair" => Some(GraphOutput::Direct),
            "c" | "c0" | "c-loop" | "c-loop0" | "c-pair" => Some(GraphOutput::Distributed {
                width: 32,
                seed: 99100,
            }),
            _ => None,
        }
    }

    fn fixed(&self) -> bool {
        self.arm.starts_with(['b', 'c'])
    }

    fn short(&self) -> bool {
        self.arm.contains("-loop")
    }
}

fn peak_rss() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let count = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(count.parse()?)
}

fn rollout(
    model: &mut TokenModel,
    rule: ActivityTrace,
    stories: &[Vec<usize>],
) -> TokenResult<[usize; 3]> {
    let mut correct = Vec::with_capacity(stories.len());
    let mut endings = 0;
    for story in stories {
        model.reset_state()?;
        model.clear_synaptic_trace();
        let mut stream = model.activity_stream(&[1.; K], rule)?;
        for &token in &story[..ANIMAL] {
            for tick in 0..K {
                stream.tick((tick == 0).then_some(token))?;
            }
        }
        let mut input = story[ANIMAL];
        let mut verb_hit = false;
        // Feed the chosen token back as the *next* input. The output cells'
        // own sub-token feedback is part of every tick independently.
        for at in ANIMAL + 1..story.len() {
            for tick in 0..K {
                stream.tick((tick == 0).then_some(input))?;
            }
            input = stream
                .observe()?
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("nonempty vocabulary")
                .0;
            if at == VERB {
                verb_hit = input == story[VERB];
            }
            if input == corpus::EOS {
                endings += usize::from(at == story.len() - 1);
                break;
            }
        }
        correct.push(verb_hit);
    }
    Ok([
        correct.iter().filter(|&&b| b).count(),
        correct.chunks_exact(2).filter(|p| p[0] && p[1]).count(),
        endings,
    ])
}

struct Pilot<'a> {
    run: &'a Run,
    rule: ActivityTrace,
    verbs: Vec<usize>,
}

impl Pilot<'_> {
    fn row(
        &self,
        model: &TokenModel,
        phase: &str,
        update: usize,
        blocked: usize,
        scored: usize,
        quality: &str,
        seconds: f64,
    ) -> TokenResult<()> {
        let config = model.config();
        let vocab = model.vocab_size();
        let edges = model.execution().edges().len();
        let plastic = if self.run.short() {
            16 * self.run.neurons as usize
        } else {
            edges - blocked
        };
        let decoder = vocab * (config.readout_width + 1);
        let learned =
            vocab * config.embedding_dim + plastic + 2 + if self.run.fixed() { 0 } else { decoder };
        println!(
            "{}\t{}\t{}\t{phase}\t{update}\t{}\t{}\t{edges}\t{plastic}\t{blocked}\t{learned}\t{decoder}\t{scored}\t{quality}\t{seconds:.9}\t{}",
            self.run.neurons,
            self.run.seed,
            self.run.arm,
            BATCH * (corpus::LEN - 1) * update,
            config.readout_width,
            peak_rss()?,
        );
        io::stdout().flush()?;
        Ok(())
    }

    fn score(
        &self,
        model: &mut TokenModel,
        phase: &str,
        update: usize,
        blocked: usize,
        stories: &[Vec<usize>],
        rule: ActivityTrace,
    ) -> TokenResult<()> {
        let start = Instant::now();
        let score = pair_scores::measure(model, stories, rule, &self.verbs)?;
        self.row(
            model,
            phase,
            update,
            blocked,
            score.report.tokens,
            &format!(
                "{:.9}\t{:.9}\t{}\t{}\t{}\t{}\t{}\t{}\tNA\tNA\tNA",
                score.report.loss,
                score.verb_nll,
                score.verbs,
                score.restricted,
                score.paired,
                score.preferred,
                score.assigned,
                score.switched
            ),
            start.elapsed().as_secs_f64(),
        )
    }

    fn rollout(
        &self,
        model: &mut TokenModel,
        update: usize,
        blocked: usize,
        stories: &[Vec<usize>],
    ) -> TokenResult<()> {
        let start = Instant::now();
        let [verbs, pairs, endings] = rollout(model, self.rule, stories)?;
        self.row(
            model,
            "rollout",
            update,
            blocked,
            stories.len(),
            &format!("NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t{verbs}\t{pairs}\t{endings}"),
            start.elapsed().as_secs_f64(),
        )
    }
}

fn main() -> TokenResult<()> {
    let run = Run::parse()?;
    let data = corpus::build(TRAIN, 64, 64);
    let mut verbs: Vec<_> = data.train.iter().map(|seq| seq[VERB]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    assert_eq!(verbs.len(), 8);
    let setup = Instant::now();
    let size = ModelSize {
        neurons: run.neurons,
        layers: 4,
        degree: 16,
        steps: K as u64,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let mut model = TokenModel::from_size_with_width_scaled_head(
        size,
        run.seed,
        1e-4,
        0.003 * 64.0 / (run.neurons / 4) as f32,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let blocked = if let Some(output) = run.output() {
        let cut_ring = matches!(run.arm.as_str(), "b0" | "c0");
        model.configure_graph_output(output, !cut_ring)?
    } else {
        0
    };
    let blocked = if run.short() {
        let amplitude = if run.arm.ends_with('0') { 0. } else { 0.01 };
        let count = model.configure_short_output_feedback(amplitude)?;
        assert_eq!(count, model.config().readout_width);
        if amplitude == 0. { count } else { 0 }
    } else {
        blocked
    };
    let rule = ActivityTrace {
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        scale: 0.65,
        peak_retention: 0.5,
        release_fraction: 0.5,
        delayed: false,
        threshold: 1e-5,
    };
    let pilot = Pilot {
        run: &run,
        rule,
        verbs,
    };
    println!(
        "neurons\tseed\tarm\tphase\tupdate\ttrain_targets\treadout\tedges\tplastic\tblocked\tlearned\tdecoder_values\tscored\tnll\tverb_nll\tverbs\trestricted\tpaired\tpreferred\tassigned\tswitched\tfree_verbs\tfree_pairs\tfree_endings\tseconds\tpeak_rss_kib"
    );
    const EMPTY: &str = "NA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA";
    pilot.row(
        &model,
        "build",
        0,
        blocked,
        0,
        EMPTY,
        setup.elapsed().as_secs_f64(),
    )?;
    pilot.score(&mut model, "validation", 0, blocked, &data.validation, rule)?;
    pilot.score(&mut model, "test", 0, blocked, &data.test, rule)?;
    let mut indices: Vec<_> = (0..TRAIN).collect();
    let mut rng = SplitMix64::new(94100);
    let mut ordered = Vec::new();
    for update in 0..run.updates {
        let block = update % (TRAIN / BATCH);
        if block == 0 {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
            ordered = pair_order::paired(&indices);
        }
        let batch: Vec<_> = ordered[block * BATCH..(block + 1) * BATCH]
            .iter()
            .map(|&i| data.train[i].clone())
            .collect();
        let start = Instant::now();
        let report = if run.arm.ends_with("-pair") {
            if run.fixed() {
                model.train_activity_language_paired_fixed_output(rule, &batch, VERB, 16, 0.1)?
            } else {
                model.train_activity_language_paired(rule, &batch, VERB, 16, 0.1)?
            }
        } else if run.fixed() {
            model.train_activity_language_fixed_output(rule, &batch)?
        } else {
            model.train_activity_language(rule, &batch)?
        };
        pilot.row(
            &model,
            "train",
            update + 1,
            blocked,
            report.tokens,
            &format!("{:.9}\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA", report.loss),
            start.elapsed().as_secs_f64(),
        )?;
        if (update + 1).is_multiple_of(run.updates / 4) {
            pilot.score(
                &mut model,
                "validation",
                update + 1,
                blocked,
                &data.validation,
                rule,
            )?;
        }
    }
    pilot.score(&mut model, "test", run.updates, blocked, &data.test, rule)?;
    pilot.score(
        &mut model,
        "test-no-write",
        run.updates,
        blocked,
        &data.test,
        ActivityTrace { scale: 0., ..rule },
    )?;
    pilot.rollout(&mut model, run.updates, blocked, &data.test)?;
    if matches!(run.arm.as_str(), "b" | "c" | "b-pair" | "c-pair") {
        let (mut cut, count) = model.without_graph_output_feedback()?;
        pilot.score(&mut cut, "test-cut", run.updates, count, &data.test, rule)?;
    }
    if matches!(run.arm.as_str(), "b-loop" | "c-loop") {
        let (mut cut, count) = model.without_short_output_feedback()?;
        pilot.score(&mut cut, "test-cut", run.updates, count, &data.test, rule)?;
    }
    Ok(())
}
