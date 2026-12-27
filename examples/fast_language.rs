//! H94. End-to-end next-token learning with the native head and local releases.
#[path = "fast_language/corpus.rs"]
mod corpus;
#[path = "fast_language/verb_probe.rs"]
mod verb_probe;

use nerva_token::{
    ActivityTrace, EventStream, ModelSize, SplitMix64, SynapticWriteGate, TokenModel, TokenResult,
};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::Instant;

const STEPS: usize = 4;
const TRAIN_STORIES: usize = 256;
const SHUFFLE_SEED: u64 = 94100;
use verb_probe::VERB_POSITION;

struct Run {
    neurons: u64,
    seed: u64,
    mode: String,
    updates: usize,
    batch: usize,
    test_count: usize,
    test_start: usize,
    verb_weight: Option<u32>,
    ridge_normalized: Option<bool>,
}

impl Run {
    fn parse() -> TokenResult<Self> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let [neurons, seed, mode, updates, batch, test_count, tail @ ..] = args.as_slice() else {
            return Err(
                "expected NEURONS SEED fast|no-write UPDATES BATCH TEST_STORIES [TEST_START [VERB_WEIGHT [--ridge|--ridge-normalized]]]"
                    .into(),
            );
        };
        let (test_start, verb_weight, ridge_normalized) = match tail {
            [] => (0, None, None),
            [start] => (start.parse()?, None, None),
            [start, weight] => (start.parse()?, Some(weight.parse()?), None),
            [start, weight, flag] if matches!(flag.as_str(), "--ridge" | "--ridge-normalized") => (
                start.parse()?,
                Some(weight.parse()?),
                Some(flag == "--ridge-normalized"),
            ),
            _ => return Err("invalid test start, verb weight or readout probe flag".into()),
        };
        let run = Self {
            neurons: neurons.parse()?,
            seed: seed.parse()?,
            mode: mode.to_owned(),
            updates: updates.parse()?,
            batch: batch.parse()?,
            test_count: test_count.parse()?,
            test_start,
            verb_weight,
            ridge_normalized,
        };
        if run.neurons < 32
            || !run.neurons.is_multiple_of(4)
            || !matches!(run.mode.as_str(), "fast" | "no-write")
            || run.updates == 0
            || run.batch == 0
            || !TRAIN_STORIES.is_multiple_of(run.batch)
            || run.test_count == 0
            || run
                .test_start
                .checked_add(run.test_count)
                .is_none_or(|end| end > 64)
        {
            return Err("expected a valid width, write mode, positive updates, a divisor of 256 as batch size and 1–64 test stories".into());
        }
        if run.verb_weight.is_some_and(|weight| {
            weight == 0 || !run.test_start.is_multiple_of(2) || !run.test_count.is_multiple_of(2)
        }) {
            return Err(
                "the weight must be positive and the test slice must contain complete pairs".into(),
            );
        }
        if run.ridge_normalized.is_some() && run.neurons != 1000 {
            return Err("the fitted readout comparison uses 1000 neurons".into());
        }
        Ok(run)
    }

    fn trace(&self) -> TokenResult<ActivityTrace> {
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            scale: if self.mode == "fast" { 0.65 } else { 0.0 },
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    fn prefix(&self) -> String {
        format!("{}\t{}\t{}", self.neurons, self.seed, self.mode)
    }
}

/// Add-one smoothed reference fit to the exact same stream of training pairs.
struct Bigram {
    counts: Vec<Vec<usize>>,
    totals: Vec<usize>,
}

impl Bigram {
    fn new(vocabulary: usize) -> Self {
        Self {
            counts: vec![vec![1; vocabulary]; vocabulary],
            totals: vec![vocabulary; vocabulary],
        }
    }

    fn train(&mut self, data: &[Vec<usize>]) {
        for pair in data.iter().flat_map(|words| words.windows(2)) {
            self.counts[pair[0]][pair[1]] += 1;
            self.totals[pair[0]] += 1;
        }
    }

    fn loss(&self, data: &[Vec<usize>]) -> f64 {
        let mut sum = 0.0;
        let mut n = 0;
        for pair in data.iter().flat_map(|words| words.windows(2)) {
            sum += (self.totals[pair[0]] as f64 / self.counts[pair[0]][pair[1]] as f64).ln();
            n += 1;
        }
        sum / n as f64
    }

    fn verb_hits(&self, data: &[Vec<usize>]) -> usize {
        data.iter()
            .filter(|words| {
                let counts = &self.counts[words[VERB_POSITION - 1]];
                let best = counts.iter().enumerate().max_by_key(|(_, count)| *count);
                best.is_some_and(|(id, _)| id == words[VERB_POSITION])
            })
            .count()
    }
}

fn present(stream: &mut EventStream<'_>, word: usize) -> TokenResult<()> {
    for tick in 0..STEPS {
        stream.tick((tick == 0).then_some(word))?;
    }
    Ok(())
}

fn next_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn sample(
    model: &mut TokenModel,
    trace: ActivityTrace,
    sequence: &[usize],
    vocabulary: &[String],
) -> TokenResult<String> {
    model.reset_state()?;
    model.clear_synaptic_trace();
    let mut stream = model.activity_stream(&[1.; STEPS], trace)?;
    let mut words = sequence[..6].to_vec();
    for &word in &words {
        present(&mut stream, word)?;
    }
    while words.len() < sequence.len() {
        let next = next_token(&stream.observe()?.logits);
        words.push(next);
        if next == corpus::EOS {
            break;
        }
        present(&mut stream, next)?;
    }
    Ok(words
        .into_iter()
        .map(|word| vocabulary[word].as_str())
        .collect::<Vec<_>>()
        .join(" "))
}

fn resident_peak_kib() -> TokenResult<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing process RSS watermark")?;
    Ok(value.parse()?)
}

struct Pilot<'a> {
    run: &'a Run,
    model: TokenModel,
    trace: ActivityTrace,
    bigram: Bigram,
    processed: usize,
    verbs: Vec<usize>,
}

struct VerbPrediction {
    correct: bool,
    restricted_correct: bool,
    prefers_target: bool,
    prediction: usize,
}

impl Pilot<'_> {
    fn score(
        &mut self,
        update: usize,
        name: &str,
        data: &[Vec<usize>],
        trace: ActivityTrace,
    ) -> TokenResult<()> {
        let start = Instant::now();
        let mut verb_hits = 0;
        let mut probes = Vec::new();
        let report = self.model.evaluate_activity_language_observed(
            trace,
            data,
            |position, target, step| {
                if position == VERB_POSITION {
                    let prediction = next_token(&step.logits);
                    let correct = prediction == target;
                    verb_hits += usize::from(correct);
                    if self.run.verb_weight.is_some() {
                        let other = data[probes.len() ^ 1][VERB_POSITION];
                        let best_verb = self
                            .verbs
                            .iter()
                            .copied()
                            .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]));
                        probes.push(VerbPrediction {
                            correct,
                            restricted_correct: best_verb == Some(target),
                            prefers_target: step.logits[target] > step.logits[other],
                            prediction,
                        });
                    }
                }
            },
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{}\t{name}\t{update}\t{}\t{}\t{:.9}\t{:.9}\t{verb_hits}\t{}\t{}\t{elapsed:.9}\t{}",
            self.run.prefix(),
            self.processed,
            report.tokens,
            report.loss,
            self.bigram.loss(data),
            self.bigram.verb_hits(data),
            data.len(),
            resident_peak_kib()?
        );
        if let Some(weight) = self.run.verb_weight {
            let restricted = probes.iter().filter(|row| row.restricted_correct).count();
            let paired = probes
                .chunks_exact(2)
                .filter(|pair| pair.iter().all(|row| row.correct))
                .count();
            let preference = probes
                .chunks_exact(2)
                .filter(|pair| pair.iter().all(|row| row.prefers_target))
                .count();
            let changed = probes
                .chunks_exact(2)
                .filter(|pair| pair[0].prediction != pair[1].prediction)
                .count();
            eprintln!(
                "H95\t{}\t{weight}\t{name}\t{update}\t{}\t{restricted}\t{paired}\t{preference}\t{changed}",
                self.run.prefix(),
                probes.len()
            );
        }
        io::stdout().flush()?;
        Ok(())
    }

    fn step(&mut self, update: usize, data: &[Vec<usize>]) -> TokenResult<()> {
        let start = Instant::now();
        let report = if let Some(weight) = self.run.verb_weight {
            let mut weights = vec![1; corpus::LEN - 1];
            weights[VERB_POSITION - 1] = weight;
            self.model.train_activity_language_weighted(
                self.trace,
                data,
                &vec![weights; data.len()],
            )?
        } else {
            self.model.train_activity_language(self.trace, data)?
        };
        let elapsed = start.elapsed().as_secs_f64();
        let reference = self.bigram.loss(data);
        self.bigram.train(data);
        self.processed += report.tokens;
        println!(
            "{}\ttrain\t{update}\t{}\t{}\t{:.9}\t{reference:.9}\tNA\tNA\tNA\t{elapsed:.9}\t{}",
            self.run.prefix(),
            self.processed,
            report.tokens,
            report.loss,
            resident_peak_kib()?
        );
        io::stdout().flush()?;
        Ok(())
    }
}

fn main() -> TokenResult<()> {
    let run = Run::parse()?;
    // Always construct the same three independent splits. test_count controls
    // the number scored in a resource-limited run, never membership in training.
    let data = corpus::build(TRAIN_STORIES, 64, 64);
    let slice = run.test_start..run.test_start + run.test_count;
    let validation = &data.validation[slice.clone()];
    let test = &data.test[slice];
    let shape = ModelSize {
        neurons: run.neurons,
        layers: 4,
        degree: 16,
        steps: STEPS as u64,
        context_length: corpus::LEN as u64,
        vocabulary_size: data.vocab.len() as u64,
    };
    let head_rate = 0.003 * 64.0 / (run.neurons / 4) as f32;
    let start = Instant::now();
    let model = TokenModel::from_size_with_width_scaled_head(
        shape,
        run.seed,
        1e-4,
        head_rate,
        NonZeroUsize::new(64).unwrap(),
    )?
    .into_model();
    let trace = run.trace()?;
    let mut verbs: Vec<_> = data.train.iter().map(|seq| seq[VERB_POSITION]).collect();
    verbs.sort_unstable();
    verbs.dedup();
    let mut pilot = Pilot {
        run: &run,
        model,
        trace,
        bigram: Bigram::new(data.vocab.len()),
        processed: 0,
        verbs,
    };
    println!(
        "neurons\tseed\tmode\tphase\tupdate\ttrain_targets\tscored_targets\tnll\tbigram_nll\tverb_hits\tbigram_verb_hits\tverb_cases\tseconds\tpeak_rss_kib"
    );
    println!(
        "{}\tbuild\t0\t0\t0\tNA\tNA\tNA\tNA\tNA\t{:.9}\t{}",
        run.prefix(),
        start.elapsed().as_secs_f64(),
        resident_peak_kib()?
    );
    io::stdout().flush()?;
    eprintln!(
        "{} vocabulary={} head_lr={head_rate:.9}",
        run.prefix(),
        data.vocab.len()
    );
    pilot.score(0, "test", test, trace)?;
    if run.updates >= 16 {
        pilot.score(0, "validation", validation, trace)?;
    }

    let mut indices: Vec<_> = (0..TRAIN_STORIES).collect();
    let mut rng = SplitMix64::new(SHUFFLE_SEED);
    let updates_per_epoch = TRAIN_STORIES / run.batch;
    for update in 0..run.updates {
        let block = update % updates_per_epoch;
        if block == 0 {
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                indices.swap(i, j);
            }
        }
        let batch: Vec<_> = indices
            .chunks_exact(run.batch)
            .nth(block)
            .unwrap()
            .iter()
            .map(|&i| data.train[i].clone())
            .collect();
        pilot.step(update + 1, &batch)?;
        let interval = (run.updates / 4).max(32);
        if run.updates >= 16 && ((update + 1).is_multiple_of(interval) || update + 1 == run.updates)
        {
            pilot.score(update + 1, "validation", validation, trace)?;
        }
    }

    pilot.score(run.updates, "test", test, trace)?;
    if run.mode == "fast" && run.updates >= 16 {
        pilot.score(
            run.updates,
            "test-no-write",
            test,
            ActivityTrace { scale: 0., ..trace },
        )?;
    }
    if run.updates >= 16 {
        let generated = sample(&mut pilot.model, trace, &test[0], &data.vocab)?;
        eprintln!("{} sample {generated}", run.prefix());
    }
    if let Some(normalized) = run.ridge_normalized {
        let weight = run.verb_weight.unwrap();
        let profiles =
            verb_probe::fit_and_predict(&mut pilot.model, trace, &data.train, test, normalized)?;
        for profile in profiles {
            for (i, (target, predicted)) in profile.cases.into_iter().enumerate() {
                eprintln!(
                    "H95-readout\t{}\t{weight}\t{}\t{i}\t{}\t{}",
                    run.prefix(),
                    profile.features,
                    data.vocab[target],
                    data.vocab[predicted],
                );
            }
        }
    }
    Ok(())
}
