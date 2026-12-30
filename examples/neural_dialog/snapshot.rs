//! Epoch-boundary training state. Keep private training archives separate
//! from frozen graphs. No training examples or growing token history in either.
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek};
use std::path::PathBuf;

const MAGIC: &[u8; 8] = b"NVDSTEP1";
const DIGEST_LEN: u64 = 32;
const MAX_HEADER: usize = 4096;

#[derive(Default)]
pub(super) struct Options {
    pub every: Option<(usize, PathBuf)>,
    pub resume: Option<PathBuf>,
    pub stop: Option<usize>,
    pub lessons: Option<PathBuf>,
    pub lexicon: Option<Vec<usize>>,
    pub prompt_merges: Option<Vec<usize>>,
    pub target_prefix: Option<Vec<corpus::Prefix>>,
    pub alphabet: Option<String>,
    pub ordered: bool,
    pub plasticity: Option<Plasticity>,
    pub response_wait: Option<u32>,
    pub output_wait: Option<u32>,
    pub contrast: Option<ResponseContrast>,
    pub contrast_order: Option<contrast::Order>,
    pub contrast_loss: Option<ResponsePairLoss>,
    pub pauses: Option<pauses::Pauses>,
    pub onset: Option<pauses::Onset>,
    pub input_feedback: Option<std::num::NonZeroUsize>,
    pub turns: Option<turns::Cycle>,
    pub phase_ends: Option<(usize, usize)>,
    pub cuda_interleave: bool,
    pub inspect: Option<(usize, PathBuf)>,
}

impl Options {
    /// One-based last update in development and in consolidation.
    pub(super) fn boundaries(&self, steps: usize) -> TokenResult<(usize, usize)> {
        let (a, b) = self.phase_ends.unwrap_or((steps / 4, steps / 2));
        if !(0 < a && a < b && b < steps) {
            return Err("require 0 < development end < consolidation end < total updates".into());
        }
        Ok((a, b))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct State {
    pub epoch: usize,
    pub step: usize,
    pub rng: SplitMix64,
    pub background: Option<background::Cursor>,
    pub transitions: u64,
    pub targets: u64,
    pub background_tokens: u64,
    pub births: usize,
    pub relays: usize,
    pub formed: usize,
    pub removed: usize,
    pub retired: usize,
    pub loss: f64,
    pub mass: u64,
    pub seconds: f64,
}

impl State {
    fn new(seed: u64) -> Self {
        Self {
            epoch: 0,
            step: 0,
            rng: SplitMix64::new(seed ^ 0x8feb_a5c4_107e_3135),
            background: None,
            transitions: 0,
            targets: 0,
            background_tokens: 0,
            births: 0,
            relays: 0,
            formed: 0,
            removed: 0,
            retired: 0,
            loss: 0.,
            mass: 0,
            seconds: 0.,
        }
    }
}

pub(super) struct Plan {
    pub recipe: Recipe,
    pub options: Options,
    pub data: [u8; 32],
}

// Bind the ordered pairs, their insertion points and the actual background
// vocabulary to this run. Relocating a file does not change the result.
fn digest(
    rows: &[(String, String)],
    positions: &[usize],
    history: Option<&background::Background>,
) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update((rows.len() as u64).to_le_bytes());
    for ((q, a), &cut) in rows.iter().zip(positions) {
        for s in [q, a] {
            sha.update((s.len() as u64).to_le_bytes());
            sha.update(s.as_bytes());
        }
        sha.update((cut as u64).to_le_bytes());
    }
    if let Some(h) = history {
        h.hash_inputs(&mut sha);
    }
    sha.finalize().into()
}

impl Plan {
    pub fn new(
        recipe: Recipe,
        options: Options,
        rows: &[(String, String)],
        positions: &[usize],
        history: Option<&background::Background>,
        lessons: &lessons::Lessons,
    ) -> TokenResult<Self> {
        if options.every.as_ref().is_some_and(|(k, _)| *k == 0)
            || options
                .stop
                .is_some_and(|n| n == 0 || n >= recipe.epochs || options.every.is_none())
        {
            return Err("use a positive snapshot interval and stop before the last epoch".into());
        }
        let data = if options.resume.is_some() || options.every.is_some() {
            let mut inputs = lessons.bind(digest(rows, positions, history));
            // The original policy and an explicit full selection are identical.
            if let Some(profile) = options.plasticity.filter(|p| *p != Plasticity::FULL) {
                let mut sha = Sha256::new();
                sha.update(b"dialog-plasticity-v1");
                sha.update(inputs);
                sha.update(profile.key());
                inputs = sha.finalize().into();
            }
            let ends = options.boundaries(lessons.steps)?;
            if ends != (lessons.steps / 4, lessons.steps / 2) {
                let mut sha = Sha256::new();
                sha.update(b"dialog-phase-ends-v1");
                sha.update(inputs);
                sha.update((ends.0 as u64).to_le_bytes());
                sha.update((ends.1 as u64).to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(p) = options.pauses.as_ref() {
                let mut sha = Sha256::new();
                sha.update(b"stimulus-pauses-v1");
                sha.update(inputs);
                match &p.placement {
                    pauses::Placement::Uniform(ticks) => {
                        sha.update([7]);
                        sha.update(ticks.to_le_bytes());
                    }
                    pauses::Placement::Even(n) | pauses::Placement::Random(n) => {
                        sha.update([u8::from(matches!(
                            p.placement,
                            pauses::Placement::Random(_)
                        ))]);
                        sha.update((*n as u64).to_le_bytes());
                    }
                    pauses::Placement::Choose(positions) | pauses::Placement::Within(positions) => {
                        // Preserve the digest of all single-tick schedules.
                        let timed = positions.iter().any(|gap| gap.ticks != 1);
                        let within = matches!(p.placement, pauses::Placement::Within(_));
                        sha.update([if timed {
                            5 + u8::from(within)
                        } else if within {
                            4
                        } else if positions.iter().any(|gap| gap.at < 0) {
                            3
                        } else {
                            2
                        }]);
                        sha.update((positions.len() as u64).to_le_bytes());
                        for gap in positions {
                            sha.update((gap.at as i64).to_le_bytes());
                            if timed {
                                sha.update(gap.ticks.to_le_bytes());
                            }
                        }
                    }
                }
                sha.update((p.start as u64).to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(o) = options.onset.as_ref() {
                let mut sha = Sha256::new();
                sha.update(b"stimulus-onset-v1");
                sha.update(inputs);
                sha.update((o.start as u64).to_le_bytes());
                sha.update((o.delays.len() as u64).to_le_bytes());
                for &delay in &o.delays {
                    sha.update(delay.to_le_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(ticks) = options.output_wait {
                let mut sha = Sha256::new();
                sha.update(b"output-wait-v1");
                sha.update(inputs);
                sha.update(ticks.to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(p) = options.contrast {
                let mut sha = Sha256::new();
                sha.update(b"response-contrast-v1");
                sha.update(inputs);
                sha.update((p.prefix as u64).to_le_bytes());
                sha.update(p.weight.to_le_bytes());
                sha.update(p.temperature.to_bits().to_le_bytes());
                inputs = sha.finalize().into();
            }
            // The assignment default must remain compatible with older runs.
            if options.contrast_loss == Some(ResponsePairLoss::Separate) {
                let mut sha = Sha256::new();
                sha.update(b"separate-response-gaps-v1");
                sha.update(inputs);
                inputs = sha.finalize().into();
            }
            if let Some(order) = &options.contrast_order {
                inputs = order.bind(inputs);
            }
            if let Some(ticks) = options.response_wait {
                let mut sha = Sha256::new();
                sha.update(b"response-wait-v1");
                sha.update(inputs);
                sha.update(ticks.to_le_bytes());
                inputs = sha.finalize().into();
            }
            if options.ordered || options.alphabet.is_some() {
                let mut sha = Sha256::new();
                sha.update(b"explicit-token-stream-v1");
                sha.update(inputs);
                sha.update([u8::from(options.ordered)]);
                if let Some(symbols) = &options.alphabet {
                    sha.update(symbols.as_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(limits) = options.prompt_merges.as_deref() {
                let mut sha = Sha256::new();
                sha.update(b"dialog-prompt-merges-v1");
                sha.update(inputs);
                for n in limits {
                    sha.update((*n as u64).to_le_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(prefixes) = options.target_prefix.as_deref() {
                let mut sha = Sha256::new();
                sha.update(b"dialog-target-prefix-v1");
                sha.update(inputs);
                for n in prefixes {
                    sha.update((n.map_or(0, |x| x.get()) as u64).to_le_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(ids) = options.lexicon.as_deref() {
                let mut sha = Sha256::new();
                sha.update(b"dialog-vocabulary-rows-v1");
                sha.update(inputs);
                for i in ids {
                    sha.update((*i as u64).to_le_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(t) = &options.turns {
                let mut sha = Sha256::new();
                if t.counts.len() == 1 {
                    // Preserve existing fixed-length checkpoints byte for byte.
                    sha.update(b"dialog-turns-v1");
                } else {
                    sha.update(b"dialog-turn-cycle-v1");
                    sha.update((t.counts.len() as u64).to_le_bytes());
                }
                sha.update(inputs);
                for &n in &t.counts {
                    sha.update((n as u64).to_le_bytes());
                }
                sha.update(t.between.to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(count) = options.input_feedback {
                let mut sha = Sha256::new();
                sha.update(b"dialog-input-feedback-v1");
                sha.update(inputs);
                sha.update((count.get() as u64).to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(shared) = recipe.shared_input {
                let mut sha = Sha256::new();
                sha.update(b"shared-input-offsets-v1");
                sha.update(inputs);
                sha.update([match shared {
                    SharedInput::Bias => 1,
                    SharedInput::Memory => 2,
                    SharedInput::Both => 3,
                }]);
                inputs = sha.finalize().into();
            }
            if recipe.temperature() != DEFAULT_TEMPERATURE {
                let mut sha = Sha256::new();
                sha.update(b"dialog-direct-temperature-v1");
                sha.update(inputs);
                sha.update(recipe.temperature().to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(factor) = recipe.bias_adam {
                let mut sha = Sha256::new();
                sha.update(b"cell-bias-adam-v1");
                sha.update(inputs);
                sha.update(factor.to_le_bytes());
                inputs = sha.finalize().into();
            }
            if let Some(slow) = recipe.slow {
                let mut sha = Sha256::new();
                sha.update(b"cell-slow-v1");
                sha.update(inputs);
                for v in [slow.retention, slow.input_gain, slow.coupling] {
                    sha.update(v.to_le_bytes());
                }
                inputs = sha.finalize().into();
            }
            if let Some(policy) = recipe.slow_drift {
                let mut sha = Sha256::new();
                let limit = match policy {
                    SlowDrift::All(limit) => {
                        sha.update(b"cell-slow-drift-v1");
                        limit
                    }
                    SlowDrift::FineTuning(limit) => {
                        sha.update(b"cell-slow-drift-fine-v1");
                        limit
                    }
                };
                sha.update(inputs);
                sha.update(limit.to_le_bytes());
                inputs = sha.finalize().into();
            }
            if recipe.cuda_padding == 0 {
                inputs
            } else {
                // Preserve unpadded v1 snapshots, bind the numerical reduction policy.
                let mut sha = Sha256::new();
                sha.update(b"cuda-padding-v2");
                sha.update(inputs);
                sha.update((recipe.cuda_padding as u64).to_le_bytes());
                sha.finalize().into()
            }
        } else {
            [0; 32]
        };
        Ok(Self {
            recipe,
            options,
            data,
        })
    }

    pub fn target(&self, epoch: usize) -> Option<PathBuf> {
        let (period, dir) = self.options.every.as_ref()?;
        (epoch.is_multiple_of(*period)
            || self.options.stop == Some(epoch)
            || epoch == self.recipe.epochs)
            .then(|| dir.join(format!("epoch-{epoch:06}.nvs")))
    }

    pub fn start(
        &self,
        tok: &Tokenizer,
        lessons: &lessons::Lessons,
        history: Option<&mut background::Background>,
    ) -> TokenResult<(NeuralTokenModel, State)> {
        let (model, state) = if let Some(path) = &self.options.resume {
            let (model, mut state) = self.load(path, tok)?;
            // Each active contrast uses at least two ordinary targets.
            let weight = self.options.contrast.map_or(0, |p| u64::from(p.weight));
            let max_mass = state
                .targets
                .saturating_add((state.targets / 2).saturating_mul(weight));
            if state.epoch == 0
                || state.epoch > self.recipe.epochs
                || state.step != lessons.steps_at(state.epoch)
                || !state.loss.is_finite()
                || !state.seconds.is_finite()
                || state.mass > max_mass
                || state.targets > state.transitions
                || state.background_tokens > state.transitions - state.targets
            {
                return Err("invalid snapshot counters".into());
            }
            match (history, state.background.take()) {
                (Some(h), Some(c)) => h.restore(c)?,
                (None, None) => (),
                _ => return Err("unexpected background in training snapshot".into()),
            }
            (model, state)
        } else {
            (
                self.recipe.build_with_projection(
                    tok.vocab_size(),
                    self.options.input_feedback.map_or(0, |n| n.get()),
                    |_, _| Ok(()),
                )?,
                State::new(self.recipe.seed),
            )
        };
        if self.options.stop.is_some_and(|n| n <= state.epoch) {
            return Err("requested stop already reached".into());
        }
        if let Some((_, dir)) = &self.options.every {
            fs::create_dir_all(dir)?;
            for epoch in state.epoch..self.options.stop.unwrap_or(self.recipe.epochs) {
                if let Some(dest) = self.target(epoch + 1)
                    && dest.try_exists()?
                {
                    return Err(format!("refusing to overwrite {}", dest.display()).into());
                }
            }
        }
        Ok((model, state))
    }

    pub fn save(
        &self,
        dest: &Path,
        state: &State,
        model: &NeuralTokenModel,
        tok: &Tokenizer,
    ) -> TokenResult<()> {
        let header = postcard::to_stdvec(&(self.recipe, self.data, state))?;
        if header.len() > MAX_HEADER {
            return Err("snapshot metadata too large".into());
        }
        // Never expose a partial file or replace another process's snapshot.
        let temp = dest.with_extension(format!("part-{}", std::process::id()));
        let mut f = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&temp)?;
        let result = (|| -> TokenResult<()> {
            let mut out = BufWriter::new(&mut f);
            out.write_all(MAGIC)?;
            out.write_all(&(header.len() as u32).to_le_bytes())?;
            out.write_all(&header)?;
            model
                .training_checkpoint()?
                .write_with_tokenizer(tok, &mut out)?;
            out.flush()?;
            drop(out);
            f.rewind()?;
            let mut sha = Sha256::new();
            io::copy(&mut f, &mut sha)?;
            f.write_all(&sha.finalize())?;
            f.sync_all()?;
            fs::hard_link(&temp, dest)?;
            Ok(())
        })();
        drop(f);
        fs::remove_file(temp)?;
        result
    }

    fn load(&self, path: &Path, tok: &Tokenizer) -> TokenResult<(NeuralTokenModel, State)> {
        let (_, state, checkpoint, vocab) = read(path, Some(self))?;
        if &vocab != tok {
            return Err("training vocabulary changed".into());
        }
        let model = NeuralTokenModel::from_checkpoint(&checkpoint)?;
        if model.temperature() != self.recipe.temperature() {
            return Err("training snapshot has a different output temperature".into());
        }
        Ok((model, state))
    }
}

fn read(
    path: &Path,
    plan: Option<&Plan>,
) -> TokenResult<(Recipe, State, NeuralTokenCheckpoint, Tokenizer)> {
    let mut f = File::open(path)?;
    let len = f
        .metadata()?
        .len()
        .checked_sub(DIGEST_LEN)
        .ok_or("short training snapshot")?;
    let mut hash = Sha256::new();
    io::copy(&mut (&mut f).take(len), &mut hash)?;
    let mut expected = [0; 32];
    f.read_exact(&mut expected)?;
    if <[u8; 32]>::from(hash.finalize()) != expected {
        return Err("corrupt training snapshot".into());
    }
    f.rewind()?;
    let mut reader = BufReader::new(f.take(len));
    let mut magic = [0; 8];
    let mut size = [0; 4];
    reader.read_exact(&mut magic)?;
    reader.read_exact(&mut size)?;
    let n = u32::from_le_bytes(size) as usize;
    if &magic != MAGIC || n > MAX_HEADER {
        return Err("invalid training snapshot header".into());
    }
    let mut header = vec![0; n];
    reader.read_exact(&mut header)?;
    let (mut recipe, data, state): (Recipe, [u8; 32], State) = postcard::from_bytes(&header)?;
    if let Some(plan) = plan {
        recipe.cuda_padding = plan.recipe.cuda_padding;
        recipe.bias_adam = plan.recipe.bias_adam;
        recipe.temperature = plan.recipe.temperature;
        recipe.shared_input = plan.recipe.shared_input;
        recipe.slow = plan.recipe.slow;
        recipe.slow_drift = plan.recipe.slow_drift;
        if recipe != plan.recipe || data != plan.data {
            return Err(
                "training recipe, reduction policy or examples differ from snapshot".into(),
            );
        }
    }
    let (checkpoint, vocab) = NeuralTokenCheckpoint::read_with_tokenizer(reader)?;
    Ok((recipe, state, checkpoint, vocab))
}

// Exporting has no optimizer step and requires no access to the private
// training corpus. The recipe and dataset binding is verified on resume.
pub(crate) fn freeze(src: &Path, dest: &Path) -> TokenResult<()> {
    let (recipe, state, checkpoint, vocab) = read(src, None)?;
    // read_with_tokenizer checked the symbols, merges and port count.
    // Plain streams have no reserved dialogue ports.
    let model = NeuralTokenModel::from_checkpoint(&checkpoint)?;
    recipe.writes.export(
        &model.inference_checkpoint()?,
        &vocab,
        BufWriter::new(File::create_new(dest)?),
    )?;
    eprintln!("frozen epoch={} updates={}", state.epoch, state.step);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uninterrupted_turns_resume_with_the_same_sequences_and_clock() -> TokenResult<()> {
        turns_resume(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn device_uninterrupted_turns_resume_with_the_same_sequences_and_clock() -> TokenResult<()> {
        turns_resume(Some(0))
    }

    fn turns_resume(device: Option<usize>) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-turns-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |name: &str| dir.join(name).display().to_string();
        fs::write(
            dir.join("train"),
            "AB?AB\t1.\nBA?BA\t1.\nAB?BA\t2.\nBA?AB\t2.\n",
        )?;
        fs::write(dir.join("bad"), "0..3\n0..4\n0..4\n0..4\n")?;
        let launch = |dest: &str, extra: &[&str]| {
            let mut args = vec![path("train"), path(dest)];
            args.extend("4 4 0 16 12 1 0.005 499 plastic --alphabet AB?12. --ordered --cell-gate -4 8 -0.5 --writes 0.65 -0.5 12 -6 -12 --response-wait 2 --output-wait 1 --input-pauses within 0,2:2 1 --quiet-start 0,1 1".split_whitespace().map(str::to_owned));
            args.extend(extra.iter().map(|s| s.to_string()));
            run(&args, device)
        };
        let flag = "--turns";
        let gap = "--between-turns";
        let bad = path("bad");
        for wrong in [
            vec![flag, "0"],
            vec![flag, "1"],
            vec![flag, "3"],
            vec![flag, "1,3,2"],
            vec![flag, "1,2", "--lessons", &bad],
            vec![flag, "1,4", "--contrast-prefix", "1", "1", "1"],
            vec![flag, "2", flag, "2"],
            vec![flag, "2", "--lessons", &bad],
            vec![gap, "1"],
            vec![flag, "2", gap, "4294967295"],
            vec![
                flag,
                "2",
                "--contrast-prefix",
                "1",
                "1",
                "1",
                "--lessons",
                &bad,
            ],
        ] {
            assert!(launch("invalid", &wrong).is_err());
        }
        let root = path("saved");
        launch("control", &[flag, "2", gap, "3"])?;
        launch(
            "resumed",
            &[
                flag,
                "2",
                gap,
                "3",
                "--save-every",
                "2",
                &root,
                "--stop-at",
                "2",
            ],
        )?;
        let first = path("saved/epoch-000002.nvs");
        for bad in [
            vec!["--resume", &first],
            vec![flag, "2", gap, "0", "--resume", &first],
            vec![flag, "4", gap, "3", "--resume", &first],
        ] {
            assert!(launch("invalid", &bad).is_err());
        }
        launch("resumed", &[flag, "2", gap, "3", "--resume", &first])?;
        assert!(fs::read(dir.join("resumed"))? == fs::read(dir.join("control"))?);
        let mixed = path("cycle");
        let plan = "1,2,4";
        launch("cycle-control", &[flag, plan, gap, "3"])?;
        launch(
            "cycle-resumed",
            &[
                flag,
                plan,
                gap,
                "3",
                "--save-every",
                "2",
                &mixed,
                "--stop-at",
                "2",
            ],
        )?;
        let second = path("cycle/epoch-000002.nvs");
        for bad in ["2", "1,4,2", "1,2,4,1"] {
            assert!(launch("invalid", &[flag, bad, gap, "3", "--resume", &second]).is_err());
        }
        launch(
            "cycle-resumed",
            &[flag, plan, gap, "3", "--resume", &second],
        )?;
        assert_eq!(
            fs::read(dir.join("cycle-resumed"))?,
            fs::read(dir.join("cycle-control"))?
        );
        assert!(fs::read(dir.join("control"))? != fs::read(dir.join("cycle-control"))?);

        // A two-turn pair contributes one comparison at *each*
        // first response token, even in a mixed cycle.
        let path_pairs = path("paired");
        let term = [flag, "1,2", gap, "3", "--contrast-prefix", "1", "2", "1"];
        launch("paired-control", &term)?;
        launch("paired-plain", &[flag, "1,2", gap, "3"])?;
        assert_ne!(
            fs::read(dir.join("paired-plain"))?,
            fs::read(dir.join("paired-control"))?
        );
        let mut partial = term.to_vec();
        partial.extend(["--save-every", "1", &path_pairs, "--stop-at", "1"]);
        launch("paired-resumed", &partial)?;
        let saved_pair = path("paired/epoch-000001.nvs");
        let mut restore = term.to_vec();
        restore.extend(["--resume", &saved_pair]);
        launch("paired-resumed", &restore)?;
        assert_eq!(
            fs::read(dir.join("paired-control"))?,
            fs::read(dir.join("paired-resumed"))?
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn feedback_training_resumes_at_the_same_contact_budget() -> TokenResult<()> {
        feedback_resume(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn device_feedback_training_resumes_at_the_same_contact_budget() -> TokenResult<()> {
        feedback_resume(Some(0))
    }

    fn feedback_resume(device: Option<usize>) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-feedback-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |name: &str| dir.join(name).display().to_string();
        fs::write(
            dir.join("train"),
            "AB?AB\t1.\nAB?BA\t2.\nBA?BA\t1.\nBA?AB\t2.\n",
        )?;
        let launch = |dest: &str, extra: &[&str]| {
            let mut args = vec![path("train"), path(dest)];
            args.extend("4 2 0 16 12 1 0.005 499 fixed --alphabet AB?12. --ordered --cell-gate -4 8 -0.5 --writes 0.65 -0.5 12 -6 -12 --response-wait 2 --quiet-start 0,1 1".split_whitespace().map(str::to_owned));
            args.extend(extra.iter().map(|s| s.to_string()));
            run(&args, device)
        };
        let root = path("progress");
        let flag = "--input-feedback";
        for bad in [
            vec![flag, "0"],
            vec![flag, "17"],
            vec![flag, "1", flag, "1"],
        ] {
            assert!(launch("invalid", &bad).is_err());
        }
        launch("control", &[flag, "4"])?;
        launch(
            "resumed",
            &[flag, "4", "--save-every", "2", &root, "--stop-at", "2"],
        )?;
        let first = path("progress/epoch-000002.nvs");
        for bad in [
            vec!["--resume", &first],
            vec![flag, "1", "--resume", &first],
        ] {
            assert!(launch("invalid", &bad).is_err());
        }
        launch("resumed", &[flag, "4", "--resume", &first])?;
        assert!(fs::read(dir.join("resumed"))? == fs::read(dir.join("control"))?);
        let (_, checkpoint, _) = Writes::read(BufReader::new(File::open(dir.join("control"))?))?;
        let frozen = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        let graph = frozen.execution();
        for id in frozen.input_ids() {
            let count = graph
                .edges()
                .targets()
                .iter()
                .filter(|&&t| graph.neuron_ids()[t as usize] == *id)
                .count();
            assert_eq!(count, 4);
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn plain_order_and_port_identities_are_bound_to_resume() -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-plain-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let file = dir.join("words.tsv");
        fs::write(&file, "AA?\tAA.\nAB?\tAB.\nBA?\tBA.\nBB?\tBB.\n")?;
        let path = |s: &str| dir.join(s).display().to_string();
        let launch = |dest: &str, alphabet: &str, extra: &[&str]| {
            let mut args = vec![path("words.tsv"), path(dest)];
            args.extend(
                "4 2 0 16 12 4 0.005 16530 fixed --alphabet"
                    .split_whitespace()
                    .map(str::to_owned),
            );
            args.push(alphabet.to_owned());
            args.extend(extra.iter().map(|s| s.to_string()));
            run(&args, None)
        };
        let root = path("progress");
        let vocab = "AB?.";
        for bad in ["AB?A.", "AB?", ""] {
            assert!(launch("invalid", bad, &[]).is_err());
        }
        launch("control", vocab, &["--ordered"])?;
        launch(
            "result",
            vocab,
            &["--ordered", "--save-every", "2", &root, "--stop-at", "2"],
        )?;
        let first = path("progress/epoch-000002.nvs");
        assert!(launch("result", vocab, &["--resume", &first]).is_err());
        assert!(
            launch(
                "result",
                vocab,
                &["--ordered", "--resume", &first, "--response-wait", "1"]
            )
            .is_err()
        );
        assert!(launch("result", "BA?.", &["--ordered", "--resume", &first]).is_err());
        launch(
            "result",
            vocab,
            &["--ordered", "--resume", &first, "--save-every", "2", &root],
        )?;
        freeze(&dir.join("progress/epoch-000004.nvs"), &dir.join("end"))?;
        let expected = fs::read(dir.join("control"))?;
        assert!(fs::read(dir.join("result"))? == expected);
        assert!(fs::read(dir.join("end"))? == expected);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn plain_subwords_survive_resume_and_interactive_completion() -> TokenResult<()> {
        exercise_subwords(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_subwords_survive_resume_and_interactive_completion() -> TokenResult<()> {
        exercise_subwords(Some(0))
    }

    fn exercise_subwords(device: Option<usize>) -> TokenResult<()> {
        subwords_run(device, false, false, None)?;
        subwords_run(device, true, false, None)?;
        subwords_run(device, true, true, None)?;
        subwords_run(device, true, true, Some(("uniform", "2")))?;
        subwords_run(device, true, true, Some(("random", "1")))?;
        subwords_run(device, true, true, Some(("choose", "0,1,1")))?;
        subwords_run(device, true, true, Some(("within", "0,1,-1")))?;
        subwords_run(device, true, true, Some(("within", "0,1:4,-1:2")))
    }

    fn subwords_run(
        device: Option<usize>,
        partial: bool,
        shared: bool,
        vary: Option<(&str, &str)>,
    ) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-subwords-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |s: &str| dir.join(s).display().to_string();
        fs::write(
            dir.join("words.tsv"),
            "AB?\tAB.\nBA?\tBA.\nAA?\tAA.\nBB?\tBB.\n",
        )?;
        fs::write(dir.join("select"), "0\n1\n")?;
        let with_pauses = |dest: &str, extra: &[&str], vary: Option<(&str, &str)>| {
            let mut args = vec![path("words.tsv"), path(dest)];
            args.extend(
                "4 2 2 16 12 2 0.005 16530 fixed --alphabet AB?. --lexicon select --ordered --prompt-merges limits --response-wait 1"
                    .split_whitespace()
                    .map(str::to_owned),
            );
            if vary.is_some() {
                args.extend(
                    ["--quiet-start", "0,1,3", "1", "--output-wait", "2"].map(str::to_string),
                );
            }
            if let Some((kind, amount)) = vary {
                args.extend(["--input-pauses", kind, amount, "3"].map(str::to_string));
            }
            if shared {
                args.extend(["--shared-input", "both", "--bias-adam", "1"].map(str::to_string));
            }
            if partial {
                args.extend(["--target-prefix", "prefixes"].map(str::to_string));
            }
            args.extend(extra.iter().map(|s| s.to_string()));
            if device.is_some() {
                args.extend(["--cuda-pad", "4"].map(str::to_string));
            }
            run(&args, device)
        };
        let launch = |dest: &str, extra: &[&str]| with_pauses(dest, extra, vary);
        let root = path("saves");
        fs::write(dir.join("limits"), "0\n2\n2\n1\n")?;
        let keep = "1\n*\n2\n1\n";
        fs::write(dir.join("prefixes"), keep)?;
        launch("control", &[])?;
        launch("result", &["--save-every", "2", &root, "--stop-at", "2"])?;
        let resume = path("saves/epoch-000002.nvs");
        if vary == Some(("uniform", "2")) {
            for other in [Some(("uniform", "1")), Some(("even", "2")), None] {
                assert!(with_pauses("result", &["--resume", &resume], other).is_err());
            }
        }
        if vary == Some(("choose", "0,1,1")) {
            for other in [
                Some(("choose", "1,0,1")),
                Some(("within", "0,1,1")),
                Some(("choose", "0,-1,-1")),
                Some(("choose", "0,1")),
                Some(("random", "1")),
                None,
            ] {
                assert!(with_pauses("result", &["--resume", &resume], other).is_err());
            }
        }
        if vary == Some(("within", "0,1:4,-1:2")) {
            for other in [
                Some(("within", "0,1:2,-1:4")),
                Some(("within", "0,1,-1")),
                Some(("choose", "0,1:4,-1:2")),
            ] {
                assert!(with_pauses("result", &["--resume", &resume], other).is_err());
            }
        }
        fs::write(dir.join("limits"), "2\n0\n2\n1\n")?;
        assert!(launch("result", &["--resume", &resume]).is_err());
        fs::write(dir.join("limits"), "0\n2\n2\n1\n")?;
        if partial {
            // Same total budget, different associations with source rows.
            fs::write(dir.join("prefixes"), "1\n*\n1\n2\n")?;
            assert!(launch("result", &["--resume", &resume]).is_err());
            fs::write(dir.join("prefixes"), keep)?;
        }
        // An alternative vocabulary with the same number of ports cannot resume.
        fs::write(dir.join("select"), "0\n1\n2\n3\n")?;
        assert!(launch("result", &["--resume", &resume]).is_err());
        fs::write(dir.join("select"), "0\n1\n")?;
        launch("result", &["--resume", &resume, "--save-every", "2", &root])?;
        freeze(&dir.join("saves/epoch-000004.nvs"), &dir.join("end"))?;
        let expected = fs::read(dir.join("control"))?;
        for name in ["result", "end"] {
            assert!(fs::read(dir.join(name))? == expected);
        }
        let (_, checkpoint, t) = Writes::read(BufReader::new(File::open(dir.join("end"))?))?;
        let frozen = NeuralTokenInference::from_checkpoint(&checkpoint)?;
        for id in frozen.input_ids() {
            assert_eq!(
                frozen
                    .execution()
                    .continuous_bias_offsets()
                    .contains_key(id),
                !shared
            );
            assert_eq!(
                frozen
                    .execution()
                    .continuous_memory_offsets()
                    .contains_key(id),
                !shared
            );
        }
        for id in frozen.output_ids() {
            assert!(
                frozen
                    .execution()
                    .continuous_bias_offsets()
                    .contains_key(id)
            );
            assert!(
                frozen
                    .execution()
                    .continuous_memory_offsets()
                    .contains_key(id)
            );
        }
        assert_eq!(t.vocab_size(), 6);
        assert_eq!(t.encode("ABBA?")?, [4, 5, 2]);
        assert_eq!(t.encode("AA?")?, [0, 0, 2]);
        let complete = |word: &str| {
            inference(
                &dir.join("end"),
                "complete",
                &[word, "2", "--response-wait", "1"].map(str::to_string),
                device,
            )
        };
        complete("ABBA?")?;
        assert!(complete("AC?").is_err());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn output_temperature_survives_freeze_and_binds_resumption() -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-temperature-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |name: &str| dir.join(name).display().to_string();
        fs::write(dir.join("pairs"), "A?\tA.\nB?\tB.\nAB?\tAB.\nBA?\tBA.\n")?;
        let launch = |name: &str, extra: &[&str]| {
            let mut args = vec![path("pairs"), path(name)];
            args.extend(
                "4 2 0 12 6 2 0.003 17040 fixed --alphabet AB?."
                    .split_whitespace()
                    .map(str::to_owned),
            );
            args.extend(extra.iter().map(|s| s.to_string()));
            run(&args, None)
        };
        for bad in ["0", "-1", "1e-42", "NaN", "inf", "oops"] {
            assert!(launch("bad", &["--temperature", bad]).is_err());
        }
        assert!(launch("bad", &["--temperature", "0.02", "--temperature", "0.04"]).is_err());
        assert!(!dir.join("bad").exists());
        launch("ordinary", &[])?;
        let base = path("base");
        launch("same", &["--save-every", "1", &base, "--stop-at", "2"])?;
        let interim = path("base/epoch-000002.nvs");
        assert!(launch("same", &["--resume", &interim, "--temperature", "0.04"]).is_err());
        launch("same", &["--resume", &interim, "--temperature", "0.02"])?;
        assert_eq!(fs::read(path("ordinary"))?, fs::read(path("same"))?);

        launch("changed", &["--temperature", "0.04"])?;
        let other = path("other");
        launch(
            "again",
            &[
                "--save-every",
                "1",
                &other,
                "--stop-at",
                "2",
                "--temperature",
                "0.04",
            ],
        )?;
        let interim = path("other/epoch-000002.nvs");
        assert!(launch("again", &["--resume", &interim]).is_err());
        assert!(launch("again", &["--resume", &interim, "--temperature", "0.08"]).is_err());
        freeze(Path::new(&interim), &dir.join("early"))?;
        launch("again", &["--resume", &interim, "--temperature", "0.04"])?;
        assert_eq!(fs::read(path("changed"))?, fs::read(path("again"))?);
        for name in ["early", "again"] {
            let (_, checkpoint, _) = Writes::read(fs::read(path(name))?.as_slice())?;
            assert_eq!(
                NeuralTokenInference::from_checkpoint(&checkpoint)?.temperature(),
                0.04
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn response_contrast_resumes_pending_mass_and_checks_pair_layout() -> TokenResult<()> {
        response_run(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn device_response_contrast_resumes_pending_mass_and_checks_pair_layout() -> TokenResult<()> {
        response_run(Some(0))
    }

    fn response_run(device: Option<usize>) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-paired-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |name: &str| dir.join(name).display().to_string();
        fs::write(
            dir.join("pairs.tsv"),
            "AB?\tAB.\nBA?\tBA.\nA?\tA.\nBB?\tB.\nB?\tB.\nAA?\tA.\n",
        )?;
        fs::write(dir.join("bad"), "0..1 1..6\n".repeat(7))?;
        let launch = |name: &str, batch: usize, opts: &str| {
            let mut args = vec![path("pairs.tsv"), path(name)];
            args.extend(format!("7 {batch} 0 16 6 2 0.003 16464 plastic --alphabet AB?. --cell-gate -1 4 -0.5 --writes 0.65 -0.5 12 -6 -12 --quiet-start 0,1,2 1 --response-wait 1 --output-wait 2 {opts}").split_whitespace().map(str::to_string));
            if device.is_some() {
                args.extend(["--cuda-pad", "4"].map(str::to_owned));
            }
            run(&args, device)
        };
        let term = "--ordered --contrast-prefix 2 100 0.8";
        for bad in [
            "--contrast-prefix 1 4 1",
            "--ordered --contrast-prefix 0 1 1",
            "--ordered --contrast-prefix 1 0 1",
            "--ordered --contrast-prefix 1 1 NaN",
            "--ordered --contrast-prefix 1 1 0",
            "--ordered --contrast-prefix 2 1 1 --lessons bad",
        ] {
            assert!(launch("bad-run", 2, bad).is_err());
        }
        assert!(launch("bad-run", 3, term).is_err());
        for malformed in [
            "--ordered --contrast-loss separate",
            "--ordered --contrast-prefix 1 1 1 --contrast-loss unknown",
            "--ordered --contrast-prefix 1 1 1 --contrast-loss separate --contrast-loss assignment",
            "--ordered --contrast-order 0,1",
            "--contrast-prefix 1 1 1 --contrast-order 0,1",
            "--ordered --contrast-prefix 1 1 1 --contrast-order 0,1 --contrast-order 0,1",
            "--ordered --contrast-prefix 1 1 1 --contrast-order 0,1/0,3,2,1",
            "--ordered --contrast-prefix 1 1 1 --turns 2 --contrast-order 0,1",
        ] {
            assert!(launch("malformed", 6, malformed).is_err());
            assert!(!dir.join("malformed").exists());
        }
        // An epoch containing six rows is one full block. Restore inside
        // a three-update cycle, not at a boundary of its two segments.
        let alternate = format!("{term} --contrast-order 2@0,3,4,5,2,1/0,1");
        launch("uninterrupted", 6, &alternate)?;
        let progress = path("scheduled");
        launch(
            "after",
            6,
            &format!("{alternate} --save-every 1 {progress} --stop-at 1"),
        )?;
        let epoch = path("scheduled/epoch-000001.nvs");
        for mismatch in [
            "",
            " --contrast-order 0,3,4,5,2,1/0,1",
            " --contrast-order 2@0,3,2,1,4,5/0,1",
        ] {
            assert!(launch("after", 6, &format!("{term}{mismatch} --resume {epoch}")).is_err());
        }
        launch("after", 6, &format!("{alternate} --resume {epoch}"))?;
        assert_eq!(
            fs::read(dir.join("uninterrupted"))?,
            fs::read(dir.join("after"))?
        );
        // Here each epoch ends on a shorter two-row block. The cycle
        // follows the actual batch lengths, not a padded row count.
        launch("tail", 4, &format!("{term} --contrast-order 0,3,2,1/0,1"))?;
        assert!(launch("bad-tail", 4, &format!("{term} --contrast-order 0,3,2,1")).is_err());
        launch("control", 2, term)?;
        launch(
            "default-loss",
            2,
            &format!("{term} --contrast-loss assignment"),
        )?;
        assert_eq!(
            fs::read(dir.join("default-loss"))?,
            fs::read(dir.join("control"))?
        );
        let separate = format!("{term} --contrast-loss separate");
        launch("separate", 2, &separate)?;
        assert_ne!(
            fs::read(dir.join("separate"))?,
            fs::read(dir.join("control"))?
        );
        let resume_dir = path("separate-progress");
        launch(
            "continued",
            2,
            &format!("{separate} --save-every 1 {resume_dir} --stop-at 1"),
        )?;
        let epoch = path("separate-progress/epoch-000001.nvs");
        assert!(launch("continued", 2, &format!("{term} --resume {epoch}")).is_err());
        launch("continued", 2, &format!("{separate} --resume {epoch}"))?;
        assert_eq!(
            fs::read(dir.join("separate"))?,
            fs::read(dir.join("continued"))?
        );
        launch("identity", 2, &format!("{term} --contrast-order 0,1"))?;
        assert_eq!(
            fs::read(dir.join("identity"))?,
            fs::read(dir.join("control"))?
        );
        let root = path("progress");
        launch(
            "final",
            2,
            &format!("{term} --save-every 1 {root} --stop-at 1"),
        )?;
        // Three batches have run and the third has not been reported.
        // Its contrast weight alone exceeds the number of token targets.
        let first = path("progress/epoch-000001.nvs");
        for changed in [
            "--ordered",
            "--ordered --contrast-prefix 1 100 0.8",
            "--ordered --contrast-prefix 2 99 0.8",
            "--ordered --contrast-prefix 2 100 0.9",
            "--ordered --contrast-prefix 2 100 0.8 --contrast-loss separate",
        ] {
            assert!(launch("final", 2, &format!("{changed} --resume {first}")).is_err());
        }
        launch("final", 2, &format!("{term} --resume {first}"))?;
        assert!(fs::read(dir.join("control"))? == fs::read(dir.join("final"))?);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn exercise(device: Option<usize>) -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-epochs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let file = dir.join("pairs.tsv");
        let text = "a. X\t1\nb. Y\t2\nc. Z\t3\nd. X\t4\ne. Y\t5\n";
        let noise = "Jeden Morgen fährt der Bus in die Stadt.\n";
        fs::write(&file, text)?;
        fs::write(dir.join("bg.txt"), noise)?;
        fs::write(dir.join("cut.txt"), "2\n0\n2\n2\n0\n")?;
        let path = |name: &str| dir.join(name).display().to_string();
        let launch = |name: &str, options: &[&str]| {
            let mut args = vec![path("pairs.tsv"), path(name)];
            args.extend("7 2 4 16 6 3 0.002 16106 plastic --separate-spaces --cell-gate -1 4 -0.5 --writes 0.65 -0.5 12 -6 -12 --background bg.txt 16 --cutpoints cut.txt".split_whitespace().map(str::to_owned));
            args.extend(options.iter().map(|s| s.to_string()));
            run(&args, device)
        };
        let root = path("progress");
        assert!(launch("invalid", &["--cuda-interleave", "--cuda-interleave"]).is_err());
        if device.is_none() {
            assert!(launch("invalid", &["--cuda-interleave"]).is_err());
        }
        launch("control", &[])?;
        // 3 batches per epoch. Epoch 1 ends inside development and an
        // unfinished two-update loss window; the sampler is at draw 3 of 8.
        launch("result", &["--save-every", "2", &root, "--stop-at", "1"])?;
        assert!(!dir.join("result").exists());
        let first = path("progress/epoch-000001.nvs");
        let saved = fs::read(&first)?;
        assert!(launch("result", &["--save-every", "1", &root]).is_err());
        assert_eq!(fs::read(&first)?, saved);
        let resume = ["--resume", first.as_str()];
        for (src, changed, original) in [
            ("pairs.tsv", text.replace("a. X", "a. Y"), text),
            ("bg.txt", noise.replace("Bus", "Zug"), noise),
            ("cut.txt", "0\n0\n2\n2\n0\n".to_owned(), "2\n0\n2\n2\n0\n"),
        ] {
            fs::write(dir.join(src), changed)?;
            assert!(launch("result", &resume).is_err());
            fs::write(dir.join(src), original)?;
        }
        assert!(launch("result", &["--resume", &first, "--initial-memory", "0.9"]).is_err());
        assert!(
            launch(
                "result",
                &["--resume", &first, "--plasticity", "growth,oja"]
            )
            .is_err()
        );
        assert!(launch("result", &["--resume", &first, "--output-wait", "1"]).is_err());
        for delays in ["1", "1,3,2"] {
            assert!(
                launch(
                    "result",
                    &["--resume", &first, "--quiet-start", delays, "8"]
                )
                .is_err()
            );
        }
        for start in ["1", "8", "200"] {
            assert!(
                launch(
                    "result",
                    &["--resume", &first, "--input-pauses", "random", "2", start]
                )
                .is_err()
            );
        }
        for selection in ["bias", "memory", "both", ""] {
            assert!(launch("result", &["--resume", &first, "--shared-input", selection]).is_err());
        }
        for factor in ["0.5", "0", "NaN", "-1"] {
            assert!(launch("result", &["--resume", &first, "--bias-adam", factor]).is_err());
        }
        let mut bad = saved.clone();
        let middle = bad.len() / 2;
        bad[middle] ^= 1;
        for data in [&bad[..], &saved[..saved.len() - 1], &saved[..4]] {
            fs::write(dir.join("broken"), data)?;
            assert!(launch("result", &["--resume", &path("broken")]).is_err());
            assert!(freeze(&dir.join("broken"), &dir.join("preview")).is_err());
        }
        launch(
            "result",
            &[
                "--save-every",
                "2",
                &root,
                "--resume",
                &first,
                "--stop-at",
                "3",
            ],
        )?;
        assert!(dir.join("progress/epoch-000002.nvs").exists());
        assert!(!dir.join("result").exists());
        launch(
            "result",
            &[
                "--save-every",
                "2",
                &root,
                "--resume",
                &path("progress/epoch-000003.nvs"),
            ],
        )?;
        let expected = fs::read(dir.join("control"))?;
        assert!(
            expected == fs::read(dir.join("result"))?,
            "resumed graph differs"
        );
        launch(
            "export",
            &[
                "--resume",
                &path("progress/epoch-000007.nvs"),
                "--plasticity",
                "formation,pruning,oja,growth",
            ],
        )?;
        assert!(
            expected == fs::read(dir.join("export"))?,
            "final export differs"
        );
        let early = dir.join("preview");
        freeze(Path::new(&first), &early)?;
        assert!(fs::read(&early)? != expected);
        assert!(freeze(Path::new(&first), &early).is_err());
        let last = dir.join("frozen");
        freeze(&dir.join("progress/epoch-000007.nvs"), &last)?;
        assert!(fs::read(&last)? == expected);

        // A schedule can change the number of examples and batches in
        // every epoch without changing the tokenizer or input identities.
        let schedule = dir.join("lessons.txt");
        fs::write(&schedule, "0..5\n".repeat(7))?;
        launch("identical", &["--lessons", "lessons.txt"])?;
        assert!(fs::read(dir.join("identical"))? == expected);
        let lesson_data = "0..1 0..1\n0..3\n2..5\n0..5\n0..5 0..5\n0..4\n0..5\n";
        fs::write(&schedule, lesson_data)?;
        fs::write(dir.join("vocab.txt"), "0\n1\n2\n")?;
        let mut settings = vec![
            "--lexicon",
            "vocab.txt",
            "--lessons",
            "lessons.txt",
            "--bias-adam",
            "1",
            "--slow-drift",
            "0.005",
            "--slow-state",
            "0.93",
            "0.07",
            "-0.6",
        ];
        if device.is_some() {
            settings.extend(["--cuda-pad", "4"]);
        }
        launch("lesson-control", &settings)?;
        let dir_path = path("scheduled");
        let mut begin = settings.clone();
        begin.extend(["--save-every", "7", &dir_path, "--stop-at", "3"]);
        launch("lesson-result", &begin)?;
        let stand = dir.join("scheduled/epoch-000003.nvs");
        let (_, state, _, _) = read(&stand, None)?;
        assert_eq!((state.epoch, state.step, state.targets), (3, 5, 16));
        let id = stand.to_str().unwrap();
        settings.extend(["--resume", id]);
        // Both selections give the same unmerged alphabet for these rows.
        // Selection changes must still invalidate the restart.
        fs::write(dir.join("vocab.txt"), "1\n2\n3\n")?;
        assert!(launch("lesson-result", &settings).is_err());
        fs::write(dir.join("vocab.txt"), "0\n1\n2\n")?;
        assert!(launch("lesson-result", &settings[2..]).is_err());
        fs::write(&schedule, lesson_data.replace("0..4", "1..5"))?;
        assert!(launch("lesson-result", &settings).is_err());
        fs::write(&schedule, lesson_data)?;
        let mut changed = settings.clone();
        let k = changed.iter().position(|v| *v == "--slow-state").unwrap();
        changed[k + 1] = "0.95";
        assert!(launch("lesson-result", &changed).is_err());
        changed.drain(k..k + 4);
        assert!(launch("lesson-result", &changed).is_err());
        let mut budget = settings.clone();
        let k = budget.iter().position(|v| *v == "--slow-drift").unwrap();
        for change in ["0.006", "NaN", "-1"] {
            budget[k + 1] = change;
            assert!(launch("lesson-result", &budget).is_err());
        }
        budget[k + 1] = "0.005";
        budget[k] = "--fine-slow-drift";
        assert!(launch("lesson-result", &budget).is_err());
        let mut both = budget.clone();
        both.extend(["--slow-drift", "0.005"]);
        assert!(launch("lesson-result", &both).is_err());
        budget.drain(k..k + 2);
        assert!(launch("lesson-result", &budget).is_err());
        let tail = path("tail");
        for count in ["0", "99"] {
            let mut args = settings.clone();
            args.extend(["--inspect-tail", count, &tail]);
            assert!(launch("lesson-result", &args).is_err());
            assert!(!Path::new(&tail).exists());
        }
        settings.extend(["--inspect-tail", "2", &tail]);
        launch("lesson-result", &settings)?;
        assert!(launch("second", &settings).is_err());
        let table = fs::read_to_string(dir.join("tail/updates.tsv"))?;
        let rows: Vec<_> = table
            .lines()
            .skip(1)
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .collect();
        assert_eq!(rows.len(), 2);
        // 5 steps before resume. The last epochs add 3 + 5 + 2 + 3.
        assert_eq!(&rows[0][..2], &["17", "7"]);
        assert_eq!(&rows[1][..2], &["18", "7"]);
        for row in &rows {
            assert_eq!(row.len(), 10);
            assert!(
                row.iter()
                    .all(|v| v.parse::<f32>().is_ok_and(|s| s.is_finite()))
            );
        }
        assert_eq!(fs::read_dir(&tail)?.count(), 4);
        for n in 16..=18 {
            let checkpoint = File::open(dir.join(format!("tail/step-{n:08}.nvt")))?;
            Writes::read(BufReader::new(checkpoint))?;
        }
        let continued = fs::read(dir.join("lesson-result"))?;
        assert!(continued != expected);
        assert!(continued == fs::read(dir.join("tail/step-00000018.nvt"))?);
        assert!(continued == fs::read(dir.join("lesson-control"))?);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn partial_plasticity_resume_checks_the_set_including_local_learning() -> TokenResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "nerva-plasticity-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let path = |s: &str| dir.join(s).display().to_string();
        fs::write(path("train.tsv"), "AB?\tA.\nAB!\tB.\nBA?\tB.\nBA!\tA.\n")?;
        let launch = |name: &str, policy: &str, mechanisms: &str, options: &[&str]| {
            let mut args = vec![path("train.tsv"), path(name)];
            args.extend(
                "4 2 0 16 12 3 0.005 16530"
                    .split_whitespace()
                    .map(str::to_owned),
            );
            args.extend(
                [policy, "--alphabet", "AB?!.", "--plasticity", mechanisms].map(str::to_owned),
            );
            args.extend(options.iter().map(|s| s.to_string()));
            run(&args, None)
        };
        let root = path("progress");
        let first = path("progress/epoch-000001.nvs");
        assert!(launch("bad", "fixed", "oja", &[]).is_err());
        assert!(launch("bad", "plastic", "oja", &["--plasticity", "growth"]).is_err());
        launch("control", "plastic", "oja,formation", &[])?;
        launch(
            "result",
            "plastic",
            "formation,oja",
            &["--save-every", "1", &root, "--stop-at", "1"],
        )?;
        for incompatible in ["growth,oja", "formation", "oja,formation,pruning"] {
            assert!(launch("bad", "plastic", incompatible, &["--resume", &first]).is_err());
        }
        launch("result", "plastic", "oja,formation", &["--resume", &first])?;
        assert!(fs::read(path("control"))? == fs::read(path("result"))?);
        // Same budget. Explicit defaults accept old snapshots. Moving even one
        // boundary needs a new training run, including before its first edit.
        let phases = |name, args: &[&str]| launch(name, "plastic", "oja,formation", args);
        phases("default", &["--phase-ends", "2", "4", "--resume", &first])?;
        assert!(fs::read(path("default"))? == fs::read(path("control"))?);
        assert!(phases("bad", &["--phase-ends", "2", "5", "--resume", &first]).is_err());
        let custom = path("custom");
        phases("long", &["--phase-ends", "3", "7"])?;
        phases(
            "split",
            &[
                "--phase-ends",
                "3",
                "7",
                "--save-every",
                "1",
                &custom,
                "--stop-at",
                "2",
            ],
        )?;
        let second = path("custom/epoch-000002.nvs");
        assert!(phases("bad", &["--resume", &second]).is_err());
        phases("split", &["--phase-ends", "3", "7", "--resume", &second])?;
        assert!(fs::read(path("split"))? == fs::read(path("long"))?);
        assert!(fs::read(path("split"))? != fs::read(path("control"))?);
        for (a, b) in [("0", "4"), ("2", "2"), ("5", "3"), ("2", "8"), ("1", "9")] {
            assert!(phases("bad", &["--phase-ends", a, b]).is_err());
        }
        assert!(phases("bad", &["--phase-ends", "2", "4", "--phase-ends", "3", "5"]).is_err());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn exact_resume_across_both_phase_changes() -> TokenResult<()> {
        exercise(None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn exact_cuda_resume_across_both_phase_changes() -> TokenResult<()> {
        exercise(Some(0))
    }
}
