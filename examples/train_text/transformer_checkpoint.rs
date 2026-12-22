use super::{FeedForward, Transformer};
use nerva::training::AdamW;
use nerva_token::{TokenResult, Tokenizer};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufWriter, Read, Write},
    path::Path,
};

const MAGIC: &[u8] = b"NERVA-TREF\x01";
const SWIGLU_MAGIC: &[u8] = b"NERVA-TREF\x02";
const SCHEDULED_RELU_MAGIC: &[u8] = b"NERVA-TREF\x03";
const SCHEDULED_SWIGLU_MAGIC: &[u8] = b"NERVA-TREF\x04";
// A 100M-parameter training archive carries two moment vectors and
// per-parameter update counters alongside the weights.
const MAX_BYTES: u64 = 3 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Schedule {
    warmup: u64,
    total: u64,
}

impl Schedule {
    pub(super) fn parse(text: &str) -> TokenResult<Self> {
        let (warmup, total) = text.split_once(',').ok_or("expected WARMUP,TOTAL")?;
        let (warmup, total) = (warmup.parse()?, total.parse()?);
        if warmup >= total {
            return Err("Transformer schedule requires 0 <= warmup < total".into());
        }
        Ok(Self { warmup, total })
    }

    pub(super) fn rate(self, peak: f32, step: u64) -> f32 {
        if step == 0 {
            return peak;
        }
        if step <= self.warmup {
            return (f64::from(peak) * step as f64 / self.warmup as f64) as f32;
        }
        let progress = (step.min(self.total) - self.warmup) as f64 / (self.total - self.warmup) as f64;
        let floor = 0.1;
        (f64::from(peak) * (floor + (1.0 - floor) * (1.0 + (progress * std::f64::consts::PI).cos()) / 2.0)) as f32
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Identity {
    seed: u64,
    width: usize,
    hidden: usize,
    vocabulary: usize,
    context: usize,
    batch: usize,
    corpus: u64,
    #[serde(skip)]
    feed_forward: FeedForward,
    #[serde(skip)]
    schedule: Option<Schedule>,
}

impl Identity {
    pub(super) fn new(
        seed: u64,
        dimensions: [usize; 3],
        context: usize,
        batch: usize,
        tokenizer: &Tokenizer,
        documents: &[Vec<usize>],
        feed_forward: FeedForward,
    ) -> TokenResult<Self> {
        let [width, hidden, vocabulary] = dimensions;
        let mut hasher = DefaultHasher::new();
        documents.hash(&mut hasher);
        for id in 0..vocabulary {
            tokenizer.decode(&[id])?.hash(&mut hasher);
        }
        Ok(Self {
            seed,
            width,
            hidden,
            vocabulary,
            context,
            batch,
            corpus: hasher.finish(),
            feed_forward,
            schedule: None,
        })
    }

    pub(super) fn scheduled(mut self, schedule: Option<Schedule>) -> Self {
        self.schedule = schedule;
        self
    }

    fn magic(&self) -> &'static [u8] {
        match (self.feed_forward, self.schedule) {
            (FeedForward::Relu, None) => MAGIC,
            (FeedForward::SwiGlu, None) => SWIGLU_MAGIC,
            (FeedForward::Relu, Some(_)) => SCHEDULED_RELU_MAGIC,
            (FeedForward::SwiGlu, Some(_)) => SCHEDULED_SWIGLU_MAGIC,
        }
    }

    pub(super) fn save(&self, transformer: &Transformer, destination: &Path) -> TokenResult<()> {
        let mut path = destination.as_os_str().to_os_string();
        path.push(".partial");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let result: TokenResult<()> = (|| {
            let mut writer = BufWriter::new(file);
            writer.write_all(self.magic())?;
            if let Some(schedule) = self.schedule {
                postcard::to_io(&schedule, &mut writer)?;
            }
            let (weights, optimizer) = transformer.checkpoint_parts();
            postcard::to_io(&(self, weights, optimizer), &mut writer)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            fs::hard_link(&path, destination)?;
            Ok(())
        })();
        let cleanup = fs::remove_file(&path);
        result?;
        cleanup?;
        Ok(())
    }

    pub(super) fn load(&self, source: &Path, rate: f32, weight_decay: f32) -> TokenResult<Transformer> {
        let mut bytes = Vec::new();
        fs::File::open(source)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("Transformer checkpoint exceeds size limit".into());
        }
        let payload = bytes
            .strip_prefix(self.magic())
            .ok_or("invalid Transformer checkpoint header")?;
        let payload = if let Some(expected) = self.schedule {
            let (stored, remainder) = postcard::take_from_bytes::<Schedule>(payload)?;
            if stored != expected {
                return Err("Transformer checkpoint learning rate schedule differs".into());
            }
            remainder
        } else {
            payload
        };
        let ((mut stored, values, optimizer), remainder) =
            postcard::take_from_bytes::<(Self, Vec<f32>, AdamW)>(payload)?;
        stored.feed_forward = self.feed_forward;
        stored.schedule = self.schedule;
        let expected_rate = self.schedule.map_or(rate, |schedule| schedule.rate(rate, optimizer.steps()));
        if !remainder.is_empty() || stored != *self || optimizer.learning_rate != expected_rate
            || optimizer.weight_decay != weight_decay
        {
            return Err(
                "Transformer checkpoint configuration differs from the training run".into(),
            );
        }
        Transformer::from_checkpoint(self.width, self.hidden, self.vocabulary, values, optimizer, self.feed_forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn resumed_training_preserves_weights_and_optimizer() -> TokenResult<()> {
        check_resume(FeedForward::Relu, None, 0.0)
    }

    #[test]
    fn swiglu_resume_preserves_weights_and_optimizer() -> TokenResult<()> {
        check_resume(FeedForward::SwiGlu, None, 0.0)
    }

    #[test]
    fn scheduled_adamw_resumes_at_the_next_update() -> TokenResult<()> {
        let schedule = Schedule::parse("2,6")?;
        assert_eq!(schedule.rate(0.01, 1), 0.005);
        assert_eq!(schedule.rate(0.01, 2), 0.01);
        assert!((schedule.rate(0.01, 4) - 0.0055).abs() < 1e-8);
        assert_eq!(schedule.rate(0.01, 6), schedule.rate(0.01, 32));
        assert!(Schedule::parse("2,2").is_err());
        check_resume(FeedForward::SwiGlu, Some(schedule), 0.1)
    }

    fn check_resume(kind: FeedForward, schedule: Option<Schedule>, weight_decay: f32) -> TokenResult<()> {
        let documents = vec![vec![0, 1, 2], vec![2, 0, 1]];
        let tokenizer = Tokenizer::from_text("abc");
        let identity = Identity::new(17, [8, 12, 3], 2, 1, &tokenizer, &documents, kind)?.scheduled(schedule);
        let mut original = Transformer::with_feed_forward(8, 12, 3, 17, 0.003, kind)?;
        original.set_initial_weight_decay(weight_decay)?;
        if let Some(schedule) = schedule {
            original.set_learning_rate(schedule.rate(0.003, 1));
        }
        original.train(&documents[..1])?;

        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!(
            "nerva-transformer-{}-{timestamp}.checkpoint",
            std::process::id()
        ));
        identity.save(&original, &path)?;
        let result = (|| -> TokenResult<_> {
            assert!(identity.save(&original, &path).is_err());
            assert!(identity.load(&path, 0.001, weight_decay).is_err());
            let other = if kind == FeedForward::Relu { FeedForward::SwiGlu } else { FeedForward::Relu };
            let incompatible = Identity { feed_forward: other, ..identity };
            assert!(incompatible.load(&path, 0.003, weight_decay).is_err());
            assert!(identity.load(&path, 0.003, weight_decay + 0.1).is_err());
            if schedule.is_some() {
                let different = Identity { schedule: Some(Schedule::parse("1,6")?), ..identity };
                assert!(different.load(&path, 0.003, weight_decay).is_err());
            }
            identity.load(&path, 0.003, weight_decay)
        })();
        fs::remove_file(path)?;
        let mut resumed = result?;
        if let Some(schedule) = schedule {
            let rate = schedule.rate(0.003, 2);
            original.set_learning_rate(rate);
            resumed.set_learning_rate(rate);
        }

        assert_eq!(
            original.train(&documents[1..])?,
            resumed.train(&documents[1..])?
        );
        assert_eq!(
            postcard::to_stdvec(&original.checkpoint_parts())?,
            postcard::to_stdvec(&resumed.checkpoint_parts())?,
        );
        Ok(())
    }
}
