use super::Transformer;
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
const MAX_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Identity {
    seed: u64,
    width: usize,
    hidden: usize,
    vocabulary: usize,
    context: usize,
    batch: usize,
    corpus: u64,
}

impl Identity {
    pub(super) fn new(
        seed: u64,
        dimensions: [usize; 3],
        context: usize,
        batch: usize,
        tokenizer: &Tokenizer,
        documents: &[Vec<usize>],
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
        })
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
            writer.write_all(MAGIC)?;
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

    pub(super) fn load(&self, source: &Path, rate: f32) -> TokenResult<Transformer> {
        let mut bytes = Vec::new();
        fs::File::open(source)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("Transformer checkpoint exceeds size limit".into());
        }
        let payload = bytes
            .strip_prefix(MAGIC)
            .ok_or("invalid Transformer checkpoint header")?;
        let ((stored, values, optimizer), remainder) =
            postcard::take_from_bytes::<(Self, Vec<f32>, AdamW)>(payload)?;
        if !remainder.is_empty() || stored != *self || optimizer.learning_rate != rate {
            return Err(
                "Transformer checkpoint configuration differs from the training run".into(),
            );
        }
        Transformer::from_checkpoint(self.width, self.hidden, self.vocabulary, values, optimizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn resumed_training_preserves_weights_and_optimizer() -> TokenResult<()> {
        let documents = vec![vec![0, 1, 2], vec![2, 0, 1]];
        let tokenizer = Tokenizer::from_text("abc");
        let identity = Identity::new(17, [8, 12, 3], 2, 1, &tokenizer, &documents)?;
        let mut original = Transformer::new(8, 12, 3, 17)?;
        original.train(&documents[..1])?;

        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!(
            "nerva-transformer-{}-{timestamp}.checkpoint",
            std::process::id()
        ));
        identity.save(&original, &path)?;
        let result = (|| -> TokenResult<_> {
            assert!(identity.save(&original, &path).is_err());
            assert!(identity.load(&path, 0.001).is_err());
            identity.load(&path, 0.003)
        })();
        fs::remove_file(path)?;
        let mut resumed = result?;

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
