//! Present identical short and long examples under controlled curricula.
use super::{BATCH, EPOCHS, SplitMix64, TokenResult, UPDATES, data, schedule::shorten};

type Batch = [usize; BATCH];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Course {
    Twice,
    ShortLong,
    LongShort,
    Mixed,
    Matched,
    Contrast,
}

impl Course {
    pub(super) fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "long-long" => Self::Twice,
            "short-long" => Self::ShortLong,
            "long-short" => Self::LongShort,
            "mixed" => Self::Mixed,
            "matched" => Self::Matched,
            "contrast" => Self::Contrast,
            _ => return None,
        })
    }

    pub(super) fn build(self, v: &[String]) -> TokenResult<(Vec<Vec<usize>>, Vec<Batch>)> {
        let mut rows = data::crossed(v);
        let n = rows.len();
        if n != BATCH * EPOCHS * UPDATES {
            return Err("unmatched binding curriculum".into());
        }
        let mut brief = rows.clone();
        shorten(&mut brief);
        rows.extend(brief);
        let mut rng = SplitMix64::new(14700);
        let mut section = |short: bool| -> Vec<Batch> {
            let start = if short { n } else { 0 };
            if matches!(self, Self::Matched | Self::Contrast) {
                let mut ids: Vec<_> = (start..start + n).filter(|i| i & 4 == 0).collect();
                data::shuffle(&mut rng, &mut ids);
                ids.chunks_exact(2)
                    .map(|p| [p[0], p[0] ^ 4, p[1], p[1] ^ 4])
                    .collect()
            } else {
                let mut ids: Vec<_> = (start..start + n).collect();
                data::shuffle(&mut rng, &mut ids);
                ids.chunks_exact(BATCH)
                    .map(|p| Batch::try_from(p).unwrap())
                    .collect()
            }
        };
        let a = section(self != Self::Twice);
        let b = section(false);
        let batches = match self {
            Self::Mixed => a.into_iter().zip(b).flat_map(|(a, b)| [a, b]).collect(),
            Self::LongShort => b.into_iter().chain(a).collect(),
            _ => a.into_iter().chain(b).collect(),
        };
        Ok((rows, batches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn curricula_reuse_every_batch_and_match_different_queries() -> TokenResult<()> {
        let v = data::vocabulary();
        let (rows, forward) = Course::ShortLong.build(&v)?;
        let (_, mut reverse) = Course::LongShort.build(&v)?;
        reverse.rotate_left(EPOCHS * UPDATES);
        assert_eq!(reverse, forward);
        let (_, mixed) = Course::Mixed.build(&v)?;
        let mut unpack = mixed.iter().step_by(2).copied().collect::<Vec<_>>();
        unpack.extend(mixed.iter().skip(1).step_by(2));
        assert_eq!(unpack, forward);
        let (_, paired) = Course::Matched.build(&v)?;
        assert_eq!(paired, Course::Contrast.build(&v)?.1);
        for b in &paired {
            for pair in b.chunks_exact(2) {
                assert_eq!(pair[0] ^ 4, pair[1]);
                let a = &rows[pair[0]];
                let c = &rows[pair[1]];
                let q = a.len() - 12;
                assert_eq!(a[..q], c[..q]);
                assert_ne!(a[q], c[q]);
                assert_eq!(a[q + 2], c[q + 8]);
                assert_eq!(a[q + 8], c[q + 2]);
            }
        }
        for steps in [forward, paired] {
            let mut ids = steps.into_flattened();
            ids.sort_unstable();
            assert!(ids.into_iter().eq(0..rows.len()));
        }
        Ok(())
    }
}
