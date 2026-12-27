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
    Four,
    FourPairs,
    FourJoint,
    FourSharp,
    FourStrong,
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
            "four" => Self::Four,
            "four-pairs" => Self::FourPairs,
            "four-joint" => Self::FourJoint,
            "four-sharp" => Self::FourSharp,
            "four-strong" => Self::FourStrong,
            _ => return None,
        })
    }

    pub(super) fn square_loss(self) -> Option<(u32, f32)> {
        match self {
            Self::FourJoint => Some((32, 1.)),
            Self::FourSharp => Some((32, 0.1)),
            Self::FourStrong => Some((320, 0.1)),
            _ => None,
        }
    }

    pub(super) fn build(self, v: &[String]) -> TokenResult<(Vec<Vec<usize>>, Vec<Batch>)> {
        let mut rows = data::crossed(v);
        let n = rows.len();
        if n != BATCH * EPOCHS * UPDATES {
            return Err("unmatched binding curriculum".into());
        }
        let four = matches!(self, Self::Four | Self::FourPairs) || self.square_loss().is_some();
        if four {
            let mut groups = Vec::with_capacity(n);
            for (i, t) in rows.iter().enumerate().filter(|(i, _)| i & 12 == 0) {
                let b = &rows[i ^ 4];
                groups.push(t.clone());
                groups.push(b.clone());
                for mut changed in [t.clone(), b.clone()] {
                    changed.swap(2, 8);
                    changed.swap(data::VERBS[0], data::VERBS[1]);
                    groups.push(changed);
                }
            }
            assert_eq!(groups.len(), n);
            rows = groups;
        }
        let mut brief = rows.clone();
        shorten(&mut brief);
        rows.extend(brief);
        let mut rng = SplitMix64::new(14700);
        let mut section = |short: bool| -> Vec<Batch> {
            let start = if short { n } else { 0 };
            if four {
                let mut ids: Vec<_> = (start..start + n).step_by(BATCH).collect();
                data::shuffle(&mut rng, &mut ids);
                ids.into_iter()
                    .map(|j| std::array::from_fn(|i| j + i))
                    .collect()
            } else if matches!(self, Self::Matched | Self::Contrast) {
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
    fn four_way_courses_preserve_the_scene_and_only_cross_place_and_query() -> TokenResult<()> {
        let v = data::vocabulary();
        let (rows, batches) = Course::Four.build(&v)?;
        for arm in [
            Course::FourPairs,
            Course::FourJoint,
            Course::FourSharp,
            Course::FourStrong,
        ] {
            assert_eq!(arm.build(&v)?, (rows.clone(), batches.clone()));
        }
        let mut equal = 0;
        for (i, batch) in batches.iter().enumerate() {
            let [x, y, u, w] = batch.map(|j| &rows[j]);
            let p = x.len() - 10;
            assert_eq!(x.len(), if i < 1536 { 26 } else { 32 });
            assert_eq!(v[x[2]], "Tor");
            assert_eq!(v[x[8]], "Bach");
            assert_eq!(v[x[p - 2]], "Tor");
            assert_eq!(v[y[p - 2]], "Bach");
            assert_eq!(x[..p - 2], y[..p - 2]);
            assert_eq!(x[p], y[p + 6]);
            assert_eq!(y[p], x[p + 6]);
            for (original, rev) in [(x, u), (y, w)] {
                let mut expected = original.clone();
                expected.swap(2, 8);
                expected.swap(p, p + 6);
                assert_eq!(&expected, rev);
            }
            equal += usize::from(x[p] == y[p]);
        }
        assert_eq!(equal, 384);
        let mut ids = batches.into_flattened();
        ids.sort_unstable();
        assert!(ids.into_iter().eq(0..rows.len()));
        Ok(())
    }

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
