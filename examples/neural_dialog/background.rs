//! Training-only histories. The main question/answer plan, vocabulary and
//! target weights are independent of this stream of unrelated text.
#[cfg(test)]
use super::train::Example;
use super::train::shuffle;
use super::*;
use nerva_token::SplitMix64;

pub(super) struct Background {
    docs: Vec<Vec<usize>>,
    starts: [Vec<(u32, u32)>; 4],
    newline: usize,
    shortest: usize,
    order: [usize; 8],
    cursor: usize,
    rng: SplitMix64,
}

impl Background {
    pub(super) fn new(
        enc: &DialogTokenizer,
        reader: impl BufRead,
        cap: usize,
        seed: u64,
    ) -> TokenResult<Self> {
        if cap < 16 || !cap.is_multiple_of(8) {
            return Err("background needs a token cap >=16 and divisible by 8".into());
        }
        let [newline] = enc.encode("\n")?[..] else {
            return Err("background separator is not one token".into());
        };
        let mut this = Self {
            docs: vec![],
            starts: Default::default(),
            newline,
            shortest: cap / 8,
            order: [0, 0, 0, 0, 1, 2, 3, 4],
            cursor: 0,
            rng: SplitMix64::new(seed ^ 0x9183_6f27_98e1_ea03),
        };
        // Byte fallback may split a single character over several neural
        // ports. Only sample contiguous slices with valid UTF-8 at both ends.
        let mut boundary = vec![None; enc.tokenizer().vocab_size()];
        for line in reader.lines() {
            let ids = enc.encode(&line?)?;
            let mut valid = Vec::with_capacity(ids.len() + 1);
            for &id in &ids {
                let b = match boundary[id] {
                    Some(v) => v,
                    None => {
                        let v = enc.decode_bytes(&[id])?[0] & 0xc0 != 0x80;
                        boundary[id] = Some(v);
                        v
                    }
                };
                valid.push(b);
            }
            valid.push(true);
            let doc = u32::try_from(this.docs.len())?;
            for k in 0..4 {
                let text = (this.shortest << k) - 1;
                if text > ids.len() {
                    continue;
                }
                for start in 0..=ids.len() - text {
                    if valid[start] && valid[start + text] {
                        this.starts[k].push((doc, u32::try_from(start)?));
                    }
                }
            }
            this.docs.push(ids);
        }
        if this.starts.iter().any(|group| group.is_empty()) {
            return Err("no valid UTF-8 background window for a requested length".into());
        }
        Ok(this)
    }

    /// Keep a common length within a batch. For any eight aligned updates,
    /// four use clean examples and one uses each of the four prefix lengths.
    pub(super) fn augment(&mut self, seq: &mut [Vec<usize>], weights: &mut [Vec<u32>]) -> usize {
        if self.cursor == 0 {
            shuffle(&mut self.rng, &mut self.order);
        }
        let slot = self.order[self.cursor];
        self.cursor = (self.cursor + 1) % self.order.len();
        if slot == 0 {
            return 0;
        }
        let size = self.shortest << (slot - 1);
        let candidates = &self.starts[slot - 1];
        for (q, w) in seq.iter_mut().zip(weights) {
            let index = (self.rng.next_u64() % candidates.len() as u64) as usize;
            let (doc, start) = candidates[index];
            let start = start as usize;
            let text = &self.docs[doc as usize][start..start + size - 1];
            q.splice(..0, text.iter().copied().chain([self.newline]));
            w.splice(..0, std::iter::repeat_n(0, size));
        }
        seq.len() * size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_targets_valid_boundaries_and_complete_cycles() -> TokenResult<()> {
        for merges in [0, 16] {
            let text = "Örtlich übrig 🌳 im schönen Tal, üben alle eifrig heute!\nMehr Straßen.\n"
                .repeat(4);
            let t = DialogTokenizer::train([text.as_str()], merges)?;
            for cap in [0, 8, 15, 17, 64] {
                assert!(Background::new(&t, "x\n".as_bytes(), cap, 1).is_err());
            }
            let mut a = Background::new(&t, text.as_bytes(), 32, 99)?;
            let mut b = Background::new(&t, text.as_bytes(), 32, 99)?;
            let examples: Vec<Example> =
                vec![t.example("Wort?", "Öl")?, t.example("Wie spät?", "Früh")?];
            let mut lens = vec![];
            for _ in 0..8 {
                let (mut q, mut w): (Vec<_>, Vec<_>) = examples.iter().cloned().unzip();
                let (mut q2, mut w2) = (q.clone(), w.clone());
                let n = a.augment(&mut q, &mut w) / 2;
                assert_eq!(b.augment(&mut q2, &mut w2), 2 * n);
                assert_eq!(q2, q);
                assert_eq!(w2, w);
                lens.push(n);
                for i in 0..examples.len() {
                    assert_eq!(q[i][n..], examples[i].0);
                    assert_eq!(w[i][n..], examples[i].1);
                    assert!(w[i][..n].iter().all(|&x| x == 0));
                    if n != 0 {
                        let prefix = String::from_utf8(t.decode_bytes(&q[i][..n])?)?;
                        assert!(prefix.ends_with('\n'));
                        assert!(text.contains(&prefix[..prefix.len() - 1]));
                    }
                }
            }
            lens.sort();
            assert_eq!(lens, [0, 0, 0, 0, 4, 8, 16, 32]);
        }
        Ok(())
    }
}
