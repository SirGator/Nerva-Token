//! Training-only histories. The main question/answer plan, vocabulary and
//! target weights are independent of this stream of unrelated text.
use super::train::{Example, shuffle};
use super::*;
use nerva_token::SplitMix64;

/// One byte offset per training question. Refuse edits inside a UTF-8
/// character, inside a merged token or on the answer side of the marker.
pub(super) fn positions(
    enc: &DialogTokenizer,
    rows: &[(String, String)],
    data: &[Example],
    limits: Option<&[usize]>,
    reader: impl BufRead,
) -> TokenResult<Vec<usize>> {
    let offsets = reader
        .lines()
        .map(|line| Ok(line?.parse::<usize>()?))
        .collect::<TokenResult<Vec<_>>>()?;
    if offsets.len() != rows.len() || data.len() != rows.len() {
        return Err("expected one background insertion point per question".into());
    }
    let mut result = Vec::with_capacity(rows.len());
    for ((((prompt, _), (seq, _)), offset), limit) in rows
        .iter()
        .zip(data)
        .zip(offsets)
        .zip(super::corpus::input_limits(rows.len(), limits)?)
    {
        let start = prompt
            .get(..offset)
            .ok_or("offset outside a UTF-8 question boundary")?;
        let prefix = enc.encode_with_merge_limit(start, limit)?;
        let mut suffix = enc.encode_with_merge_limit(&prompt[offset..], limit)?;
        suffix.push(DialogTokenizer::ANSWER);
        if !seq.starts_with(&prefix) || !seq[prefix.len()..].starts_with(&suffix) {
            return Err("offset would change the question tokenization".into());
        }
        result.push(prefix.len());
    }
    Ok(result)
}

/// Only these fields change when drawing a new batch. The documents and
/// candidate windows are rebuilt from the verified training material.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct Cursor {
    order: [usize; 8],
    cursor: usize,
    rng: SplitMix64,
}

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
    pub(super) fn hash_inputs(&self, sha: &mut sha2::Sha256) {
        use sha2::Digest;
        sha.update((self.shortest as u64).to_le_bytes());
        for doc in &self.docs {
            sha.update((doc.len() as u64).to_le_bytes());
            for &id in doc {
                sha.update((id as u64).to_le_bytes());
            }
        }
    }

    pub(super) fn cursor(&self) -> Cursor {
        Cursor {
            order: self.order,
            cursor: self.cursor,
            rng: self.rng.clone(),
        }
    }

    pub(super) fn restore(&mut self, saved: Cursor) -> TokenResult<()> {
        let mut order = saved.order;
        order.sort_unstable();
        if order != [0, 0, 0, 0, 1, 2, 3, 4] || saved.cursor >= self.order.len() {
            return Err("invalid background cursor".into());
        }
        self.order = saved.order;
        self.cursor = saved.cursor;
        self.rng = saved.rng;
        Ok(())
    }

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
    pub(super) fn augment(
        &mut self,
        seq: &mut [Vec<usize>],
        weights: &mut [Vec<u32>],
        positions: impl ExactSizeIterator<Item = usize>,
    ) -> usize {
        assert_eq!(seq.len(), positions.len());
        assert_eq!(seq.len(), weights.len());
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
        for ((q, w), offset) in seq.iter_mut().zip(weights).zip(positions) {
            let index = (self.rng.next_u64() % candidates.len() as u64) as usize;
            let (doc, start) = candidates[index];
            let start = start as usize;
            let text = &self.docs[doc as usize][start..start + size - 1];
            q.splice(offset..offset, text.iter().copied().chain([self.newline]));
            w.splice(offset..offset, std::iter::repeat_n(0, size));
        }
        seq.len() * size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shifting_only_the_inserted_span_preserves_every_original_target() -> TokenResult<()> {
        let text = "Bär lebt. Wer lebt?\n";
        let t = DialogTokenizer::train([text; 8], 64)?;
        let rows = vec![(text.trim().to_owned(), "Bär".to_owned())];
        let data = vec![t.example(&rows[0].0, &rows[0].1)?];
        let offsets = positions(
            &t,
            &rows,
            &data,
            None,
            format!("{}\n", "Bär lebt.".len()).as_bytes(),
        )?;
        for bad in ["", "2", "1", "200", "1\n2", "abc"] {
            assert!(positions(&t, &rows, &data, None, bad.as_bytes()).is_err());
        }
        let base = vec![t.example_with_prompt_limit(&rows[0].0, &rows[0].1, 0)?];
        assert_eq!(
            positions(&t, &rows, &base, Some(&[0]), "1".as_bytes())?,
            [1]
        );
        assert!(positions(&t, &rows, &base, Some(&[0]), "2".as_bytes()).is_err());
        let source = "Lange Reise durch den Norden von Europa.".repeat(3);
        let mut a = Background::new(&t, source.as_bytes(), 16, 991)?;
        let mut b = Background::new(&t, source.as_bytes(), 16, 991)?;
        for _ in 0..8 {
            let (mut front, mut w): (Vec<_>, Vec<_>) = data.iter().cloned().unzip();
            let (mut inside, mut w2) = (front.clone(), w.clone());
            let n = a.augment(&mut front, &mut w, std::iter::once(0));
            assert_eq!(n, b.augment(&mut inside, &mut w2, offsets.iter().copied()));
            assert_eq!(w, w2);
            let ix = offsets[0];
            assert_eq!(front[0][..n], inside[0][ix..ix + n]);
            inside[0].drain(ix..ix + n);
            assert_eq!(front[0][n..], inside[0]);
            assert_eq!(inside[0], data[0].0);
        }
        Ok(())
    }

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
                let n = a.augment(&mut q, &mut w, [0, 0].into_iter()) / 2;
                assert_eq!(b.augment(&mut q2, &mut w2, [0, 0].into_iter()), 2 * n);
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
