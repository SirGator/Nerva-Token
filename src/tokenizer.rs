//! Character vocabulary with optional learned byte-pair merges over characters.

use std::collections::{BTreeMap, btree_map::Entry};

use crate::TokenResult;

mod dialog;
pub use dialog::DialogTokenizer;

/// Ordered character vocabulary and optional subword merge rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokenizer {
    symbols: Vec<char>,
    index: BTreeMap<char, usize>,
    merges: Vec<(usize, usize)>,
}

impl Tokenizer {
    /// Builds the vocabulary from every distinct character of `text`.
    pub fn from_text(text: &str) -> Self {
        let mut index = BTreeMap::new();
        let mut symbols = Vec::new();
        for symbol in text.chars() {
            if let Entry::Vacant(slot) = index.entry(symbol) {
                slot.insert(symbols.len());
                symbols.push(symbol);
            }
        }
        Self {
            symbols,
            index,
            merges: Vec::new(),
        }
    }

    /// Learn up to `max_merges` frequent adjacent token pairs from separate documents.
    /// Ties prefer the lexicographically smallest pair of token IDs.
    pub fn train_bpe(
        alphabet: &str,
        documents: &[impl AsRef<str>],
        max_merges: usize,
    ) -> TokenResult<Self> {
        let mut tokenizer = Self::from_text(alphabet);
        let mut sequences = documents
            .iter()
            .map(|document| tokenizer.encode(document.as_ref()))
            .collect::<TokenResult<Vec<_>>>()?;
        let mut dense = tokenizer
            .vocab_size()
            .checked_add(max_merges)
            .and_then(DensePairCounts::new);
        for _ in 0..max_merges {
            let pair = match &mut dense {
                Some(counts) => counts.most_frequent(&sequences),
                None => most_frequent_sparse(&sequences),
            };
            let Some(pair) = pair else {
                break;
            };
            let token = tokenizer.vocab_size();
            tokenizer.add_merge(pair)?;
            for sequence in &mut sequences {
                apply_merge(sequence, pair, token);
            }
        }
        Ok(tokenizer)
    }

    fn add_merge(&mut self, pair: (usize, usize)) -> TokenResult<()> {
        let next = self.vocab_size();
        if pair.0 >= next || pair.1 >= next {
            return Err("merge rule refers to an unknown or later token".into());
        }
        self.merges.push(pair);
        Ok(())
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn merges(&self) -> &[(usize, usize)] {
        &self.merges
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn symbols(&self) -> &[char] {
        &self.symbols
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn from_symbols(
        symbols: Vec<char>,
        merges: Vec<(usize, usize)>,
    ) -> TokenResult<Self> {
        let mut index = BTreeMap::new();
        for (token, &symbol) in symbols.iter().enumerate() {
            if index.insert(symbol, token).is_some() {
                return Err("archive vocabulary contains duplicate symbols".into());
            }
        }
        let mut tokenizer = Self {
            symbols,
            index,
            merges: Vec::new(),
        };
        let mut seen = std::collections::BTreeSet::new();
        for pair in merges {
            if !seen.insert(pair) {
                return Err("archive vocabulary contains duplicate merge rules".into());
            }
            tokenizer.add_merge(pair)?;
        }
        Ok(tokenizer)
    }

    /// Number of distinct tokens.
    pub fn vocab_size(&self) -> usize {
        self.symbols.len() + self.merges.len()
    }

    /// Number of learned pairs, which can be below the requested merge limit.
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    /// The character behind a base token, if present.
    pub fn symbol(&self, token: usize) -> Option<char> {
        self.symbols.get(token).copied()
    }

    pub(crate) fn leading_symbol(&self, mut token: usize) -> Option<char> {
        while let Some(index) = token.checked_sub(self.symbols.len()) {
            token = self.merges.get(index)?.0;
        }
        self.symbol(token)
    }

    /// Encodes text, rejecting characters outside the vocabulary.
    pub fn encode(&self, text: &str) -> TokenResult<Vec<usize>> {
        self.encode_with_merge_limit(text, self.merges.len())
    }

    /// Use a prefix of the learned BPE rules without changing any token IDs.
    /// Zero emits the base symbols and limits above the rule count use all rules.
    /// All results decode with this same tokenizer.
    pub fn encode_with_merge_limit(&self, text: &str, limit: usize) -> TokenResult<Vec<usize>> {
        let mut tokens: Vec<usize> =
            text.chars()
                .map(|symbol| {
                    self.index.get(&symbol).copied().ok_or_else(|| {
                        format!("character {symbol:?} is not in the vocabulary").into()
                    })
                })
                .collect::<TokenResult<_>>()?;
        for (index, &pair) in self.merges.iter().take(limit).enumerate() {
            apply_merge(&mut tokens, pair, self.symbols.len() + index);
        }
        Ok(tokens)
    }

    /// Decodes tokens, rejecting indices outside the vocabulary.
    pub fn decode(&self, tokens: &[usize]) -> TokenResult<String> {
        let mut text = String::new();
        let mut pending = Vec::new();
        for &token in tokens {
            pending.push(token);
            while let Some(piece) = pending.pop() {
                if let Some(symbol) = self.symbol(piece) {
                    text.push(symbol);
                } else if let Some(&(left, right)) = self.merges.get(piece - self.symbols.len()) {
                    pending.push(right);
                    pending.push(left);
                } else {
                    return Err(format!("token {token} is outside the vocabulary").into());
                }
            }
        }
        Ok(text)
    }
}

// Keep the direct-index table bounded and use sparse counts for larger vocabularies.
struct DensePairCounts {
    width: usize,
    counts: Vec<usize>,
    touched: Vec<usize>,
}

impl DensePairCounts {
    fn new(width: usize) -> Option<Self> {
        (width <= 4096).then(|| Self {
            width,
            counts: vec![0; width * width],
            touched: Vec::new(),
        })
    }

    fn most_frequent(&mut self, sequences: &[Vec<usize>]) -> Option<(usize, usize)> {
        for sequence in sequences {
            for pair in sequence.windows(2) {
                let key = pair[0] * self.width + pair[1];
                let count = &mut self.counts[key];
                if *count == 0 {
                    self.touched.push(key);
                }
                *count += 1;
            }
        }
        let mut best = None;
        let mut max_count = 1;
        for key in self.touched.drain(..) {
            let count = std::mem::take(&mut self.counts[key]);
            if count > max_count || (count == max_count && best.is_some_and(|best| key < best)) {
                max_count = count;
                best = Some(key);
            }
        }
        best.map(|key| (key / self.width, key % self.width))
    }
}

fn most_frequent_sparse(sequences: &[Vec<usize>]) -> Option<(usize, usize)> {
    let mut frequencies = BTreeMap::new();
    for sequence in sequences {
        for pair in sequence.windows(2) {
            *frequencies.entry((pair[0], pair[1])).or_insert(0usize) += 1;
        }
    }
    frequencies
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(pair, _)| pair)
}

fn apply_merge(tokens: &mut Vec<usize>, pair: (usize, usize), merged: usize) {
    let mut read = 0;
    let mut write = 0;
    while read < tokens.len() {
        if tokens.get(read..read + 2) == Some(&[pair.0, pair.1]) {
            tokens[write] = merged;
            read += 2;
        } else {
            tokens[write] = tokens[read];
            read += 1;
        }
        write += 1;
    }
    tokens.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::{DensePairCounts, Tokenizer, most_frequent_sparse};

    #[test]
    fn encoding_and_decoding_round_trip() {
        let tokenizer = Tokenizer::from_text("aba cab");
        let tokens = tokenizer.encode("cab").expect("known characters");

        assert_eq!(tokens.len(), 3);
        assert_eq!(tokenizer.decode(&tokens).expect("known tokens"), "cab");
    }

    #[test]
    fn unknown_characters_and_tokens_are_rejected() {
        let tokenizer = Tokenizer::from_text("ab");

        assert!(tokenizer.encode("ax").is_err());
        assert!(tokenizer.decode(&[2]).is_err());
    }

    #[test]
    fn bpe_merges_are_deterministic_and_do_not_cross_documents() {
        let documents = ["abab", "abab"];
        let tokenizer = Tokenizer::train_bpe("ab", &documents, 4).unwrap();
        assert_eq!(tokenizer.vocab_size(), 4);
        assert_eq!(tokenizer.encode("abab").unwrap(), [3]);
        assert_eq!(tokenizer.decode(&[3, 0]).unwrap(), "ababa");
        assert_eq!(tokenizer.symbol(3), None);
        let separated = Tokenizer::train_bpe("ab", &["a", "b", "a", "b"], 4).unwrap();
        assert_eq!(separated.vocab_size(), 2);
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn archived_merges_reject_cycles_and_duplicate_rules() {
        assert!(Tokenizer::from_symbols(vec!['a'], vec![(0, 1)]).is_err());
        assert!(Tokenizer::from_symbols(vec!['a'], vec![(0, 0), (0, 0)]).is_err());
    }

    #[test]
    fn bounded_dense_pair_count_replays_sparse_ties_and_clears_previous_counts() {
        let documents = ["bc bc abc", "abc cabc", "a a", "bbaa"];
        let dense = Tokenizer::train_bpe("abc ", &documents, 24).unwrap();
        let sparse = Tokenizer::train_bpe("abc ", &documents, 4096).unwrap();
        assert_eq!(dense, sparse);
        let mut counts = DensePairCounts::new(4).unwrap();
        for sequences in [vec![vec![2, 1, 2, 1], vec![0, 3, 0, 3]], vec![vec![2, 1]]] {
            assert_eq!(
                counts.most_frequent(&sequences),
                most_frequent_sparse(&sequences)
            );
        }
    }

    #[test]
    fn shorter_encodings_share_the_full_vocabulary() {
        let t = Tokenizer::train_bpe("abö", &["ababö"; 4], 20).unwrap();
        let size = t.vocab_size();
        for m in 0..=size {
            let ids = t.encode_with_merge_limit("ababö", m).unwrap();
            assert!(ids.iter().all(|i| *i < 3 + m));
            assert_eq!(t.decode(&ids).unwrap(), "ababö");
            assert_eq!(t.vocab_size(), size);
        }
        assert_eq!(
            t.encode_with_merge_limit("ababö", 0).unwrap(),
            [0, 1, 0, 1, 2]
        );
        assert_eq!(t.encode_with_merge_limit("ababö", 1).unwrap(), [3, 3, 2]);
        assert_eq!(
            t.encode_with_merge_limit("ababö", usize::MAX).unwrap(),
            t.encode("ababö").unwrap()
        );
        assert!(t.encode_with_merge_limit("aZ", 0).is_err());
    }

    #[test]
    fn bpe_merges_nonoverlapping_pairs_left_to_right() {
        let tokenizer = Tokenizer::train_bpe("a", &["aaaaa"], 1).unwrap();
        assert_eq!(tokenizer.encode("aaaaa").unwrap(), [1, 1, 0]);
        assert_eq!(tokenizer.decode(&[1, 1, 0]).unwrap(), "aaaaa");
    }
}
