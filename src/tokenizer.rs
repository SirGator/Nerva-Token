//! Character-level tokenizer.
//!
//! The vocabulary is built from the training text, so every symbol the model
//! can read or write is known before training starts. Characters outside the
//! vocabulary are rejected instead of silently mapped to a placeholder.

use std::collections::{BTreeMap, btree_map::Entry};

use crate::TokenResult;

/// Vocabulary and mapping between characters and token indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokenizer {
    symbols: Vec<char>,
    index: BTreeMap<char, usize>,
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
        Self { symbols, index }
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn symbols(&self) -> &[char] {
        &self.symbols
    }

    #[cfg(feature = "checkpoint")]
    pub(crate) fn from_symbols(symbols: Vec<char>) -> TokenResult<Self> {
        let mut index = BTreeMap::new();
        for (token, &symbol) in symbols.iter().enumerate() {
            if index.insert(symbol, token).is_some() {
                return Err("archive vocabulary contains duplicate symbols".into());
            }
        }
        Ok(Self { symbols, index })
    }

    /// Number of distinct tokens.
    pub fn vocab_size(&self) -> usize {
        self.symbols.len()
    }

    /// The character behind a token.
    pub fn symbol(&self, token: usize) -> Option<char> {
        self.symbols.get(token).copied()
    }

    /// Encodes text, rejecting characters outside the vocabulary.
    pub fn encode(&self, text: &str) -> TokenResult<Vec<usize>> {
        text.chars()
            .map(|symbol| {
                self.index
                    .get(&symbol)
                    .copied()
                    .ok_or_else(|| format!("character {symbol:?} is not in the vocabulary").into())
            })
            .collect()
    }

    /// Decodes tokens, rejecting indices outside the vocabulary.
    pub fn decode(&self, tokens: &[usize]) -> TokenResult<String> {
        tokens
            .iter()
            .map(|token| {
                self.symbol(*token)
                    .ok_or_else(|| format!("token {token} is outside the vocabulary").into())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::Tokenizer;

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
}
