const MAX_BYTES: usize = 32 * 1024 * 1024;

#[cfg(feature = "cuda")]
pub(super) const MAX_CUDA_ROWS: usize = 32;

#[cfg(feature = "cuda-replay-forward-batches")]
#[derive(Default)]
pub(super) struct ForwardRows {
    pub(super) features: Vec<f32>,
    pub(super) targets: Vec<(usize, usize, usize)>,
    pub(super) deltas: Vec<f32>,
}

/// Stores output gradients with the normalized inputs that produced them.
/// Replay can share a gradient only if the corresponding inputs match bit-for-bit.
pub(super) struct HeadDeltas {
    width: usize,
    vocabulary: usize,
    limit: usize,
    readouts: Vec<f32>,
    deltas: Vec<f32>,
}

impl HeadDeltas {
    pub(super) fn new(width: usize, vocabulary: usize, tokens: usize) -> Self {
        let limit = tokens.min(MAX_BYTES / size_of::<f32>() / width.saturating_add(vocabulary));
        Self {
            width,
            vocabulary,
            limit: limit * width,
            readouts: Vec::with_capacity(limit * width),
            deltas: Vec::with_capacity(limit * vocabulary),
        }
    }

    pub(super) fn has_space(&self) -> bool {
        self.readouts.len() < self.limit
    }

    pub(super) fn push(&mut self, readout: &[f32], delta: &[f32]) {
        debug_assert!(self.has_space());
        debug_assert_eq!(readout.len(), self.width);
        debug_assert_eq!(delta.len(), self.vocabulary);
        self.readouts.extend_from_slice(readout);
        self.deltas.extend_from_slice(delta);
    }

    pub(super) fn matching_delta(&self, index: usize, readout: &[f32]) -> Option<&[f32]> {
        if index >= self.readouts.len() / self.width || readout.len() != self.width {
            return None;
        }
        let cached = &self.readouts[index * self.width..(index + 1) * self.width];
        cached
            .iter()
            .zip(readout)
            .all(|(cached, replay)| cached.to_bits() == replay.to_bits())
            .then(|| &self.deltas[index * self.vocabulary..(index + 1) * self.vocabulary])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_cache_requires_identical_bits_and_keeps_a_fixed_byte_cap() {
        let mut cache = HeadDeltas::new(2, 3, 1);
        cache.push(&[-0.0, 3.0], &[0.2, 0.4, -0.6]);
        assert_eq!(
            cache.matching_delta(0, &[-0.0, 3.0]),
            Some([0.2, 0.4, -0.6].as_slice())
        );
        assert_eq!(cache.matching_delta(0, &[0.0, 3.0]), None);
        assert_eq!(cache.matching_delta(0, &[-0.0, 3.1]), None);
        assert_eq!(cache.matching_delta(1, &[-0.0, 3.0]), None);
        assert!(!cache.has_space());
        let bounded = HeadDeltas::new(12065, 4096, 131_072);
        assert!(
            (bounded.readouts.capacity() + bounded.deltas.capacity()) * size_of::<f32>()
                <= MAX_BYTES
        );
        assert!(bounded.limit < 131_072 * bounded.width);
    }
}
