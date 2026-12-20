//! Deterministic generator for initialisation and sampling.

/// SplitMix64: small, dependency-free and reproducible across runs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator starting from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 raw bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// A uniform value in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u32 << 24) as f32
    }

    /// A uniform value in `[low, high)`.
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn the_same_seed_replays_the_same_sequence() {
        let mut left = SplitMix64::new(7);
        let mut right = SplitMix64::new(7);
        let first: Vec<f32> = (0..8).map(|_| left.next_f32()).collect();
        let second: Vec<f32> = (0..8).map(|_| right.next_f32()).collect();

        assert_eq!(first, second);
        assert!(first.iter().all(|value| (0.0..1.0).contains(value)));
    }

    #[test]
    fn a_range_stays_inside_its_bounds() {
        let mut rng = SplitMix64::new(3);
        for _ in 0..64 {
            let value = rng.range(-0.5, 0.5);
            assert!((-0.5..0.5).contains(&value));
        }
    }
}
