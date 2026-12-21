use nerva_token::SplitMix64;

pub const VOCABULARY: usize = 4;
pub const COPY_WIDTH: usize = 4;
pub const SPLIT_SEED: u64 = 20261220;

pub fn shuffled_copy_sequences(delay: usize) -> Vec<Vec<usize>> {
    let samples = 3_usize.pow(COPY_WIDTH as u32);
    let mut sequences = Vec::with_capacity(samples);
    for mut id in 0..samples {
        let payload = std::array::from_fn::<_, COPY_WIDTH, _>(|_| {
            let symbol = id % 3;
            id /= 3;
            symbol
        });
        let mut sequence = payload.to_vec();
        sequence.extend(std::iter::repeat_n(3, delay + 1));
        sequence.extend(payload);
        sequences.push(sequence);
    }
    let mut rng = SplitMix64::new(SPLIT_SEED);
    for index in (1..sequences.len()).rev() {
        let swap = (rng.next_u64() % (index as u64 + 1)) as usize;
        sequences.swap(index, swap);
    }
    sequences
}
