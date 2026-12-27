//! H97. Keep the ungrouped permutation as input to the next epoch's shuffle.

/// Group the H94 counterfactuals by first appearance, first-seen variant first.
/// Rows 2k and 2k+1 form a pair. The input must be a complete permutation.
pub fn paired(shuffled: &[usize]) -> Vec<usize> {
    let mut seen = vec![false; shuffled.len()];
    let mut order = Vec::with_capacity(shuffled.len());
    for &i in shuffled {
        assert!(!seen[i], "duplicate input row");
        seen[i] = true;
        if !seen[i ^ 1] {
            order.extend([i, i ^ 1]);
        }
    }
    order
}
