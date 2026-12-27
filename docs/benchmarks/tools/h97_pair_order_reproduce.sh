#!/usr/bin/env bash
# Run from the Token repository.
set -euo pipefail
out=$(mktemp -d)
echo "H97 $out"
export out
cargo test --release --example context_pair_order --locked
cargo build --release --example context_pair_order --locked
for seed in 13501 13502 13503; do
    for arm in Shuffle Paired Split; do printf '%s %s\n' "$seed" "$arm"; done
done | xargs -P "${JOBS:-9}" -n 2 sh -ec '
    target/release/examples/context_pair_order "$1" "$2" > "$out/$1-$2.tsv"
' _
awk 'FNR==1 && NR!=1 {next} 1' "$out"/1350*.tsv > "$out/result.tsv"
python3 -B docs/benchmarks/tools/h97_pair_order.py "$out/result.tsv"
cmp "$out/result.tsv" docs/benchmarks/h97-pair-order.tsv
