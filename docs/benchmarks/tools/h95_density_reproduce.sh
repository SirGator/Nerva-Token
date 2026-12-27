#!/usr/bin/env bash
# The exact contours of each contrast are audited before comparing the TSV.
set -euo pipefail
out=$(mktemp -d)
echo "H95 density $out"
export out
cargo build --locked --release --example context_density
for neurons in 128 1000; do
    export neurons
    end=13505
    if [[ $neurons == 1000 ]]; then end=13503; fi
    for ((seed=13501; seed<=end; seed++)); do
        printf '%s\n' "$seed Sparse" "$seed Dense"
    done | xargs -P "${JOBS:-5}" -n 2 sh -ec '
        target/release/examples/context_density "$neurons" "$1" "$2" > "$out/$neurons-$1-$2.tsv"
    ' _
done
awk 'FNR==1 && NR!=1 {next} 1' "$out"/128-*.tsv "$out"/1000-*.tsv > "$out/result.tsv"
python3 -B docs/benchmarks/tools/h95_density.py "$out/result.tsv"
cmp "$out/result.tsv" docs/benchmarks/h95-density.tsv
