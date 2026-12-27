#!/usr/bin/env bash
# Resource smoke tests. Requires Linux process accounting and sufficient RAM.
set -euo pipefail
cargo build --locked --release --example graph_output_scale
out=$(mktemp -d)
echo "H99 scale $out"
(
    ulimit -c 0
    ulimit -v 29360128
    for arm in a b c; do
        target/release/examples/graph_output_scale 1000000 4 135 "$arm" train >"$out/1000000-135-$arm.tsv"
    done
    for arm in a b c; do
        target/release/examples/graph_output_scale 1000000 4 32768 "$arm" score >"$out/1000000-32768-$arm.tsv"
    done
    for arm in a b c; do
        target/release/examples/graph_output_scale 65536 4 32768 "$arm" score >"$out/65536-$arm.tsv"
    done
)
awk 'FNR!=1 || NR==1' "$out"/1000000-*.tsv "$out"/65536-*.tsv >"$out/scale.tsv"
cmp <(cut -f1-9 "$out/scale.tsv") <(cut -f1-9 docs/benchmarks/h99-scale.tsv)
cat "$out/scale.tsv"
