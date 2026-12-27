#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H97 $out"
export out
cargo build --locked --release --example fast_paired
{
    for seed in 13501 13502 13503; do
        for mode in fast no-write; do
            for weight in 0 16 64; do
                printf '1000 %s %s %s 1024\n' "$seed" "$mode" "$weight"
            done
        done
    done
    printf '10000 13501 fast %s 256\n' 0 64
} | xargs -P "${JOBS:-6}" -n 5 sh -ec '
prefix="$out/$1-$2-$3-$4"
target/release/examples/fast_paired "$@" >"$prefix.tsv" 2>"$prefix.log"
' _
python3 -B docs/benchmarks/tools/h97_paired.py "$out/paired.tsv" --archive "$out"
cmp <(cut -f1-17 "$out/paired.tsv") <(cut -f1-17 docs/benchmarks/h97-paired.tsv)
