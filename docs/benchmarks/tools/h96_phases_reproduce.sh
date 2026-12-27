#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H96 $out"
export out
cargo build --locked --release --example fast_phases
for seed in 13501 13502 13503; do
    for arm in fixed scheduled local plastic; do printf '%s %s\n' "$seed" "$arm"; done
done | xargs -P "${JOBS:-6}" -n 2 sh -ec '
prefix="$out/1000-$1-$2"
target/release/examples/fast_phases 1000 "$1" "$2" 1024 128 4 64 >"$prefix.tsv" 2>"$prefix.log"
' _
printf '%s\n' scheduled plastic | xargs -P 2 -n 1 sh -ec '
prefix="$out/10000-13501-$1"
target/release/examples/fast_phases 10000 13501 "$1" 256 32 4 24 >"$prefix.tsv" 2>"$prefix.log"
' _
(
    ulimit -c 0
    ulimit -v 39845888
    target/release/examples/fast_phases 999999 13501 plastic 3 1 1 1 \
        >"$out/999999-13501-plastic.tsv" 2>"$out/999999-13501-plastic.log"
)
python3 -B docs/benchmarks/tools/h96_phases.py "$out/phases.tsv" --archive "$out"
cmp <(cut -f1-18 "$out/phases.tsv") <(cut -f1-18 docs/benchmarks/h96-phases.tsv)
