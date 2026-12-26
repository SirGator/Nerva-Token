#!/usr/bin/env bash
# Run from the Token repository. The large process uses a separate RAM budget.
set -euo pipefail
out=$(mktemp -d)
echo "H94 $out"
export out
cargo build --locked --release --example fast_language
if [[ ${1:-} == --long ]]; then
    for seed in 13411 13412 13413; do
        for arm in fast no-write; do printf '%s %s\n' "$seed" "$arm"; done
    done | xargs -P "${JOBS:-6}" -n 2 sh -ec '
        prefix="$out/$1-$2"
        target/release/examples/fast_language 1000 "$1" "$2" 1024 4 24 32 >"$prefix.tsv" 2>"$prefix.log"
    ' _
    awk 'FNR==1 && NR!=1 {next} 1' "$out/"*.tsv > "$out/long.tsv"
    python3 -B docs/benchmarks/tools/h94_training.py "$out/long.tsv" --long
    cmp <(cut -f1-12 "$out/long.tsv" | sort) \
        <(cut -f1-12 docs/benchmarks/h94-long.tsv | sort)
    exit
fi
for width in 1000 10000; do
    for seed in 13401 13402 13403; do
        for arm in fast no-write; do printf '%s %s %s\n' "$width" "$seed" "$arm"; done
    done
done | xargs -P "${JOBS:-6}" -n 3 sh -ec '
    prefix="$out/$1-$2-$3"
    target/release/examples/fast_language "$1" "$2" "$3" 128 4 24 >"$prefix.tsv" 2>"$prefix.log"
' _
(
    ulimit -c 0
    ulimit -v 33554432
    target/release/examples/fast_language 1000000 13401 fast 4 1 2 \
        >"$out/1000000-13401-fast.tsv" 2>"$out/1000000-13401-fast.log"
)
awk 'FNR==1 && NR!=1 {next} 1' "$out/"*.tsv > "$out/training.tsv"
python3 -B docs/benchmarks/tools/h94_training.py "$out/training.tsv"
# Timing and process peaks change on each run.
cmp <(cut -f1-12 "$out/training.tsv" | sort) \
    <(cut -f1-12 docs/benchmarks/h94-training.tsv | sort)
