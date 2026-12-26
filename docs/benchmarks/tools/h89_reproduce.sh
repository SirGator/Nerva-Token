#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H89 $out"
export out
cargo build --locked --release --example context_generation
{
    printf '1000 %s\n' {12901..12903}
    for seed in {12901..12910}; do
        printf '128 %s\n256 %s\n' "$seed" "$seed"
    done
} | xargs -P "${JOBS:-6}" -n 2 sh -ec '
    binary=target/release/examples/context_generation
    "$binary" "$2" --selection "$1" > "$out/$1-$2.tsv"
    if test "$1" = 1000; then
        "$binary" "$2" --selection-dose > "$out/dose-$2.tsv"
    fi
' _
awk 'FNR==1 && NR!=1 {next} 1' "$out"/128-*.tsv "$out"/256-*.tsv "$out"/1000-*.tsv > "$out/h89.tsv"
awk 'FNR==1 && NR!=1 {next} 1' "$out"/dose-*.tsv > "$out/h89-dose.tsv"
python3 -B docs/benchmarks/tools/h89_report.py "$out/h89.tsv" --dose "$out/h89-dose.tsv"
cmp "$out/h89.tsv" docs/benchmarks/h89.tsv
cmp "$out/h89-dose.tsv" docs/benchmarks/h89-dose.tsv
