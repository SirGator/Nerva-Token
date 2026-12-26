#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H85 $out"
export out
cargo build --locked --release --example context_generation
printf '%s\n' {12201..12210} |
    xargs -P "${JOBS:-10}" -n 1 sh -ec '
        target/release/examples/context_generation "$1" > "$out/$1.tsv"
        test "$(wc -l < "$out/$1.tsv")" -eq 2191
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/"*.tsv > "$out.tsv"
python3 -B docs/benchmarks/tools/h85_report.py "$out.tsv"
cmp "$out.tsv" docs/benchmarks/h85.tsv
