#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H86 $out"
export out
cargo build --locked --release --example context_generation
mkdir "$out/grid"
printf '%s\n' {12201..12210}' '{256,128}' '{Fast,Predict,Mirror} |
    xargs -P "${JOBS:-10}" -n 3 sh -ec '
        file="$out/grid/$1-$2-$3.tsv"
        target/release/examples/context_generation "$1" --grid "$2" "$3" > "$file"
        test "$(wc -l < "$file")" -eq 1729
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/grid/"*.tsv > "$out/grid.tsv"
python3 -B docs/benchmarks/tools/h86_report.py "$out/grid.tsv"
cmp "$out/grid.tsv" docs/benchmarks/h86.tsv
