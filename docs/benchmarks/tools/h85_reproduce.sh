#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H85 $out"
export out
cargo build --locked --release --example context_generation
mkdir "$out/main" "$out/transfer"
printf '%s\n' {12201..12210} |
    xargs -P "${JOBS:-10}" -n 1 sh -ec '
        target/release/examples/context_generation "$1" > "$out/main/$1.tsv"
        test "$(wc -l < "$out/main/$1.tsv")" -eq 2191
        target/release/examples/context_generation "$1" --transfer > "$out/transfer/$1.tsv"
        test "$(wc -l < "$out/transfer/$1.tsv")" -eq 1729
    ' _
for run in main transfer; do
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$run/"*.tsv > "$out/$run.tsv"
done
python3 -B docs/benchmarks/tools/h85_report.py "$out/main.tsv"
python3 -B docs/benchmarks/tools/h85_transfer.py "$out/transfer.tsv" --main "$out/main.tsv"
cmp "$out/main.tsv" docs/benchmarks/h85.tsv
cmp "$out/transfer.tsv" docs/benchmarks/h85-transfer.tsv
