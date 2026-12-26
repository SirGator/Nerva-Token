#!/usr/bin/env bash
# Run all six independent folds per seed in an isolated output directory.
set -euo pipefail
out=$(mktemp -d)
echo "H88 $out"
export out
cargo build --locked --release --example context_generation
mkdir "$out/folds"
printf '%s\n' {12801..12810}' '{0..5} |
    xargs -P "${JOBS:-6}" -n 2 sh -ec '
        file="$out/folds/$1-$2.tsv"
        target/release/examples/context_generation "$1" --organization "$2" > "$file"
        test "$(wc -l < "$file")" -eq 961
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/folds/"*.tsv > "$out/h88.tsv"
python3 -B docs/benchmarks/tools/h88_report.py "$out/h88.tsv"
cmp "$out/h88.tsv" docs/benchmarks/h88.tsv
