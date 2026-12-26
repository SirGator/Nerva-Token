#!/usr/bin/env bash
# Paired input energy/readout controls and replication on fresh inputs.
set -euo pipefail
out=$(mktemp -d)
echo "H86-controls $out"
export out
cargo build --locked --release --example context_generation
mkdir "$out/width" "$out/replica"
printf '%s\n' {12201..12210} |
    xargs -P "${JOBS:-10}" -n 1 sh -ec '
        target/release/examples/context_generation "$1" --width > "$out/width/$1.tsv"
        test "$(wc -l < "$out/width/$1.tsv")" -eq 1153
        seed=$(( $1 + 100 ))
        target/release/examples/context_generation "$seed" --replica > "$out/replica/$seed.tsv"
        test "$(wc -l < "$out/replica/$seed.tsv")" -eq 577
    ' _
for run in width replica; do
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$run/"*.tsv > "$out/$run.tsv"
done
python3 -B docs/benchmarks/tools/h86_controls.py "$out/width.tsv" "$out/replica.tsv" --baseline docs/benchmarks/h86.tsv
cmp "$out/width.tsv" docs/benchmarks/h86-width.tsv
cmp "$out/replica.tsv" docs/benchmarks/h86-replica.tsv
