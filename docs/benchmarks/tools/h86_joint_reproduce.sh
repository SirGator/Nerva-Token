#!/usr/bin/env bash
# All six omitted pairs use independent networks and optimizer states.
set -euo pipefail
out=$(mktemp -d)
echo "H86D $out"
export out
cargo build --locked --release --example context_generation
mkdir "$out/folds"
printf '%s\n' {12201..12210}' '{0..5} |
    xargs -P "${JOBS:-10}" -n 2 sh -ec '
        file="$out/folds/$1-$2.tsv"
        target/release/examples/context_generation "$1" --joint "$2" > "$file"
        test "$(wc -l < "$file")" -eq 577
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/folds/"*.tsv > "$out/joint.tsv"
python3 -B docs/benchmarks/tools/h86_joint.py "$out/joint.tsv"
cmp "$out/joint.tsv" docs/benchmarks/h86-joint.tsv
