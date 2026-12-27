#!/usr/bin/env bash
# Run from the Token repository.
set -euo pipefail
out=$(mktemp -d)
echo "H98 curriculum $out"
export out
cargo test --release --example context_curriculum --locked
cargo build --release --example context_curriculum --locked
for seed in 13501 13502 13503; do
    for arm in Constant Early Late; do printf '%s %s\n' "$seed" "$arm"; done
done | xargs -P "${JOBS:-9}" -n 2 sh -ec '
    target/release/examples/context_curriculum "$1" "$2" > "$out/$1-$2.tsv"
' _
awk 'FNR==1 && NR!=1 {next} 1' "$out"/1350*.tsv > "$out/result.tsv"
python3 -B docs/benchmarks/tools/h98_curriculum.py "$out/result.tsv"
cmp "$out/result.tsv" docs/benchmarks/h98-curriculum.tsv
