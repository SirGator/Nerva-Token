#!/usr/bin/env bash
# Run at the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H98 $out"
export out
cargo build --locked --release --example fit_native --example fast_warmstart
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
    python -B docs/benchmarks/tools/h98_heads.py "$out/heads" --jobs 3
mkdir -p "$out/warm" "$out/first"
for seed in 13501 13502 13503; do
    for arm in random raw all all-slow; do printf '%s %s\n' "$seed" "$arm"; done
done | xargs -P "${JOBS:-6}" -n 2 sh -ec '
target/release/examples/fast_warmstart "$1" "$2" "$out/heads" >"$out/warm/$1-$2.tsv"
' _
for seed in 13501 13502 13503; do
    for arm in raw all all-slow; do printf '%s %s\n' "$seed" "$arm"; done
done | xargs -P "${JOBS:-6}" -n 2 sh -ec '
target/release/examples/fast_warmstart "$1" "$2" "$out/heads" --first-update >"$out/first/$1-$2.tsv"
' _
awk 'FNR!=1 || NR==1' "$out"/first/*.tsv >"$out/first.tsv"
python3 -B docs/benchmarks/tools/h98_warmstart.py "$out/warm.tsv" --archive "$out/warm" --cost "$out/heads/fit.tsv"
cmp <(cut -f1-16 "$out/warm.tsv") <(cut -f1-16 docs/benchmarks/h98-warmstart.tsv)
cmp <(cut -f1-6 "$out/heads/fit.tsv") <(cut -f1-6 docs/benchmarks/h98-fit.tsv)
cmp "$out/first.tsv" docs/benchmarks/h98-first-update.tsv
