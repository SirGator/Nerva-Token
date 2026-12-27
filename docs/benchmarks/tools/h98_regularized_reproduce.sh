#!/usr/bin/env bash
# Run at the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H98 regularized $out"
export out
cargo build --locked --release --example fit_native --example fast_warmstart
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
    python -B docs/benchmarks/tools/h98_regularization.py "$out" --penalty 1e-6 --jobs 3
mkdir -p "$out/training"
printf '%s\n' 13501 13502 13503 | xargs -P "${JOBS:-3}" -n 1 sh -ec '
target/release/examples/fast_warmstart "$1" all "$out/penalty-1e-6" >"$out/training/$1-all.tsv"
' _
python3 -B docs/benchmarks/tools/h98_warmstart.py docs/benchmarks/h98-warmstart.tsv \
    --regularized "$out/training.tsv" --regularized-source "$out/training"
cmp <(cut -f1-16 "$out/training.tsv") <(cut -f1-16 docs/benchmarks/h98-regularized-training.tsv)
