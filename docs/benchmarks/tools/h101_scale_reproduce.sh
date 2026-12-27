#!/usr/bin/env bash
# Linux scale smoke. The optional CUDA group requires the tested device.
set -euo pipefail
out=$(mktemp -d)
echo "H101 scale $out"
if [[ ${1:-} == --cuda ]]; then
    cargo build --locked --release --example neural_token_scale --features cuda
    for mode in fixed cuda cuda-compact; do
        target/release/examples/neural_token_scale 1024 135 16 "$mode" >"$out/$mode.tsv"
    done
    awk 'FNR!=1 || NR==1' "$out/fixed.tsv" "$out/cuda.tsv" "$out/cuda-compact.tsv" >"$out/gpu.tsv"
    cmp <(cut -f1-13 "$out/gpu.tsv") <(cut -f1-13 docs/benchmarks/h101-cuda.tsv)
    cat "$out/gpu.tsv"
else
    cargo build --locked --release --example neural_token_scale
    (
        ulimit -c 0
        ulimit -v 29360128
        target/release/examples/neural_token_scale 1000000 32768 4 phased >"$out/cpu.tsv"
    )
    cmp <(cut -f1-13 "$out/cpu.tsv") <(cut -f1-13 docs/benchmarks/h101-scale.tsv)
    cat "$out/cpu.tsv"
fi
