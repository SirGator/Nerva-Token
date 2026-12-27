#!/usr/bin/env bash
# Run at the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H100 $out"
export out
cargo build --locked --release --example token_inputs
if [[ ${1:-} == --combo ]]; then
    name=interfaces
    chosen=$(python3 -B docs/benchmarks/tools/h100_inputs.py docs/benchmarks/h100-inputs.tsv --select)
    modes=(--combo "$chosen")
    for seed in 13501 13502 13503; do
        printf '1000 %s %s 1024\n' "$seed" "$chosen+out" "$seed" "$chosen+pair"
    done >"$out/runs"
else
    name=inputs
    modes=()
    {
        for seed in 13501 13502 13503; do
            for arm in a b b-unit c d e f; do printf '1000 %s %s 1024\n' "$seed" "$arm"; done
        done
        printf '1000 13501 %s 1024\n' d-high f-high
        printf '10000 13501 %s 128\n' a b c
    } >"$out/runs"
fi
xargs -P "${JOBS:-6}" -n 4 sh -ec '
target/release/examples/token_inputs "$@" >"$out/$1-$2-$3.tsv"
' _ <"$out/runs"
python3 -B docs/benchmarks/tools/h100_inputs.py "$out/$name.tsv" --archive "$out" "${modes[@]}"
cmp <(cut -f1-26 "$out/$name.tsv") <(cut -f1-26 "docs/benchmarks/h100-$name.tsv")
