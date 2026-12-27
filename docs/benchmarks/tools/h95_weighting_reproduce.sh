#!/usr/bin/env bash
# Run from the Token repository. Reuse the main run for each fitted endpoint.
set -euo pipefail
out=$(mktemp -d)
echo "H95 $out"
export out
mkdir -p "$out/raw" "$out/endpoint" "$out/readout" "$out/normalized" "$out/normalized-endpoint"
cargo build --locked --release --example fast_language --example fast_verb_readout
for seed in 13501 13502 13503; do
    for weight in 1 8 32; do
        for arm in fast no-write; do printf '%s %s %s %s %s\n' 1000 "$seed" "$arm" "$weight" 1024; done
    done
    printf '%s %s %s %s %s\n' 10000 "$seed" fast 1 256 10000 "$seed" fast 32 256 10000 "$seed" no-write 32 256
done | xargs -P "${JOBS:-9}" -n 5 bash -ec '
prefix="$out/raw/$1-$2-$3-$4"
probe=()
if [[ $1 == 1000 && $3 == fast && ($4 == 1 || $4 == 32) ]]; then
    probe=(--ridge)
fi
target/release/examples/fast_language "$1" "$2" "$3" "$5" 4 64 0 "$4" "${probe[@]}" >"$prefix.tsv" 2>"$prefix.log"
if [[ ${#probe[@]} != 0 ]]; then
    ln -s "$prefix.tsv" "$out/endpoint/$2-$4.tsv"
    ln -s "$prefix.log" "$out/endpoint/$2-$4.log"
fi
' _
printf '%s\n' 13501 13502 13503 | xargs -P 3 -n 1 sh -ec '
target/release/examples/fast_verb_readout "$1" >"$out/readout/$1.tsv"
target/release/examples/fast_verb_readout "$1" --native-normalized >"$out/normalized/$1.tsv"
prefix="$out/normalized-endpoint/$1-1"
target/release/examples/fast_language 1000 "$1" fast 1024 4 64 0 1 --ridge-normalized >"$prefix.tsv" 2>"$prefix.log"
' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/readout/"*.tsv > "$out/h95-readout.tsv"
awk 'FNR==1 && NR!=1 {next} 1' "$out/normalized/"*.tsv > "$out/h95-normalized-readout.tsv"
python3 -B docs/benchmarks/tools/h95_weighting.py "$out" --assemble "$out/raw" \
    --endpoint "$out/endpoint" --normalized "$out/normalized-endpoint"
cmp <(cut -f1-13 "$out/h95-weighted.tsv") <(cut -f1-13 docs/benchmarks/h95-weighted.tsv)
for table in h95-pairs h95-readout h95-trained-readout h95-normalized-readout h95-trained-normalized-readout; do
    cmp "$out/$table.tsv" "docs/benchmarks/$table.tsv"
done
