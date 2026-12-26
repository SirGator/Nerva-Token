#!/usr/bin/env bash
# From the Token repository with NERVA next to it. No external data.
set -euo pipefail
out=$(mktemp -d)
echo "H82 $out"
export out
tools=docs/benchmarks/tools
cargo build --locked --release --example trajectory --features checkpoint
for mode in local readout
do
    export mode
    mkdir "$out/$mode"
    cells=(00 01 08 09 10)
    if [[ "$mode" == local ]]; then
        cells+=(02 03 04 05 06 07)
    fi
    for cell in "${cells[@]}"; do
        printf '%s\n' "$cell"-{11101..11110}
    done | xargs -P "${JOBS:-12}" -n 1 sh -ec '
        target/release/examples/trajectory "$mode" "${1#*-}" "${1%-*}" > "$out/$mode/$1.tsv"' _
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$mode/"*.tsv > "$out/$mode.tsv"
done
# The first 18 fields are the independently archived spacing control.
cut -f 1-18 "$out/readout.tsv" > "$out/spacing.tsv"
cmp "$out/local.tsv" docs/benchmarks/h82.tsv
cmp "$out/spacing.tsv" docs/benchmarks/h82-spacing.tsv
cmp "$out/readout.tsv" docs/benchmarks/h82-readout.tsv
python3 -B "$tools/h82_report.py" "$out/local.tsv"
python3 -B "$tools/h82_spacing_report.py" "$out/spacing.tsv" \
    --main "$out/local.tsv" --readout "$out/readout.tsv"
