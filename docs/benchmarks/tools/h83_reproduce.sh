#!/usr/bin/env bash
# Run from the Token repository, with the NERVA framework at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H83 $out"
export out
cargo build --locked --release --example trajectory --features checkpoint
modes=(forecast forecast-probe forecast-decode forecast-intervene)
for mode in "${modes[@]}"; do
    mkdir "$out/$mode"
    printf '%s\n' "$mode "{11401..11410}
done |
    xargs -P "${JOBS:-10}" -n 2 sh -ec '
        target/release/examples/trajectory "$1" "$2" > "$out/$1/$2.tsv"
        expected=17
        if [ "$1" = forecast-probe ]; then expected=4; fi
        if [ "$1" = forecast-decode ]; then expected=10; fi
        if [ "$1" = forecast-intervene ]; then expected=169; fi
        test "$(wc -l < "$out/$1/$2.tsv")" -eq "$expected"
    ' _
for mode in "${modes[@]}"; do
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$mode/"*.tsv > "$out/$mode.tsv"
done
tools=docs/benchmarks/tools
python3 -B "$tools/h83_report.py" "$out/forecast.tsv" --probe "$out/forecast-probe.tsv"
python3 -B "$tools/h83_decode.py" "$out/forecast-decode.tsv"
python3 -B "$tools/h83_intervention.py" "$out/forecast-intervene.tsv" --decode "$out/forecast-decode.tsv"
cmp "$out/forecast.tsv" docs/benchmarks/h83.tsv
cmp "$out/forecast-probe.tsv" docs/benchmarks/h83-probe.tsv
cmp "$out/forecast-decode.tsv" docs/benchmarks/h83-decode.tsv
cmp "$out/forecast-intervene.tsv" docs/benchmarks/h83-intervention.tsv
