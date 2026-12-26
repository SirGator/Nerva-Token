#!/usr/bin/env bash
# Run from the Token repository, with the NERVA framework at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H83 $out"
export out
cargo build --locked --release --example trajectory --features checkpoint
mkdir "$out/forecast" "$out/forecast-probe" "$out/forecast-decode"
printf '%s\n' {forecast,forecast-probe,forecast-decode}' '{11401..11410} |
    xargs -P "${JOBS:-10}" -n 2 sh -ec '
        target/release/examples/trajectory "$1" "$2" > "$out/$1/$2.tsv"
        expected=17
        if [ "$1" = forecast-probe ]; then expected=4; fi
        if [ "$1" = forecast-decode ]; then expected=10; fi
        test "$(wc -l < "$out/$1/$2.tsv")" -eq "$expected"
    ' _
for mode in forecast forecast-probe forecast-decode; do
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$mode/"*.tsv > "$out/$mode.tsv"
done
tools=docs/benchmarks/tools
python3 -B "$tools/h83_report.py" "$out/forecast.tsv" --probe "$out/forecast-probe.tsv"
python3 -B "$tools/h83_decode.py" "$out/forecast-decode.tsv"
cmp "$out/forecast.tsv" docs/benchmarks/h83.tsv
cmp "$out/forecast-probe.tsv" docs/benchmarks/h83-probe.tsv
cmp "$out/forecast-decode.tsv" docs/benchmarks/h83-decode.tsv
