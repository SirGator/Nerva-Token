#!/usr/bin/env bash
# Run from the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H84 $out"
export out
cargo build --locked --release --example trajectory --features checkpoint
mkdir "$out/reactivate"
printf '%s\n' {12101..12110} |
    xargs -P "${JOBS:-10}" -n 1 sh -ec '
        target/release/examples/trajectory reactivate "$1" > "$out/reactivate/$1.tsv"
        test "$(wc -l < "$out/reactivate/$1.tsv")" -eq 93
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/reactivate/"*.tsv > "$out/reactivate.tsv"
python3 -B docs/benchmarks/tools/h84_report.py "$out/reactivate.tsv"
cmp "$out/reactivate.tsv" docs/benchmarks/h84.tsv
mkdir "$out/drive"
printf '%s\n' {12101..12110}' '{Rest,Late,Tonic} |
    xargs -P "${JOBS:-10}" -n 2 sh -ec '
        target/release/examples/trajectory reactivate-drive "$1" "$2" > "$out/drive/$1-$2.tsv"
        test "$(wc -l < "$out/drive/$1-$2.tsv")" -eq 43
    ' _
awk 'FNR==1 && NR!=1 {next} 1' "$out/drive/"*.tsv > "$out/drive.tsv"
python3 -B docs/benchmarks/tools/h84_drive.py "$out/drive.tsv" --main "$out/reactivate.tsv"
cmp "$out/drive.tsv" docs/benchmarks/h84-drive.tsv
