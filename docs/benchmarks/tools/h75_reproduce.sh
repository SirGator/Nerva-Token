#!/usr/bin/env bash
# Run from the repository root. Text runs are optional and use existing local data.
set -euo pipefail
out=$(mktemp -d)
export out
echo "H75–H81 $out"
tools=docs/benchmarks/tools
cargo build --locked --release --example trajectory --features checkpoint
combine_and_compare() {
    awk 'FNR==1 && NR!=1 {next} 1' "$out/$1/"*.tsv > "$out/$1.tsv"
    cmp "$out/$1.tsv" "docs/benchmarks/h75-$1.tsv"
}
for mode in recall recall-matched
do
    export mode
    mkdir "$out/$mode"
    printf '%s\n' {10101..10110} | xargs -P 10 -n 1 sh -ec '
        target/release/examples/trajectory "$mode" "$1" > "$out/$mode/$1.tsv"' _
    combine_and_compare "$mode"
    python3 -B "$tools/h75_report.py" "$out/$mode.tsv"
done
# Time is machine-dependent and excluded from bytewise comparisons.
target/release/examples/trajectory cost 10101 > "$out/cost.tsv"
if [[ -z "${CORPUS:-}${MODEL37:-}${MODEL91:-}" ]]; then
    echo "Set CORPUS, MODEL37 and MODEL91 to include the book runs."
    exit 0
fi
: "${CORPUS:?}" "${MODEL37:?}" "${MODEL91:?}"
mkdir "$out"/{books,books-matched,fit}
for seed in 37 91
do
    archive="MODEL$seed"
    model="${!archive}"
    for mode in books books-matched
    do
        for book in 16 55
        do
            target/release/examples/trajectory "$mode" "$model" "$CORPUS/pg$book.txt" \
                "$seed" "$book" > "$out/$mode/$seed-$book.tsv"
        done
    done
    target/release/examples/trajectory fit "$model" "$CORPUS" "$seed" > "$out/fit/$seed.tsv"
done
for mode in books books-matched fit
do
    combine_and_compare "$mode"
done
python3 -B "$tools/h75_report.py" "$out/recall.tsv" "$out/books.tsv"
python3 -B "$tools/h75_report.py" "$out/recall-matched.tsv" "$out/books-matched.tsv"
python3 -B "$tools/h75_fit_report.py" "$out/fit.tsv"
