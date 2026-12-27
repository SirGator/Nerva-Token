#!/usr/bin/env bash
# Run at the Token repository with NERVA at ../NERVA.
set -euo pipefail
out=$(mktemp -d)
echo "H99 $out"
export out
cargo build --locked --release --example graph_outputs
mode=("$@")
case "${1:-}" in
    --loops)
        name=loops
        arms=(b-loop b-loop0 c-loop c-loop0)
        updates=512
        ;;
    --paired)
        name=paired
        arms=(a-pair b-pair c-pair)
        updates=1024
        ;;
    "")
        name=outputs
        arms=(a a32 b b0 c c0)
        updates=1024
        ;;
    *)
        echo "Expected --loops or --paired" >&2
        exit 2
        ;;
esac
{
    for seed in 13501 13502 13503; do
        for arm in "${arms[@]}"; do printf '1000 %s %s %s\n' "$seed" "$arm" "$updates"; done
    done
    if [[ $name == outputs ]]; then
        for arm in a b c; do printf '10000 13501 %s 256\n' "$arm"; done
    fi
} | xargs -P "${JOBS:-6}" -n 4 sh -ec '
    target/release/examples/graph_outputs "$@" >"$out/$1-$2-$3.tsv"
' _
python3 -B docs/benchmarks/tools/h99_outputs.py "$out/$name.tsv" --archive "$out" "${mode[@]}"
cmp <(cut -f1-24 "$out/$name.tsv") <(cut -f1-24 "docs/benchmarks/h99-$name.tsv")
