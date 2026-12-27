#!/usr/bin/env bash
# Run from the repository root with sibling NERVA and the specified raw books.
set -euo pipefail
export LC_ALL=C
export CORPUS=${CORPUS:-../../Messungen/token-text/gutenberg-prose}
(
    cd "$CORPUS"
    sha256sum --check <<'HASHES'
01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e  pg11.raw
e40a38f5da841f9fb6acc557355c447b7c2ccb56a208caf5fcf2b05081f14d42  pg12.raw
969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75  pg55.raw
HASHES
)
cargo build --release --locked --example neural_training
export out
out=$(mktemp -d)
echo "H101 rows in $out"
cp target/release/examples/neural_training "$out/run"
"$out/run" --frequencies "$CORPUS" > "$out/frequencies.tsv"
cmp "$out/frequencies.tsv" docs/benchmarks/h101-frequencies.tsv
for arm in bias matrix direct fixed; do
    for data in stories books; do
        for seed in 13501 13502 13503; do
            echo "$seed $arm $data"
        done
    done
done | xargs -P "${JOBS:-6}" -n 3 bash -ec '
    dir=()
    if [[ $3 == books ]]; then dir=("$CORPUS"); fi
    "$out/run" "$@" "${dir[@]}" > "$out/$3-$2-$1.tsv"
' _
awk 'FNR!=1 || NR==1' "$out"/*-bias-*.tsv > "$out/bias.tsv"
awk 'FNR!=1 || NR==1' "$out"/*-{direct,fixed,matrix}-*.tsv > "$out/training.tsv"
for name in training bias; do
    cmp <(cut -f1-29 "$out/$name.tsv") <(cut -f1-29 "docs/benchmarks/h101-$name.tsv")
done
python3 -B docs/benchmarks/tools/h101_training.py "$out/training.tsv" --bias "$out/bias.tsv"
