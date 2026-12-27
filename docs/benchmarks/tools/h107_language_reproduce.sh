#!/usr/bin/env bash
# Run from Nerva-Token with a sibling NERVA checkout and the H101 books.
set -euo pipefail
export LC_ALL=C
export H107_CORPUS=${H107_CORPUS:-../../Messungen/token-text/gutenberg-prose}
(
    cd "$H107_CORPUS"
    sha256sum --check <<'HASHES'
01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e  pg11.raw
e40a38f5da841f9fb6acc557355c447b7c2ccb56a208caf5fcf2b05081f14d42  pg12.raw
969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75  pg55.raw
HASHES
)
cargo build --locked --release --example neural_training
export h107_out
h107_out=$(mktemp -d)
cp target/release/examples/neural_training "$h107_out/run"
for h107_seed in 13501 13502 13503; do
    for h107_arm in rest-0 rest-16; do
        printf '%s %s %s\n' "$h107_seed" "$h107_arm" stories
        printf '%s %s %s\n' "$h107_seed" "$h107_arm" books
    done
    for h107_arm in focus-0 focus-16; do
        printf '%s %s %s\n' "$h107_seed" "$h107_arm" stories
    done
done | xargs -P "${H107_JOBS:-6}" -n 3 bash -ec '
    h107_args=("$@")
    if [[ $3 == books ]]; then h107_args+=("$H107_CORPUS"); fi
    "$h107_out/run" "${h107_args[@]}" > "$h107_out/$3-$1-$2.tsv"
' _
awk 'FNR!=1 || NR==1' "$h107_out"/*.tsv > "$h107_out/all.tsv"
cmp <(cut -f1-29 "$h107_out/all.tsv") <(cut -f1-29 docs/benchmarks/h107-language.tsv)
printf '%s\n' "$h107_out/all.tsv"
