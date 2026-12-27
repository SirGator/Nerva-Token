# H100 · Was ändert die Eingabetabelle beim ersten Trainingsschritt?

**Feste Eingaben verringern den ersten Verlustanstieg des vorkonditionierten
H98-Kopfes um 16,6 %.** Mit unverändertem Lesekopf steigt der Verlust
um 2,234 statt 2,680 Nats pro Ziel. Ein großer Teil der Verschlechterung
bleibt also erhalten, wenn sich nur Graphgewichte und Zellparameter
auf die neuen Merkmale auswirken.

[Versuchsplan](h100-protocol.md) · [Einzelwerte](h100-drift.tsv) ·
[H98-Referenz](h98-first-update.tsv) · [Programm](../../examples/fast_warmstart.rs)

## Vergleich mit demselben Lesekopf

Für jeden der drei Seeds 13501–13503 starten zwei Kopien mit denselben
1.000 Zellen, Eingaben und einem auf 256 Trainingsgeschichten angepassten
Kopf. All verwendet den [vorkonditionierten Fit](h98-protocol.md), Raw den
Fit ohne Vorkonditionierung. Beide Kopien erhalten denselben ersten
Viererbatch mit 88 Zielübergängen. Graph, Zellparameter und Lesekopf
lernen wie in H98. In der zweiten Kopie sperren wir die Eingabetabelle
im Optimierer und prüfen, dass alle 135 Token dieselben externen
Eingaben behalten.

Danach wenden wir den **ursprünglichen Kopf** auf die neuen Merkmale an.
Der Vergleich zwischen lernenden und festen Eingaben misst den Effekt
des ersten Eingabeupdates bei gemeinsam aktualisiertem Graphen. Die
nächste Spalte zeigt zusätzlich den Verlust mit aktualisiertem Kopf.
Die NLL ist der mittlere negative Logarithmus der Wahrscheinlichkeit
des richtigen Tokens in Nats pro Ziel. Pro Lauf gehen 1.408 Ziele aus
64 Validierungsgeschichten ein. Die Merkmalsänderung ist das quadratische
Mittel (RMS) der Differenzen über alle Ziele und 250 Ausgabekoordinaten.
Die Tabelle mittelt die Messwerte über die drei Seeds.

| Fit | Eingaben | NLL vorher | NLL alter Kopf | NLL neuer Kopf | RMS der Änderung |
|---|---|---:|---:|---:|---:|
| All | lernend | 1,36160 | 4,04127 | 4,09336 | 0,004400 |
| All | fest | 1,36160 | 3,59596 | 3,64433 | 0,004097 |
| Raw | lernend | 2,28783 | 2,30713 | 2,32018 | 0,004279 |
| Raw | fest | 2,28783 | 2,29865 | 2,31085 | 0,003722 |

Mit dem ursprünglichen All-Kopf senkt die Sperre die NLL je Seed um
0,42642, 0,42046 und 0,48903 Nats pro Ziel. Die mittlere Differenz von
0,44530 geteilt durch den mittleren Anstieg von 2,67967 ergibt 16,6 %.
Bei Raw beträgt die mittlere Differenz nur 0,00848. Für den Verlust
spielt also auch eine Rolle, wie empfindlich der Kopf auf geänderte
Merkmale reagiert.

Die relative Verringerung gilt für diesen einzelnen Schritt und diese
Validierung. Wechselwirkungen zwischen Eingaben und aktualisiertem Netz
sind darin enthalten. Die Messung trennt die Folgen der Kanten- und
Zellupdates untereinander nicht auf und erlaubt keine Aussage zur
langfristigen Testleistung.

## Reproduktion

Die primäre Messung verwendet die sechs gespeicherten H98-Köpfe. Für
eine Wiederholung ab dem Fit dient der folgende Bash-Aufruf im Tokenrepo.
Beim erneuten Fit stimmten alle sechs Kopfdateien bytegenau überein.
Die beiden Vergleiche prüfen die lernenden Eingaben gegen das H98-Archiv
und alle zwölf Messzeilen gegen die H100-Tabelle.

~~~bash
set -euo pipefail
out=$(mktemp -d)
cargo build --locked --release --example fit_native --example fast_warmstart
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
    python -B docs/benchmarks/tools/h98_heads.py "$out/heads" --jobs 3
mkdir -p "$out"/{trainable,frozen}
for seed in 13501 13502 13503; do
    for arm in all raw; do
        runner=(target/release/examples/fast_warmstart "$seed" "$arm" "$out/heads")
        "${runner[@]}" --first-update > "$out/trainable/$seed-$arm.tsv"
        "${runner[@]}" --first-update-fixed-input > "$out/frozen/$seed-$arm.tsv"
    done
done
cmp <(awk 'FNR>1 || NR==1' "$out"/trainable/*.tsv) \
    <(awk -F '\t' '$2!="all-slow"' docs/benchmarks/h98-first-update.tsv)
awk 'BEGIN {FS=OFS="\t"}
    NR==1 {print $1,$2,"inputs",$3,$4,$5,$6}
    FNR>1 {print $1,$2,(FILENAME ~ /\/frozen\// ? "Frozen" : "Trainable"),$3,$4,$5,$6}' \
    "$out"/{trainable,frozen}/*.tsv > "$out/drift.tsv"
cmp "$out/drift.tsv" docs/benchmarks/h100-drift.tsv
~~~
