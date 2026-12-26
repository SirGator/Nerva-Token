# H70-E · Alte Zuordnungen bleiben zu oft bestehen

**Kein einziger der zehn Graphen erfüllt eines der beiden Kriterien.**
Bei sofortiger Änderung gelingt der vollständige Wechsel mit dem
gelernten Gatter in 2.054 von 19.200 Fällen (10,70 %). Nach 16
Fülltokens gelingt er in 177 Fällen (0,92 %).

[Vorabplan](h70-update-protocol.md) · [240 Messzeilen](h70-update.tsv) ·
[Versuch](../../examples/key_value_recall/edge_revision.rs) ·
[Prüfer](tools/h70_update_report.py)

## Wie oft gelingt die gesamte Aufgabe?

Das Netz soll einen Wert ersetzen und die drei anderen behalten.
Ein Treffer verlangt alle vier richtigen Antworten vor der Änderung
und danach alle vier Antworten in **beiden** Varianten mit je einem
anderen neuen Wert. Das ergibt zwölf richtige Antworten für einen
vollständigen Treffer.

| Fülltokens vor Änderung | Regel | Vorher alle richtig | Vollständig richtig | Anteil an allen Fällen | Anteil bei vorher korrektem Abruf |
|---:|---|---:|---:|---:|---:|
| 0 | Bisherige Regel | 15.856 | 4.872 | 25,38 % | 30,73 % |
| 0 | Gelernt | 15.592 | 2.054 | 10,70 % | 13,17 % |
| 0 | Ohne Spurenmerkmale | 18.632 | 5.798 | 30,20 % | 31,12 % |
| 16 | Bisherige Regel | 1.172 | 199 | 1,04 % | 16,98 % |
| 16 | Gelernt | 6.628 | 177 | 0,92 % | 2,67 % |
| 16 | Ohne Spurenmerkmale | 4.020 | 625 | 3,26 % | 15,55 % |
| 64 | Bisherige Regel | 160 | 0 | 0,00 % | 0,00 % |
| 64 | Gelernt | 2.608 | 7 | 0,04 % | 0,27 % |
| 64 | Ohne Spurenmerkmale | 760 | 4 | 0,02 % | 0,53 % |

Je Zeile gibt es 19.200 Fälle. Vier Fälle teilen ein Präfix, bei Länge
null wiederholen beide Füllseeds dasselbe Experiment. Nach dem Löschen
der Spur gelingt bei keiner Länge ein vollständiger Treffer. Die
Füllstrecke enthält nur Schlüssel. Das unterscheidet sie vom gemischten
Strom in [H70-D](h70-local.md).

## Wohin verschwindet die Änderung?

Bei unmittelbarer Revision ergeben die 38.400 einzelnen
Änderungsversuche folgende Aufteilung.

| Regel | Neuer Wert | Alter Wert | Dritter Wert | Übrige Antworten richtig / 115.200 |
|---|---:|---:|---:|---:|
| Bisherige Regel | 21.920 | 16.166 | 314 | 107.614 |
| Gelernt | 11.220 | 26.746 | 434 | 108.606 |
| Ohne Spurenmerkmale | 19.578 | 18.708 | 114 | 113.526 |

Mit dem gelernten Gatter gibt das Netz in 69,65 % dieser Einzelversuche
den alten Wert zurück. Gleichzeitig bleiben 94,28 % der übrigen Antworten
korrekt. Nach 16 Fülltokens sind vor der Änderung mehr Belegungen
vollständig abrufbar als mit der bisherigen Regel. Der Vorteil
verschwindet, sobald die neue Zuordnung erforderlich ist.

Die Regel aus D wurde auf die Bewahrung früher Informationen angepasst.
Ihr positiver Koeffizient für gleichgerichtete Evidenz passt zum
beobachteten Verhalten. Ein einzelner lokaler Vorzeichenvergleich
entscheidet jedoch nicht, ob eine Zuordnung fachlich veraltet ist.
Die Kontrollregel ohne direkte Spurenmerkmale hat ihren eigenen
Lesekopf. Das Experiment trennt daher nicht alle Ursachen innerhalb
von Gatter, Netzantwort und Lesekopf.

Der nächste aussagekräftige Vergleich wäre, dieselbe Architektur auf
Behalten und Ersetzen gemeinsam anzupassen und zuvor festzulegen, wann
eine spätere Zuordnung verbindlich ist. Ein Kontrollversuch mit nur
neu trainiertem Lesekopf könnte dessen Anteil am Fehler eingrenzen.

## Reproduktion

Token `c3ab8d4`, NERVA `1f69b1f`, CPU, Rust 1.101.0. Mit diesem Stand
wurden die Messdateien aus C, D und E bytegleich reproduziert.

```bash
set -e
cargo build --locked --release --example key_value_recall
mkdir -p target/h70/update
for seed in 801 809 811 821 823 827 829 839 853 857
do
  target/release/examples/key_value_recall --h70-update "$seed" -3 12 0 8 > "target/h70/update/$seed.tsv"
done
python3 docs/benchmarks/tools/h70_update_report.py --combine target/h70/update/*.tsv > target/h70/update.tsv
cmp target/h70/update.tsv docs/benchmarks/h70-update.tsv
python3 docs/benchmarks/tools/h70_update_report.py target/h70/update.tsv
```
