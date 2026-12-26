# H70-C · Spätere Schreibvorgänge stören den Abruf

**Alle zehn Graphen erfüllen die Kriterien für Sofortabruf und
Interferenz.** Kein Graph erfüllt das Kriterium für eine Verbesserung
durch den längenspezifischen Lesekopf. Zwei vollständige Läufe lieferten
bytegleiche Messdateien. Die Zähler des [vorigen Versuchs](h70-intrinsic.md)
für die mehrdeutige Folge bei 1.024 Fülltokens wurden exakt reproduziert.

[Vorabplan](h70-diagnosis-protocol.md) · [840 Messzeilen](h70-diagnosis.tsv) ·
[Versuch](../../examples/key_value_recall/edge_diagnosis.rs) ·
[Prüfer](tools/h70_diagnosis_report.py)

## Wie schnell der Abruf abnimmt

Beide Bedingungen beginnen mit denselben acht intrinsisch verarbeiteten
Tokens und demselben Lesekopf. In der Kontrolle zerfällt die Spur danach
nur noch. Alle Anfragen beginnen mit zurückgesetzten Neuronen.

| Fülltokens | Intrinsisch richtig | Nur Zerfall richtig | Schreibpaare intrinsisch / 2.560 | Schreibpaare nur Zerfall / 2.560 |
|---:|---:|---:|---:|---:|
| 0 | 95,26 % | 95,60 % | 2.310 | 2.298 |
| 1 | 90,26 % | 95,60 % | 2.086 | 2.298 |
| 4 | 82,07 % | 95,59 % | 1.729 | 2.298 |
| 16 | 57,64 % | 95,58 % | 814 | 2.298 |
| 64 | 36,39 % | 95,55 % | 142 | 2.292 |
| 256 | 34,55 % | 95,04 % | 4 | 2.268 |
| 1.024 | 31,17 % | 88,58 % | 0 | 2.012 |

Jede Prozentzahl bezieht sich auf 19.200 Antworten. Bei Länge null
wird dieselbe Abfrage für beide Füllseeds mitgezählt. Pro Schreibpaar
ändert sich genau der dem abgefragten Schlüssel zugeordnete Wert.
Nur zwei korrekte Antworten zählen als Treffer. Die Zahl unabhängiger
Graphinitialisierungen beträgt zehn.

## Eingriffe bei 1.024 Fülltokens

| Zustand | Einzelabrufe / 19.200 | Abfragepaare / 19.840 | Schreibpaare / 2.560 |
|---|---:|---:|---:|
| Intrinsisch | 5.984 | 1.776 | 0 |
| Spur gelöscht | 6.784 | 1.440 | 0 |
| Nur Zerfall | 17.008 | 15.140 | 2.012 |
| Nur letztes Schreiben am Marker gesperrt | 5.872 | 1.696 | 0 |
| Längenspezifischer Lesekopf | 5.556 | 1.584 | 6 |
| Derselbe Kopf mit gelöschter Spur | 5.632 | 1.312 | 0 |

### Was in den Synapsen geschieht

Der quadratische Mittelwert der intrinsischen Spur steigt von 0,00995
auf 0,03784. Gleichzeitig fällt der Unterschied zwischen zwei Spuren
eines Schreibpaares von 0,006924 auf 0,000168. Beim reinen Zerfall
bleiben 0,003944 Unterschied erhalten. Die neuronalen Antworten auf
diese Paare unterscheiden sich am Ende um 0,0000080 gegenüber 0,000242
bei reinem Zerfall. Am letzten Messpunkt sind rund 0,00755 % der
intrinsischen Spuren am Clip. Eine flächendeckende Sättigung ist dort
nicht erkennbar.

In der geschlossenen Kontrolle gilt in reeller Arithmetik nach d
Fülltokens und Marker für den Unterschied zweier Ausgangsspuren
`Δs = ρ^(d+1) Δs₀` (NERVA_Math `f358b7d`). Bei offener Regel verändern
neue Eingaben die Spur und dadurch wiederum die nachfolgende Aktivität.

Der Fehler ist bereits nach 16 Ablenkungen deutlich, lange vor dem
zusätzlichen Reset nach 512 Fülltokens. Das Sperren des Markers allein
rettet die Langzeitaufgabe nicht. Die Daten stützen daher einen
wesentlichen Beitrag späterer Schreibvorgänge zur Interferenz.
Die Kontrolle kennt den Beginn der Ablenkung. Ob ein lokales Gatter
diese Entscheidung selbst treffen und später noch neue Inhalte
aufnehmen kann, bleibt offen. Ebenso offen bleibt, was ein anderer
Decoder aus den Restunterschieden gewinnen könnte.

## Reproduktion

Token `1291d38`, NERVA `80ffe57`, CPU, Rust 1.101.0.

```bash
set -e
cargo test --locked --release --example key_value_recall
cargo build --locked --release --example key_value_recall
mkdir -p target/h70/diagnosis
for seed in 801 809 811 821 823 827 829 839 853 857
do
  target/release/examples/key_value_recall --h70-diagnosis "$seed" > "target/h70/diagnosis/$seed.tsv"
done
python3 docs/benchmarks/tools/h70_diagnosis_report.py --combine target/h70/diagnosis/*.tsv > target/h70/diagnosis.tsv
cmp target/h70/diagnosis.tsv docs/benchmarks/h70-diagnosis.tsv
python3 docs/benchmarks/tools/h70_diagnosis_report.py target/h70/diagnosis.tsv
```

[H70-D](h70-local.md) prüft ein lernbares lokales Gatter im selben Graphen und in zwei eingefrorenen Sprachmodellen.
