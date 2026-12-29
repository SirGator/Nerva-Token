# Die Unterscheidung einzelner Silben kann die Reihenfolge verdecken

Unter einer der acht Einstellungen ergibt sich für alle drei Netze
eine besonders einfache Beschreibung. Auf allen **13.824 Antworten**
zu neuen Namen einschließlich Punkt genügt die Regel »Gleicher Anfang
und gleiche Menge an Silben ergibt den Tierwert, sonst `?.`«. Damit
gelingen alle 864 Änderungen einzelner Silben und **keine der 288
Vertauschungen hinten**. Die Regel beschreibt das beobachtete Verhalten.
Welchen Weg die Netze intern nehmen, bleibt zu klären.

## Von einer Zelle zum trainierten Graphen

Im [Einzelzellversuch](https://github.com/SirGator/NERVA/blob/04514a8/docs/research/pulse-order.md)
ist die Lücke nach einem frischen und einem um einen Schritt älteren
Puls bei kleinerem Betrag der negativen Rückkopplung größer. Das gilt
für die [isolierte Zelle unter den dort genannten Voraussetzungen](https://github.com/SirGator/NERVA_Math/blob/e5fec6e/docs/context-binding.md).
Bei zwei vertauschten Pulsen und 67 Eingabezellen steigt der quadratische
Mittelwert der Differenzen (RMS) beim Wechsel des Startwerts von −4 auf −1 von
0,00292 auf 0,01992. Dagegen messen wir für dieselbe Variation **nach
dem Lernen im vollständigen Netz** einen Rückgang von 0,00725 auf
0,00148. Reizvorgeschichte, Zellbias, gelernte Parameter und tatsächliche
Übertragung sind zu prüfen, bevor man aus dem Einzelzellversuch eine
Trainingsentscheidung ableitet.

Die [abwechselnde Übung](dialog-words-syllables.md) bleibt gleich,
einschließlich der Starts 16530–16532, der Batches, der Fragen zu 48
neuen Namen und der direkten neuronalen Ausgaben. Variiert werden die
Startwerte `r, i` im gemeinsamen Update `sigmoid(r·h + i·x − 0,5)`
oder die Takte je Token T. Nach dem letzten Eingabesymbol folgen
3−T stille Schritte. Die erste Entscheidung liegt damit immer drei
Takte ab Beginn dieses Symbols. Das Netz lernt die Koeffizienten,
Zellparameter und Synapsengewichte. Die Struktur bleibt fest.

| r | i | T | Passend /288 | Andere korrekt /13.536 | Austausch /864 | Beide bei Tausch hinten /288 | RMS Eingang | RMS Kern |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −4 | 8 | 1 | 285 | 11.793 | 602 | 0 | 0,00725 | 0,05505 |
| −2 | 8 | 1 | 288 | 12.802 | 641 | 0 | 0,00341 | 0,05597 |
| −1 | 8 | 1 | 288 | 12.672 | 576 | 0 | 0,00148 | 0,04907 |
| −6 | 8 | 1 | 288 | 13.248 | 864 | 0 | 0,00099 | 0,06201 |
| −4 | 4 | 1 | 287 | 3.703 | 180 | 0 | 0,00624 | 0,03078 |
| −1 | 4 | 1 | 288 | 12.672 | 576 | 0 | 0,00110 | 0,04106 |
| −4 | 8 | 2 | 288 | 13.146 | 818 | 0 | 0,00371 | 0,08929 |
| −4 | 8 | 3 | 288 | 12.434 | 496 | 14 | 0,00251 | 0,06609 |

RMS ist hier der Median der paarweisen Abstände unmittelbar nach
`Ein Zaluko` gegenüber `Ein Zakolu` und den entsprechenden anderen
Namen. Für »beide« müssen bei identischer Frage der richtige Wert mit
Punkt und nach geänderter Definition `?.` entstehen. Bei drei Takten
gelingen auf bekannten Namen 19/432 solcher Paare. Löschen der schnellen
synaptischen Spuren nach der Definition reduziert auf neuen Namen
14/288 richtige Paare schon beim ersten Ausgabezeichen auf 0/288.
Kein Graph löst für einen neuen Namen alle 96 Fälle. Die 24 Netze bilden
eine explorative Suche mit abhängigen Beispielen. Die separate
[Änderung der Lernfolge](dialog-words-suffix.md) wirkt hier interessanter.

## Reproduktion und Aufwand

[Freie Antworten](dialog-words/kinetics.json.gz) ·
[Verläufe und Löschversuche](dialog-words/kinetics-paths.json.gz)

~~~sh
p=docs/benchmarks/tools
root=docs/benchmarks/dialog-words
python3 -B "$p/dialog_word_kinetics.py" "$root/kinetics.json.gz" --prior "$root/word-order.json.gz"
python3 -B "$p/dialog_word_order_paths.py" "$root/kinetics.json.gz" "$root/kinetics-paths.json.gz"

cargo build --locked --release --features checkpoint --example neural_dialog
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$p/dialog_word_kinetics.py" "$root/kinetics.json.gz" --train "$root/kinetics" --binary "$bin" --jobs 4
python3 -B "$p/dialog_word_order_paths.py" "$root/kinetics.json.gz" "$root/kinetics-paths.json.gz" --root "$root/kinetics" --binary "$bin" --jobs 2
~~~

Die Referenz prüft zusätzlich alle drei Modellsummen, Lernkurven
(ohne Laufzeit) und alle Antworten der vier Messpunkte gegen `mix`.
Je Netz 166 Zellen, 3.801 Kanten, 3.816 Updates à 24 Beispiele,
183.168 Ziele, 2.514.744·T + 91.584·(3−T) Takte im Training.
Insgesamt 6.806,77 CPU-s Training, 639,68 CPU-s Antworten, 0,66 CPU-s
Einfrieren, 99,53 CPU-s Diagnose. Maximaler RSS pro Prozess 208.212 KiB.
Die Taktvarianten benötigen unterschiedlich viel Rechenzeit.
