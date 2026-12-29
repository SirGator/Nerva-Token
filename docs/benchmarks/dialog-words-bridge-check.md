# Welche Übung hilft bei einer neuen Kombination?

**1.556 von 2.640** ungeübten Gruppen gelingen mit verteilter Wiederholung,
**171** mit denselben Übungen in einem Block. Die Differenz von 1.385
Gruppen entspricht 52,46 Prozentpunkten. In 16 von 20 neuen Starts gibt
es einen Vorteil, in zwei Gleichstand und in zwei einen Nachteil.
Das [vorab festgelegte Hauptkriterium](dialog-words-bridge-protocol.md)
ist erfüllt. Die strengere Anforderung an die Zuverlässigkeit bleibt offen.

## Was muss der Graph lernen?

In `ABM|CDN?AB` trägt AB den Hinweis M und CD den Hinweis N. Der Graph
soll die zum angefragten Namen gehörende Ziffer und einen Punkt
erzeugen. Die Bedeutung von M und N ist in zwei Lernwelten vertauscht.
Je Welt trainieren wir einen eigenen Graphen. Beide sehen dieselben
Eingaben. In der Prüfung sind beide Namen neu, einschließlich ihrer
umgekehrten Schreibweise. Eine Gruppe zählt nur bei **16 richtigen
Antworten** auf alle vier Belegungen, beide Fragen und beide Lernwelten.

Die [Entwicklungsstudie](dialog-words-bridge.md) bezeichnet die
Grundübung mit X/Y für beide Namen als K. Bei L trägt nur der erste,
bei R nur der zweite Name einen der neuen Hinweise M/N. Bei T tragen
beide einen dieser Hinweise. Nur die letzte Kontrolle übt T.

## Ergebnisse auf je 2.640 neuen Gruppen

| Training nach der gemeinsamen ersten Hälfte | K | L | R | T | T-Fragen in beiden Welten / 21.120 | Starts ab 100/132 in T |
|---|---:|---:|---:|---:|---:|---:|
| Nur L und R | 7 | 2.515 | 2.522 | 94 | 13.433 | 0 |
| 204 K-Batches zuerst | 53 | 2.530 | 2.515 | 171 | 14.798 | 0 |
| 204 K-Batches verteilt | 2.490 | 2.513 | 2.506 | 1.556 | 18.982 | 10 |
| Dieselben Batches zufällig gemischt | 2.480 | 2.499 | 2.524 | 1.575 | 19.060 | 10 |
| K, L, R und T geübt | 2.447 | 2.452 | 2.465 | 2.445 | 20.758 | 20 |

* **Primär** waren mindestens 660 zusätzliche vollständige Gruppen und
  14 bessere Starts gegenüber dem Block gefordert. Auch der Erhalt von
  L und R übertrifft jeweils die Schwelle von 2.376.
* **Sekundär** gewinnt verteilte Wiederholung gegenüber dem Training
  ausschließlich mit L und R um 1.462 T-Gruppen bei 17 besseren Starts,
  drei Gleichständen und keinem schlechteren Start. Dabei ändert sich
  auch die Verteilung der Lernbeispiele.
* **Zuverlässigkeit** verlangt in mindestens 16 Starts je 100 von 132
  vollständige T-Gruppen. Nur bei direkter Übung von T gelingt das.
  Mit verteilter Wiederholung reichen die Einzelwerte von 0 bis 130.
  Drei der 20 Starts lösen keine einzige Gruppe vollständig.

Bei der verteilten Folge stimmen 40.026 von 42.240 Einzelantworten in T.
Trotzdem erfüllen nur 58,94 % der Gruppen alle Bedingungen. Mit zufällig
gemischten Batches ist das Ergebnis ähnlich. Ein besonderer Vorteil
eines exakt periodischen Takts ist hier nicht belegt. Der Blockvergleich
verändert sowohl die Abstände zwischen Wiederholungen als auch den
Zeitpunkt der letzten Wiederholung. Diese Einflüsse bleiben zu trennen.

## Kontrolle und Aufwand

[Antworten, Prüfsummen und Lernverläufe](dialog-words/bridge-check.json.gz)
der Starts 16728 bis 16747. Pro Start fünf Folgen in zwei Welten, insgesamt
200 Graphen. Die Prüfung rekonstruiert alle Lerntexte. Sie vergleicht die
Prüfsummen der ersten vier Zwischenstände, die Multimenge der Batches
sowie die Reihenfolge innerhalb der Teilfolgen bei Block und Verteilung.

Je Graph 62 Zellen, 1.149 Synapsen, 4.896 Updates, 117.504 Folgen,
235.008 Zielzeichen, 1.292.544 Übergänge und 1.527.552 Takte.
Insgesamt 6.985,61 CPU-s Training, 3.221,66 CPU-s Prüfung und
4,22 CPU-s Export. Höchster RSS je Prozess 118.616 KiB, bis zu
drei Läufe gleichzeitig. Die Aufgabe misst die Übertragung innerhalb
dieser Grammatik. Allgemeine Sprachleistung lässt sich daraus nicht ableiten.

~~~sh
tool=docs/benchmarks/tools/dialog_word_category_check.py
python3 -B "$tool" docs/benchmarks/dialog-words/bridge-check.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tool" "$root/check.json.gz" --binary target/release/examples/neural_dialog \
  --train "$root/run" --jobs 3
~~~
