# Mehr Übung und ein breiterer Kern bei später Wortwahl

**Mit 64 statt 32 inneren Zellen gelingen 2.354 statt 741 vollständige
neue Gruppen.** Die Verbesserung beträgt 1.613 Gruppen und tritt bei
allen vier Starts auf. Die [vorab festgelegte relative Grenze](dialog-words-serial-rehearsal-protocol.md)
ist damit erreicht. Für das absolute Ziel genügen auch 64 Kernzellen
in diesem Versuch noch nicht. Wir verlangten mindestens 3.540 neue
und 5.664 geübte Gruppen sowie mindestens 708 neue bei drei Starts.

Jedes Netz liest zwei Wörter und danach eine Ziffer, beispielsweise
`ABC|DEF1` oder `ABC|DEF2`. Die erste Ziffer steht für das erste
Wort und die zweite Ziffer für das zweite. Eine Gruppe zählt nur,
wenn beide Aufträge bei beiden Wortreihenfolgen vollständig gelingen,
einschließlich Punkt. Die 60 ungeübten Wörter bestehen aus denselben
Buchstaben wie die 60 geübten. Es werden getrennte Paare innerhalb
der beiden Mengen geprüft.

## Was nach 18.880 Updates gelingt

| Plan | 17035 | 17036 | 17037 | 17038 | Neu / 7.080 | Geübt / 7.080 |
|---|---:|---:|---:|---:|---:|---:|
| `feedback` | 184 | 178 | 229 | 150 | 741 | 1.339 |
| `cue-separate` | 676 | 65 | 22 | 127 | 890 | 1.693 |
| `plastic` | 638 | 111 | 14 | 11 | 774 | 1.304 |
| `wide` | 650 | 502 | 1.041 | 161 | 2.354 | 4.654 |

Bei `feedback` steigen die neuen Gruppen mit längerer Übung von
67 auf 741. Der Mehrertrag von 674 unterschreitet die Schwelle
von 708 knapp. Die vier früheren Stände von `feedback` und
`cue-separate` wurden mit allen Gewichten und Ausgaben identisch
reproduziert. Die zusätzlichen Vergleiche der Aufträge und die
strukturelle Entwicklung verbessern das Endergebnis jeweils nur
beim ersten Start gegenüber `feedback`. Beim breiteren Kern liegt
der Zuwachs je nach Start zwischen 11 und 812 Gruppen.

| Plan | Erstes Wort / 14.160 | Zweites Wort / 14.160 | Beide bei gleicher Reihenfolge / 14.160 | Beide unterschiedlichen Anfangsbuchstaben / 12.000 |
|---|---:|---:|---:|---:|
| `feedback` | 7.920 | 7.278 | 3.968 | 5.053 |
| `cue-separate` | 6.197 | 7.153 | 3.692 | 5.608 |
| `plastic` | 6.023 | 6.205 | 3.243 | 4.780 |
| `wide` | 11.097 | 9.351 | 7.477 | 6.756 |

Einzelne Wörter sind leichter als die vollständige Bindung beider
Aufträge in beiden Reihenfolgen. Bei `wide` stimmen schon 78,4 Prozent
der ersten Wörter und 66,0 Prozent der zweiten. Alle vier Antworten
gelingen in 33,2 Prozent der Gruppen. Der Unterschied zu den geübten
Gruppen ist mit 2.300 Gruppen besonders groß.

## Verlauf und Kosten

| Plan | 4.720 Updates | 9.440 | 14.160 | 18.880 | Training in CPU-s | Freie Prüfungen in CPU-s | Exporte in CPU-s | Max. RSS in KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `feedback` | 67 | 235 | 471 | 741 | 626,690 | 203,367 | 0,157 | 171.812 |
| `cue-separate` | 37 | 226 | 606 | 890 | 888,336 | 219,637 | 0,174 | 171.972 |
| `plastic` | 95 | 355 | 637 | 774 | 771,472 | 258,312 | 0,184 | 171.348 |
| `wide` | 477 | 1.010 | 1.414 | 2.354 | 954,457 | 343,923 | 0,215 | 170.908 |

Die Gruppenwerte summieren jeweils vier Netze, ebenso die CPU-Zeiten.
Je Netz bleiben die 453.120 Übungen, 1.812.480 regulären Zielzeichen
und 8.609.280 Takte gleich. Im Strukturversuch wachsen die 54 Zellen
auf 62. Neben 16 Relaiskontakten entstehen 140 bis 150 weitere
Synapsen, 23 bis 24 werden entfernt. Am Ende bleiben 1.077 bis 1.088.
Der schmale feste Graph besitzt 945, der breite 1.329 Synapsen und
86 Zellen. Die Zahl der Kernzellen und der rekurrenten Kontakte
ändern sich zusammen. Ein Vorteil allein durch mehr Zellen ist
damit noch offen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_rehearsal.py \
    docs/benchmarks/dialog-words/serial-rehearsal.json.gz
~~~

Die [Prüfung](tools/dialog_word_serial_rehearsal.py) rekonstruiert
alle Übungen und verwendet die Archive `serial-tempo.json.gz` und
`serial-roles.json.gz` im gleichen Ordner. Für einen neuen Lauf mit
dem ursprünglichen Programm und einem eigenen Archiv zusätzlich
`--train rehearsal --binary target/release/examples/neural_dialog --jobs 2`
angeben. Die Kontrolle bindet auch die Identität des Programms.
