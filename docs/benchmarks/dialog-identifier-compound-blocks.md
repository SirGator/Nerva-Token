# Vergleich ähnlicher Namen im Training

Der zusätzliche Vergleich der Namensenden verhilft dem Netz zur Halbzeit zu 51 statt 31 vollständig gelösten Gruppen. Am [vorab festgelegten Ende](dialog-identifier-compound-blocks-protocol.md) nach 18 Epochen sind es **80 statt 87**. Damit werden weder die 96 geforderten Gruppen noch der geforderte Gewinn von 20 erreicht. Auf den übrigen Aufgaben gewinnt das Netz 101 Treffer.

## Sieben Läufe auf denselben Aufgaben

Eine Gruppe verlangt für denselben Operator und dieselbe Zahl beide Reihenfolgen eines zusammengesetzten Namens, jeweils mit und ohne abschließenden Punkt in der Frage. Alle vier generierten Python-Ausdrücke müssen den richtigen Namen, die richtige Operation, die richtige Zahl und einen Stopp enthalten. Die beiden letzten Spalten für Namen vergleichen bekannte und unbekannte Paarungen. Die Prüfung umfasst jeweils 192 Gruppen. Die einzelne Frage ist auch bei den bekannten Paarungen neu.

| Datenreihenfolge und Verlust | Neu nach 9 Epochen /192 | Neu ohne Punkt /384 | Neu mit Punkt /384 | Neu nach 18 Epochen /192 | Bekannt /192 | Übrige Tests /2.048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Einzelne Beispiele verteilt | 37 | 268 | 238 | 75 | 134 | 751 |
| Gleicher Anfang | 31 | 269 | 286 | 87 | 144 | 607 |
| Gleicher Anfang, Ende vergleichen | 51 | 266 | 293 | 80 | 156 | 708 |
| Gleiches Ende | 29 | 254 | 301 | 78 | 136 | 636 |
| Gleiches Ende, Anfang vergleichen | 53 | 266 | 274 | 88 | 134 | 720 |
| Abwechselnd gleicher Anfang oder gleiches Ende | 31 | 210 | 255 | 48 | 128 | 622 |
| Abwechselnd, jeweils den Unterschied vergleichen | 26 | 232 | 267 | 78 | 143 | 721 |

Beim Vergleich des Namensendes verbessert sich die Lösung bekannter Gruppen um zwölf. Gleichzeitig geht die stärkere gemeinsame Leistung bei neuen Paarungen verloren. Über die beiden Endungen hinweg steigen die Einzeltreffer sogar von 555 auf 559. Die vier passenden Antworten kommen jedoch seltener in derselben Gruppe zusammen.

Die bessere der beiden Varianten mit wechselnden Vergleichen liegt um 30 Gruppen vorn. Ihr absoluter Wert von 78 verfehlt das Minimum. Die Gruppierung nach gleichem Anfang gewinnt gegenüber der verteilten Übung zwölf Gruppen, verliert aber 144 Treffer auf den weiteren Aufgaben. **Kein Vergleich erfüllt alle drei Bedingungen.**

## Der Ort des Namens bleibt entscheidend

Sobald der Name vor der eigentlichen Aufgabe oder zwischen Aufgabenbeschreibung und Formatwunsch steht, erzielt keines der sieben Netze einen vollständigen Treffer auf den neuen Namen. Das sind 7 × 2 × 384 Antworten. Die Position war im Training für zusammengesetzte Namen stets am Ende. [Eingriffe an der Einleitung](dialog-identifier-compound-cues.md) und die [Kreuzung mit der Schreibweise](dialog-identifier-compound-crossing-protocol.md) untersuchen, welche Information für die Ausgabe maßgeblich wird.

## Aufwand und Prüfung

Sieben dreiphasige Trainingsläufe auf einer RTX 3060 mit CPU-Anteilen bei paralleler Rechnerlast. Pro Lauf 4.536 Updates und 999.270 gewöhnliche Zielgewichte, am Ende 1.220 Neuronen und 47.620 Synapsen. Zusammen rund 4.052,42 s Prozesslaufzeit und 4.020,33 CPU-Sekunden im Training. Größter Prozess-RSS 388.980 KiB, größter abgetasteter GPU-Speicher pro Prozess 522 MiB. Prüfungen zusätzlich 147,09 s und 146,01 CPU-Sekunden bei maximal 300.488 KiB. Die sieben Läufe teilen denselben Entwicklungsstart 16464.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_blocks.py" "$d"/dialog-lexicon/blocks-*-16464.json.gz
~~~

[Protokoll](dialog-identifier-compound-blocks-protocol.md) · [Prüfer](tools/dialog_identifier_compound_blocks.py) · [Einzelmessungen im Verzeichnis `dialog-lexicon`](dialog-lexicon/)
