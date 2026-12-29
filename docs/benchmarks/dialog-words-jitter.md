# Reicht zeitliche Variation im Training?

Bei derselben Zahl zusätzlicher Takte liefert eine regelmäßig verteilte
Pause oft mehr richtige Entscheidungen als eine zufällig platzierte.
Die Unterscheidung ist in keinem der 36 Graphen für auch nur ein
geprüftes Paar gegen alle sieben Zeitvarianten robust.

Der Aufbau folgt der [späten Übung](dialog-words-suffix.md) auf
drei Entwicklungsstarts 16530–16532. Gleich bleiben der direkte Graph,
der Start je Vergleich, alle Batches in gleicher Reihenfolge und der
normale Takt während der freien Ausgabe. Je Eingabe werden im Training
1, 4 oder 8 freie Takte zwischen den Tokenereignissen verteilt. Das
geschieht ab dem ersten Update oder erst ab Update 1.909. Im zweiten
Fall sind alle Graphen und Antworten nach Epoche 1 und 2 mit der
Referenz identisch. Bei zufälliger Platzierung wechselt das Muster
von Batch zu Batch. Gleiche Längen im Batch haben gleiche Pausen.

## Verschiedene Pausen im eingefrorenen Netz

Ein gelöstes Paar verlangt das richtige erste Ausgabezeichen bei
identischer Frage sowohl nach passender Definition als auch nach
Vertauschung der Endsilben in der Definition. Die Tabelle zeigt
jeweils Treffer von 288 bei natürlichem Takt sowie für drei der
sechs [Eingriffe](dialog-words-rhythm.md), bei denen ein zusätzlicher
Takt um die beiden Endsilben der Definition gelegt wird.

| Ab Update | Takte | Verteilung | Natürlich | Danach | Davor | Dazwischen | Ganze Namen /144 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1.909 | 1 | Zufällig | 2 | 1 | 0 | 3 | 0 |
| 1.909 | 1 | Regelmäßig | 121 | 124 | 6 | 107 | 11 |
| 1.909 | 4 | Zufällig | 4 | 1 | 1 | 4 | 0 |
| 1.909 | 4 | Regelmäßig | 0 | 0 | 127 | 64 | 0 |
| 1.909 | 8 | Zufällig | 1 | 10 | 17 | 21 | 2 |
| 1.909 | 8 | Regelmäßig | 2 | 3 | 26 | 28 | 0 |
| 1 | 1 | Zufällig | 5 | 7 | 3 | 9 | 0 |
| 1 | 1 | Regelmäßig | 151 | 168 | 7 | 155 | 1 |
| 1 | 4 | Zufällig | 11 | 13 | 12 | 19 | 0 |
| 1 | 4 | Regelmäßig | 15 | 16 | 129 | 69 | 3 |
| 1 | 8 | Zufällig | 2 | 6 | 3 | 11 | 0 |
| 1 | 8 | Regelmäßig | 1 | 1 | 52 | 86 | 0 |

Die letzte Spalte verlangt für einen festgelegten Namen als Definition
die vollständigen Ausgaben bei allen 48 angefragten Namen, beiden
Tierarten sowie bei der Frage ohne Hinweis. Beim vorherigen Training
ohne zusätzliche Takte gelangen 145 natürliche Paare und 24 ganze
Namen. Die unterschiedliche Richtung der Abfrage erklärt, warum
ein erfolgreicher Name nicht zwingend ein gelöstes Paar bedeutet.

Die Variante mit vier regelmäßigen Takten spät landet je nach Lage
der Testpause bei 0 oder 127. Wir untersuchen die Verschiebung nun
[gezielt im betroffenen Zeitfenster](tools/dialog_word_local_gaps.py).
Das ist durch den [kausalen Zelltransfer](dialog-words-clock-transfer.md)
und eine [Studie zu zeitlich gestrecktem und gestauchtem Gesang bei
Zebrafinken](https://pubmed.ncbi.nlm.nih.gov/24129604/) motiviert.
Dort blieben die neuronalen Antworten zeitabhängig und der Gesang
weiter unterscheidbar. Ein zusätzlicher stiller Takt ist eine engere
Fragestellung als eine Skalierung der gesamten Reizfolge.

## Reproduktion

Die 36 Trainingsprozesse benötigten zusammen 7.630,31 CPU-s, das
Einfrieren und Auslesen 654,68 CPU-s, der gesonderte Rhythmustest
35,66 CPU-s. Maximal 334.200 KiB RSS pro Prozess. Pro Netz 2.514.744
Übergänge und 183.168 stille Takte vor Antworten. Pro zusätzlichem Takt
im Plan kommen 45.792 Takte bei spätem Beginn oder 91.584 bei Beginn
ab Update 1 hinzu. Die Anzahl zusätzlicher Takte ist nur innerhalb
gleich konfigurierter Verteilungspaare gleich.

~~~sh
cd docs/benchmarks
t=tools/dialog_word
d=dialog-words
python3 -B "${t}_jitter.py" "$d/jitter.json.gz" --prior "$d/suffix.json.gz"
python3 -B "${t}_acquisition.py" "$d/jitter.json.gz" --details
python3 -B "${t}_rhythm.py" "$d/jitter.json.gz" "$d/jitter-rhythm.json.gz"
~~~

Frisches Training erfordert beim ersten Aufruf einen freien Archivpfad
sowie `--train FREIER_ORDNER --binary NEURAL_DIALOG --jobs 7`. Für
die Rhythmen anschließend das neue Archiv mit `--root FREIER_ORDNER
--binary NEURAL_DIALOG --jobs 3` und neuem Ergebnisnamen verwenden.
