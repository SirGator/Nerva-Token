# Welche Fähigkeit bleibt nach dem Wiederholen?

Das [späte Üben der Endsilben](dialog-words-suffix.md) bewirkte
einen Zielkonflikt. Im dritten Übungsabschnitt kann das Netz einzelne
geänderte Silben wieder besser erkennen. Es verliert dabei viele
Erfolge bei der Vertauschung. Die stärkste Variante nach ganzen Namen
erreicht **25 von 144** nach vorher 24.

## Gleiche Übungsmenge, unterschiedliche Reihenfolge

A steht für den Vergleich mit anderen Silben und B für den Vergleich
mit denselben Silben in umgekehrter Reihenfolge am Ende. A und B
umfassen je zwei Epochen. Die Wiederholung besteht aus jedem zweiten
Batch von A und B, insgesamt weitere zwei Epochen. Die ersten fünf
Varianten reproduzieren das frühere Training bis einschließlich
Epoche 4 mit identischen Modellsummen und allen Antworten. Die
Phasenwechsel liegen unverändert bei Update 954 und 1.908. Die
Wiederholungen finden damit im Fine-Tuning statt.

| Lernfolge | Passend | Tausch | Anfang | Mitte | Ende | Alle fünf | Ganze Namen /144 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, B vor dem Wiederholen | 280 | 145 | 280 | 184 | 98 | 59 | 24 |
| Batches A und B abwechselnd | 288 | 153 | 287 | 192 | 91 | 54 | 24 |
| A und B im selben Batch | 285 | 146 | 285 | 189 | 91 | 51 | 21 |
| Erst B, dann A wiederholen | 284 | 37 | 284 | 188 | 157 | 37 | 9 |
| Erst A, dann B wiederholen | 286 | 150 | 267 | 189 | 72 | 49 | 16 |
| Wiederholungen zufällig gemischt | 286 | 155 | 286 | 190 | 89 | 59 | 25 |
| Ab Beginn alle A, dann alle B | 288 | 155 | 208 | 49 | 19 | 0 | 0 |
| Ab Beginn abwechselnd | 287 | 74 | 187 | 81 | 61 | 19 | 9 |

Die ersten sechs Messspalten zählen je 288 Fälle aus drei
Entwicklungsstarts 16530–16532. Tausch, Anfang, Mitte und Ende
erfordern neben der jeweiligen Änderung immer auch die Antwort bei
passender Definition. Ganze Namen verlangen beide Kategorien, alle
anderen Testnamen und die Zurückweisung ohne Hinweis. Beim Mischen
innerhalb eines Batches bleiben vollständige Gruppen von jeweils
sechs Beispielen erhalten. Die übrigen Varianten verwenden dieselben
ganzen Batches.

Werden zuerst B und dann A wiederholt, gehen 108 zuvor gelöste
Tauschpaare verloren. Bei einer geänderten letzten Silbe gelingen
71 neue und 12 vorher gelöste scheitern. Im zweiten Start sinkt
bei abwechselnder Wiederholung die Zahl der gleichzeitig gelösten
Fünfergruppen von 15 auf 0, während alle 96 Tauschpaare weiter
gelingen. Selbst die gleichbleibenden 59 bei zufällig gemischter
Wiederholung verdecken einen Wechsel von 15 verlorenen und 15 neuen
Fällen. Der [größere Vergleich ohne Wiederholung](dialog-words-suffix-check.md)
zeigt, wie stark die Starts streuen.

## Prüfung und Aufwand

[Antworten, Modellsummen und Messkosten](dialog-words/rehearsal.json.gz)

~~~sh
p=docs/benchmarks/tools
root=docs/benchmarks/dialog-words
python3 -B "$p/dialog_word_rehearsal.py" "$root/rehearsal.json.gz" --prior "$root/suffix.json.gz"
python3 -B "$p/dialog_word_acquisition.py" "$root/rehearsal.json.gz" --details
~~~

Bei neuem Training das erste Programm mit freiem Archivnamen,
`--train NEUER_ORDNER --binary target/release/examples/neural_dialog --jobs 3`
verwenden. Pro Netz 166 Zellen, 3.801 Synapsen, 5.724 Updates zu
24 Beispielen, 274.752 Zielentscheidungen, ein Takt pro Reiz und zwei
weitere vor der ersten Antwort. Für alle 21 Graphen zusammen
6.478,86 CPU-s Training, 645,06 CPU-s Antworten und 0,87 CPU-s
Einfrieren. Höchster RSS pro Prozess 222.072 KiB.
