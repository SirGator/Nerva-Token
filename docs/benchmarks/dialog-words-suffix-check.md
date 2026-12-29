# Die späte Übung hilft einigen Netzen und verfehlt das Zuverlässigkeitsziel

**Keine der vorab festgelegten Anforderungen ist vollständig erfüllt.**
Nach [dem Entwicklungsversuch](dialog-words-suffix.md) bringt dieselbe
Lernfolge bei 20 weiteren Initialisierungen 537 zusätzliche gelöste
Paare. Acht Netze verbessern sich. Die übrigen zwölf lösen in keiner der
beiden Varianten ein Paar. Die Fähigkeit, eine einzelne geänderte Silbe
zu erkennen, geht in der zweiten Hälfte der späten Übung oft verloren.

## Vorab festgelegter Vergleich

[Prüfplan vor Durchführung](https://github.com/SirGator/Nerva-Token/blob/84715e8/docs/benchmarks/dialog-words-suffix-protocol.md) ·
[Antworten, Lernkurven und Messkosten](dialog-words/suffix-check.json.gz)

In `finish` enthält zunächst eine einzelne Silbe die entscheidende
Änderung, später bestimmt die Reihenfolge der beiden Endsilben den
Unterschied. `shuffle` mischt dieselben Batches. Jeder Start 16768
bis 16787 verwendet seine eigenen 72 Trainingsnamen und 48 Testnamen.
Pro Testname gibt es zwei Kategorien. Alle Formen mit gleicher
Silbenmenge gehören zum selben Teil. Wir bewerten am Ende von
Epoche 4. Für alle Wertungen muss die freie Antwort einschließlich
des Punkts stimmen.

| Prüfziel | Spät | Gemischt | Bedingung | Ergebnis |
|---|---:|---:|---|---|
| Passender Name und Vertauschung /1.920 | 537 | 0 | mindestens +384 und Vorteil in 14 Starts | +537 in 8 |
| Mindestens 86 Paare je Netz /20 | 3 | 0 | mindestens 16 | verfehlt |
| Zusätzlich alle drei Einzeländerungen /1.920 | 44 | 0 | mindestens +384 und Vorteil in 14 Starts | +44 in 3 |
| Ganze Namen /960 | 9 | 0 | ergänzend | alle 9 aus zwei Netzen |

Die Paare zählen für eine feste Frage einmal die passende und
einmal die vertauschte Definition. Für ganze Namen prüfen wir
umgekehrt zu jeder Definition alle Fragen zu anderen Testnamen,
beide Tierarten und die Frage ohne Definition. Bei beiden Lernfolgen
gelingen alle 960 Fragen ohne Definition mit `?.`.

## Welche Fähigkeiten ändern sich?

| Bedingung | Passend | Tausch | Anfang | Mitte | Ende | Alle fünf |
|---|---:|---:|---:|---:|---:|---:|
| Spät, Epoche 1 | 1.859 | 5 | 1.138 | 644 | 591 | 2 |
| Spät, Epoche 2 | 1.902 | 2 | 1.306 | 965 | 888 | 2 |
| Spät, Epoche 3 | 1.890 | 211 | 1.327 | 969 | 783 | 8 |
| Spät, Epoche 4 | 1.898 | 537 | 1.124 | 818 | 701 | 44 |
| Spät, von 2 bis 4 verloren | 22 | 2 | 228 | 180 | 278 | 2 |
| Spät, von 2 bis 4 neu | 18 | 537 | 46 | 33 | 91 | 44 |
| Gemischt, Epoche 4 | 1.920 | 0 | 574 | 192 | 145 | 0 |

Anfang, Mitte und Ende verlangen jeweils die richtige Antwort auf die
passende und die einzeln geänderte Definition. Für die spätere Übung
liegen die 20 Paarzahlen in Startreihenfolge bei
`0 1 0 96 61 0 0 96 79 96 0 59 0 0 0 0 49 0 0 0`.
Der Median beträgt null. Die drei Netze mit allen 96 Paaren erreichen
0, 16 und 18 Fälle bei gleichzeitig geforderter Einzeländerung.
Ein Mittelwert allein würde das Risiko eines erfolglosen Trainings
und die Spezialisierung der gelungenen Netze verdecken.

## Aufwand

Pro Graph 166 Zellen, 3.801 Synapsen, 3.816 Updates mit 91.584
Trainingsbeispielen, 183.168 Zielen und 2.697.912 Takten. Die 40
Graphen benötigten zusammen 8.806,00 CPU-s für das Training, 830,04
CPU-s für die Antworten und 1,11 CPU-s für die vier Exporte je Graph.
Höchster RSS eines gemessenen Prozesses 377.116 KiB. Parallele Last
war vorhanden. Der [Prüfplan](dialog-words-suffix-protocol.md) enthält
den Trainingsaufruf. Die Auswertung ist ohne Modelle ausführbar.

~~~sh
p=docs/benchmarks/tools
a=docs/benchmarks/dialog-words/suffix-check.json.gz
python3 -B "$p/dialog_word_suffix_check.py" "$a"
python3 -B "$p/dialog_word_acquisition.py" "$a" --details
~~~
