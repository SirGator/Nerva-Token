# Die gleichzeitige Beherrschung mehrerer Namensvergleiche bleibt selten

**15 von 960 Namen bestehen alle Prüfungen.** Der [Pilot mit drei
Starts](dialog-words-squares.md) ergab 50 von 144. Auf 20 neuen Starts
16828–16847 verfehlen alle drei [vorab festgelegten Ziele](dialog-words-squares-check-protocol.md)
aus `38cd8b5` ihre Schwelle. Wir behalten deshalb die früheren
Ergebnisse als Entwicklungsbefund.

Alle drei Übungsfolgen verwenden exakt dieselben 3.816 Batches aus
Einzeländerungen und Vergleichen mit vertauschten Endsilben. Die
deutsche Frage bezieht sich auf ein Tier, dessen Name aus drei
Silben besteht. Bei passender Definition ist die Zahl der Beine
mit Punkt gefragt, sonst `?.`. Die 48 neuen Namen je Start werden
nur geprüft. Ein Name zählt bei allen 97 richtigen Antworten.

| Plan | Ganze Namen /960 | Vorteil gegenüber Blöcken | Starts mit Vorteil | Fünf richtige Antworten /1.920 |
|---|---:|---:|---:|---:|
| Zwei Blöcke (`late`) | 6 | – | – | 56 |
| Am Ende abwechselnd (`stagger`) | 15 | +9 | 3 | 57 |
| Batches gemischt (`shuffle`) | 0 | −6 | 0 | 0 |

Für das primäre Kriterium waren +96 Namen und zwölf Siege gefordert.
Die 15 Namen verteilen sich auf drei Starts mit 7, 5 und 3 Namen.
Zwei Starts verlieren gegenüber `late`, 15 sind gleichauf. Kein
Start erreicht die geforderten 24 Namen. Bei der zweiten Prüfung
sind es +1 Gruppe und sechs Siege gegenüber +192 und zwölf geforderten.

## Welche Teilfähigkeit geht verloren?

Bei jeder Frage und jedem Tier wird die Definition geändert. Die
erste Spalte zählt die richtigen Antworten auf die passende Definition.
Jede Spalte danach verlangt zusätzlich die richtige Reaktion auf die
jeweils veränderte Definition. „Alle“ verlangt alle fünf Antworten
gemeinsam. Höchstwert je Spalte 1.920.

| Plan und Epoche | Passt | Tausch | Anfang ersetzt | Mitte ersetzt | Ende ersetzt | Alle |
|---|---:|---:|---:|---:|---:|---:|
| Blöcke 2 | 1.918 | 3 | 1.557 | 1.033 | 964 | 1 |
| Blöcke 3 | 1.189 | 354 | 983 | 658 | 618 | 96 |
| Blöcke 4 | 1.328 | 698 | 918 | 700 | 536 | 56 |
| Abwechselnd 2 | 1.023 | 283 | 853 | 567 | 530 | 78 |
| Abwechselnd 3 | 1.891 | 337 | 1.508 | 865 | 751 | 45 |
| Abwechselnd 4 | **1.882** | 484 | **1.553** | **918** | **744** | 57 |
| Gemischt 4 | 1.824 | 0 | 0 | 0 | 0 | 0 |

In der letzten Epoche von `late` werden 396 neue Tauschpaare
korrekt beantwortet und 52 gehen verloren. Gleichzeitig verliert
das Netz 78 der 96 vorher vollständigen Fünfergruppen und gewinnt
nur 38 hinzu. Beim Wechsel erhält es mehr passende Antworten, kann
aber deutlich weniger Tauschpaare lösen. Die Aufgaben überprüfen
somit verschiedene Fähigkeiten. Die hohe Trefferzahl auf passende
Definitionen allein erlaubt keine Aussage zur Namensbindung.

## Ressourcen und Nachprüfung

60 feste Graphen mit 166 Neuronen und 3.801 Synapsen.
2.539.548 Übergänge und 183.168 Zielzeichen pro Graph. Training
9.823,68 CPU-s, freie Antworten 938,89 CPU-s, Einfrieren 1,45 CPU-s.
Maximaler RSS 263.288 KiB je Prozess.

~~~sh
cd docs/benchmarks
d=dialog-words/squares-check.json.gz
python3 -B tools/dialog_word_squares_check.py "$d"
python3 -B tools/dialog_word_acquisition.py "$d" --before 3
~~~

[Programm](tools/dialog_word_squares_check.py) · [Daten](dialog-words/squares-check.json.gz)
