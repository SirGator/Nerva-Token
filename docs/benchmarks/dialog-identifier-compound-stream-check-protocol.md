# Fortlaufendes Lernen und neue Python-Fragen

Vor den sechs neuen Anfangsgraphen und vor der Auswertung der neuen Formulierungen. Im [Vorspannversuch](dialog-identifier-compound-background-protocol.md) liegen für Start 16464 inzwischen beide eingefrorenen Vergleichsnetze vor. Die folgenden Werte dienen als Ausgangspunkt für die Entscheidung, welche Frage wir wiederholen. Die neuen Gewichte entstehen ausschließlich durch Training auf dem [bestehenden Übungssatz](dialog-identifier-compound-protocol.md).

| Je 96 Endaufgaben | Unabhängig gelernt | Paarweise im selben Gespräch gelernt |
| --- | ---: | ---: |
| Kein Vorspann | 61 | 70 |
| Bitte um einen Ausdruck ohne Zuweisung und Markdown | 21 | 65 |
| Dieselbe Bitte mit vertauschten Begriffen | 24 | 66 |
| Satz über Wolken | 34 | 69 |
| Allgemeiner Aufgabenhinweis | 52 | 69 |
| In allen fünf Fassungen korrekt | 9 | 50 |
| Ganze Vierergruppen unter allen fünf Bedingungen /24 | 0 | 6 |
| Ganze Vierergruppen ohne Vorspann über alle Operationen /192 | 86 | 90 |
| Weitere Programmieraufgaben /2.048 | 694 | 593 |

Der [zusätzliche Durchlauf](dialog-lexicon/prefix-stream-16464.json.gz) umfasst 2.976 freie Antworten mit weiteren Kontrollbedingungen auf demselben Graphen. Gemessen wurden 37,475 s Laufzeit, 37,388 CPU-Sekunden und 296.976 KiB Spitzen-RSS auf einem Rechner mit RTX 3060 während eines weiteren Trainings. Die Diagnosen unterbrechen oder verändern einzelne Zustände. Für die Hauptmessung verwenden wir nur das intakte Netz.

## Wiederholung

Startwerte 17028 bis einschließlich 17033. Pro Start werden zwei Graphen von Grund auf trainiert. Jede Variante erhält dieselbe Folge aus 18 Epochen mit 8.064 Fragen, je 32 Fragen pro Update, 999.270 Antwortzielen und dreiphasiger Strukturentwicklung. Eine Variante lernt alle Fragen einzeln (`mix`, 6.179.670 Übergänge). Die andere verarbeitet je zwei Aufgaben hintereinander und trägt den Zustand aus der ersten Antwort in die zweite Aufgabe (`stream`, 6.252.246 Übergänge). Die 72.576 zusätzlichen Übergänge zwischen den Aufgaben haben kein eigenes Zielgewicht. Die Verknüpfung ändert auch die zeitliche Rückwärtsberechnung und die Anzahl gleichzeitiger Verläufe. Wir prüfen die Gesamtwirkung dieses Trainingsverfahrens.

Das Modell generiert über dieselben direkten neuronalen Ports ohne zusätzliche Gewichte zur Ein- oder Ausgabe. Prüfungen erfolgen nach Epoche neun und nach dem vollständigen Training. Die Entscheidung verwendet ausschließlich den Endstand. Alle fünf Fassungen werden direkt als vollständige Anfragen übergeben. Für den früheren Start muss die unabhängige Wiedergabe mit den früheren Tokenfolgen übereinstimmen.

**Alle sechs Bedingungen** für `stream` gegenüber `mix` gelten gemeinsam über die sechs neuen Starts. Die Trainingseinheit der Wiederholung ist ein Start. Die gleichen Testfragen werden wiederverwendet.

1. Mindestens 240 von 576 Aufgaben müssen unter allen fünf Fassungen gelingen.
2. Mindestens 96 solcher Aufgaben mehr als bei `mix`.
3. Ein strikter Vorteil in mindestens fünf der sechs Startpaare.
4. Ohne Vorspann mindestens 300 von 576 korrekte Antworten.
5. Mindestens 432 von 1.152 vollständigen Vierergruppen ohne Vorspann über alle Operatoren.
6. Verlust von höchstens 618 Treffern auf 12.288 weiteren Programmieraufgaben.

Zusätzlich werden je Netz dieselben 96 Aufgaben ohne Vorspann in zwölf Gesprächen mit je acht aufeinanderfolgenden, verschiedenen Operationen gestellt. Jede Antwort wird frei fortgesetzt. Jede Gesprächsreihe beginnt aus Ruhe. Die erste Antwort muss mit der aus dem Einzeltest übereinstimmen.

## Getrennte Prüfung mit neuen deutschen Fragen

Der bisherige Satz „Die Variable heißt …“ entfällt. Der Name steht jetzt als Teil der Aufgabenbeschreibung im Satz. Beispielsweise lautet eine Frage

> Bitte nur einen Python-Ausdruck, ohne Zuweisung und ohne Markdown. Wie teile ich preis_gesamt durch 3 mit Abrundung auf eine ganze Zahl?

Gefordert ist `preis_gesamt // 3`. Die zweite Formulierung bittet am Ende um die Ausgabeform. Sie verwendet einen Aussagesatz. Es gibt 24 unbekannte Namenspaare × zwei Reihenfolgen × zwei Formulierungen. Die acht Operationen kommen gleich häufig vor. Weder die Fragen noch die korrekten Ausdrücke sind im Training oder im bisherigen Testfeld der zusammengesetzten Namen enthalten. Einzelne Namensteile, Operatoren und Zahlen sind bekannt.

Primär für diesen Zusatztest zählen die 96 korrekten Ausdrücke mit Stopp und die 24 gemeinsamen Vierergruppen. Wir berichten die einzelnen Starts, die Summe je Verfahren über die sechs neuen Starts und den lokalen [Qwen-Vergleich](dialog-identifier-compound-reference.md) auf denselben Aufgaben. Start 16464 bleibt separat. Keine Modellauswahl anhand der neuen Fragen. Antworten werden syntaktisch zerlegt und nie als Programme ausgeführt. Die Prüfsumme über alle Fragen und Musterlösungen ist `455f724516436f08a9fcb9a3315018e2d09c68f7fe2e52e89f3616106698f8f6`.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_stream_check.py" work \
  --binary target/release/examples/neural_dialog --arm stream --seed 17028 \
  --root work/compound-stream-17028
python3 -B "$d/tools/dialog_identifier_compound_transfer_language.py" work/reference.json.gz \
  --root PFAD_ZUR_LOKALEN_REFERENZ
~~~

[Training und Auswertung](tools/dialog_identifier_compound_stream_check.py) · [Fragen und Referenzlauf](tools/dialog_identifier_compound_transfer_language.py) · [Testfälle](tools/test_dialog_identifier_compound_stream_check.py)
