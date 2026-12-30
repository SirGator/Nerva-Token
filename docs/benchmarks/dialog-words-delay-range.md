# Kann die Zellregel über längere Zeiten helfen?

**21 von 36 neuen Namen** bestehen bei 14 geprüften Abständen bis
64 Takten im besten der 40 Pläne. Es sind drei Entwicklungsstarts.
Die Folgestudie [prüft alle 65 Dauern bei gleichem Zeitbudget](dialog-words-delay-full-protocol.md).
Die Zahl 64 steht für Leertakte zwischen zwei Namen. Sie besagt
nichts über die Verarbeitung von 64 inhaltstragenden Tokens.

## Was ändert sich?

Gegenüber dem [Versuch zur Zellaktualisierung](dialog-words-delay-parameters.md)
bleiben Netzwerk, Trainingsfragen, Lernreihenfolge und Antwortzeit
bei den Starts 16530–16532 gleich. Jede Eingabe eines Buchstabens und
jedes Ausgabezeichen nutzt genau ein eigenes Neuron. Das Netz läuft
auch während der Pause zwischen `AB` und `?BA` weiter.
Jeder Batch aus 24 Fragen enthält seine jeweilige Dauernliste
gleich oft. Der Vergleich von Zeitplänen kostet verschieden viele
Takte, der Vergleich von Zellparametern im selben Plan gleich viele.

| Plan | Leertakte je Übung | Zusätzliche Takte je Graph |
|---|---|---:|
| short | 0 2 4 4 6 8 | 235.008 |
| medium | 0 4 8 8 12 16 | 470.016 |
| long | 0 8 16 16 24 32 | 940.032 |
| wide | 0 2 4 6 8 12 16 24 32 32 64 64 | 1.292.544 |

## Ergebnisse

Für jeden Namen muss das Netz `1.` bei Übereinstimmung sowie
`2.` bei allen elf anderen Fragen frei erzeugen. Eine Spalte verlangt
dies **gleichzeitig** für die Zeiten 0–8 in Einerschritten und,
soweit innerhalb der Grenze, für 12, 16, 24, 32 und 64. Pro Spalte
sind 36 Namen möglich. Für die Tabelle beginnt der rekurrente
Koeffizient der Zellaktualisierung bei −10, der Eingangsfaktor bei 8,
der Offset bei −0,5.

| Plan | Bis 8 | Bis 12 | Bis 16 | Bis 32 | Bis 64 |
|---|---:|---:|---:|---:|---:|
| short | 19 | 1 | 0 | 0 | 0 |
| medium | 22 | 22 | 20 | 4 | 0 |
| long | 23 | 22 | 21 | 18 | 0 |
| wide | 24 | 24 | 24 | 23 | 21 |

Bei `wide` lösen die drei Starts einzeln 4, 5 und 12 Namen über
alle Prüfzeiten. Den Eingangsfaktor auf 12 anzuheben ergibt 11
solcher Namen insgesamt. Keiner der acht übrigen Startsätze von
Koeffizienten erzielt einen einzigen. Getestet wurden −4, −5, −6,
−7, −8 und −10 mit Faktor 8, zusätzlich −8 und −10 mit Faktor 12
sowie −6 und −8 mit Faktor 8 und Offset −1,5. Die beiden gemeinsamen
Kontrollen `short-r4` und `short-r6` reproduzieren ihre vorherigen
Graphen und alle zeitversetzten Antworten.

Bei 64 Takten allein lösen 24 Namen alle zwölf Fragen bei `wide-r10`.
Nach Löschen der kurzfristigen synaptischen Spuren direkt vor dem
Fragezeichen sind es ebenfalls 24, nach Löschen der neuronalen
Aktivität null. Gleich viele Erfolge schließen einen Beitrag der
Spuren im Lernen oder auf einzelne Entscheidungen nicht aus.
Die Empfindlichkeit gegenüber dem [Beginn der Aufgabe](dialog-words-delay-onset.md)
ist ein eigenes Problem.

## Nachvollziehen

120 feste Graphen mit 54 Neuronen und 945 Synapsen. Je 2.448 Updates
und 117.504 Zielzeichen. Training 2.255,02 CPU-s, Zwischenprüfungen
17,73 CPU-s, Einfrieren 1,04 CPU-s, 967.680 Abstandsprüfungen
146,63 CPU-s. Höchster RSS je Prozess 46.096 KiB.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_range.py dialog-words/delay-range.json.gz
~~~

[Programm](tools/dialog_word_delay_range.py) · [Antworten und Kosten](dialog-words/delay-range.json.gz)
