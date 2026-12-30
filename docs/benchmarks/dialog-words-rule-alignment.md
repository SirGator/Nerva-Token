# Anweisungen mit einem oder zwei geänderten Wörtern

Alle 28 Netze lösen am Ende **sämtliche zwölf geübten Anweisungen für alle zwölf neuen Wortpaare**. Der Transfer auf vier weitere Anweisungen bleibt unzuverlässig. Werden zuerst ähnliche Fälle verglichen, lösen nur 12 von 48 Gruppen alle 16 Anweisungen. Alle zwölf Erfolge stammen aus einem einzigen Start. Das [vorab festgelegte Ziel](dialog-words-rule-alignment-protocol.md) wird verfehlt.

## Endstand

Die ersten drei Pläne verwenden bei jedem Start exakt dieselben Trainingszeilen in derselben Reihenfolge und gleich oft dieselben Paare im zusätzlichen Vergleich. Verschoben wird nur, bei welchem Besuch derselben Übung welche beiden Antworten verglichen werden. Bei einem Unterschied wechselt das Verb oder das Positionswort, bei zwei Unterschieden wechselt zusätzlich ein Wort zu seinem Synonym. Die angeforderte Position wechselt jeweils. Für die freien Antworten erhält das Netzwerk nur die einzelne Frage.

| Zeitliche Anordnung der Vergleiche | Zwölf geübt /48 | Vier ungeübt /48 | Alle 16 /48 | Ungeübte Einzelantworten /192 | Alle 16 je Start 16530 bis 16533 |
| --- | ---: | ---: | ---: | ---: | --- |
| Erst ein, dann zwei Unterschiede | 48 | 12 | 12 | 115 | 12, 0, 0, 0 |
| Erst zwei, dann ein Unterschied | 48 | 4 | 4 | 88 | 4, 0, 0, 0 |
| Regelmäßig wechseln | 48 | 12 | 12 | 123 | 12, 0, 0, 0 |
| Immer ein Unterschied | 48 | 12 | 12 | 115 | 12, 0, 0, 0 |
| Immer zwei Unterschiede | 48 | 5 | 5 | 88 | 5, 0, 0, 0 |
| Nur Positionswort wechseln | 48 | 19 | 19 | 114 | 12, 0, 2, 5 |
| Nur Verb wechseln | 48 | 9 | 9 | 102 | 9, 0, 0, 0 |

Gegenüber der umgekehrten Reihenfolge fehlen vier weitere Gruppen zum geforderten Gewinn von zwölf und zwei weitere Starts zum geforderten Gewinn in drei Starts. Gegenüber dem regelmäßigen Wechsel gibt es bei vollständigen Gruppen Gleichstand. Der absolute Zielwert von 32 liegt um 20 höher. Die Graphen mit Wechsel des Positionsworts reproduzieren alle 16 Prüfsummen der exportierten Zwischen- und Endmodelle des [früheren Vergleichs](dialog-words-rule-overlap.md) trotz neuer Programmdatei.

## Was offen bleibt

Die Verben „Nenne“ und „Zeige“ verlangen die genannte Position. „Streiche“ und „Überspringe“ verlangen die andere Position. Die vier ausgesparten Kombinationen betreffen für gerade Starts die erste Verbfamilie und für ungerade die zweite. Deshalb sind Änderungen der Startparameter und der konkreten Lücke zwischen den Starts miteinander vermischt. Ein Vergleich derselben fehlenden Anweisungen über unabhängige Initialisierungen wäre dafür aufschlussreicher. Dass mehrere Netze auf den geübten Positionen einwandfrei antworten, gibt jetzt eine Kontrolle für Versuche mit anderen Übungsbedingungen.

Die 28 Läufe benötigten 5.029,717 CPU-Sekunden im Training, 73,676 für freie Antworten und 1,078 für Exporte. Höchster beobachteter Prozess-RSS 86.744 KiB. Die Entwicklung lief auf der CPU bei paralleler Rechnerlast. Alle vier Epochen und Einzelantworten sind im Archiv enthalten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_alignment.py docs/benchmarks/dialog-words/rule-alignment.json.gz
~~~

[Protokoll](dialog-words-rule-alignment-protocol.md) · [Daten](dialog-words/rule-alignment.json.gz) · [Prüfprogramm](tools/dialog_word_rule_alignment.py)
