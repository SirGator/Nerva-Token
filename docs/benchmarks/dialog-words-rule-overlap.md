# Reicht mehr gemeinsame Übung für gleichbedeutende Wörter?

**Der [vorab festgelegte Vergleich](dialog-words-rule-overlap-protocol.md) scheitert.** Die anders verteilten Übungsfälle lösen 44 von 96 Gruppen gegen 34 für die ursprüngliche Verteilung. Das sind zehn zusätzliche Gruppen bei einem geforderten Gewinn von 24. Zwei der vier Starts verbessern sich, drei wären nötig gewesen. Nur 57 von 96 Gruppen bestehen bereits alle zwölf bekannten Anweisungen. Dafür waren 72 gefordert.

## Vergleich auf denselben Anweisungen

Ein neuer Satz wie „Streiche das erste Wort“ kann in mehreren Übungsplänen fehlen. Die Prüfung umfasst jeweils nur die beiden fehlenden Anweisungen, die in beiden verglichenen Plänen übereinstimmen. Beide freien Antworten einschließlich Punkt müssen stimmen. Je Zielposition gibt es vier Starts mit zwölf neuen gerichteten Wortpaaren. Die Pläne `first` und `second` geben den gleichbedeutenden Verben je zwei gemeinsame Positionswörter. Sie legen die offenen Fälle aber jeweils auf eine einzige Zielposition.

| Verlust im Training | Erste Position, bisher → mehr Überlappung /48 | Zweite Position, bisher → mehr Überlappung /48 | Zusammen /96 |
| --- | ---: | ---: | ---: |
| Gewöhnlicher Sprachverlust | 29 → 39 | 5 → 5 | 34 → 44 |
| Mit paarweisem Vergleich | 36 → 37 | 19 → 12 | 55 → 49 |

Der Gewinn ohne Zusatzterm entfällt vollständig auf die erste Position. Mit dem zusätzlichen Vergleich beherrschen die beiden veränderten Pläne alle 96 Gruppen geübter Anweisungen. Beim Übertragen auf neue Formulierungen verliert diese Änderung der Datenverteilung dennoch sechs Gruppen gegenüber der ursprünglichen Verteilung mit demselben Zusatzterm.

## Vollständige Wortwahl

Die folgende Tabelle zählt pro neuem Wortpaar sämtliche Anweisungen des jeweiligen Teiltests. „Alle“ verlangt alle 16 Antworten innerhalb desselben Netzes. Die vier ausgesparten Anweisungen unterscheiden sich zwischen den drei Übungsplänen, die Prüfung aller 16 ist gleich.

| Übungsplan | Zusatzterm | Zwölf geübt /48 | Vier ungeübt /48 | Alle /48 | Alle je Start 16530 bis 16533 |
| --- | --- | ---: | ---: | ---: | --- |
| bridge | aus | 35 | 3 | 2 | 0, 0, 0, 2 |
| bridge | an | 48 | 19 | 19 | 12, 0, 2, 5 |
| first | aus | 23 | 22 | 2 | 0, 0, 0, 2 |
| first | an | 48 | 25 | 25 | 2, 11, 10, 2 |
| second | aus | 34 | 5 | 1 | 0, 0, 0, 1 |
| second | an | 48 | 7 | 7 | 7, 0, 0, 0 |

Bei `plain-first` stimmen zwar in 22 Gruppen alle fehlenden Anweisungen, aber nur in zwei davon auch die zwölf geübten. Eine Bevorzugung der ersten Position könnte die isolierte Wertung erhöhen. Die gemeinsame Wertung verlangt die richtige Auswahl in beiden Richtungen. Bei `paired-first` liegt diese gemeinsame Wertung nach Epoche zwei bei 31, nach Epoche drei bei 34 und am Ende bei 25. Die Modellwahl verwendet den vorab bestimmten Endstand.

## Aufwand und nächste Kontrolle

20 neue CPU-Trainingsläufe, 3.474,639 CPU-Sekunden Training, 54,324 für die freien Antworten und 0,811 für die Exporte. Höchster gemessener Prozess-RSS 87.788 KiB. Die vier [vorhandenen Referenzläufe](dialog-words-rule-combinations.md) stammen aus derselben Programmdatei. Pro Netz 51.840 Fragen, 103.680 gewöhnliche Zielgewichte und bei den gepaarten Varianten 19.440 zusätzliche Gewichtseinheiten. Der [Folgeversuch](dialog-words-rule-alignment-protocol.md) hält auch die genaue Folge der Fragen konstant und ändert nur die Vergleichspartner.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_overlap.py docs/benchmarks/dialog-words/rule-overlap.json.gz
~~~

[Messungen](dialog-words/rule-overlap.json.gz) · [Prüfer](tools/dialog_word_rule_overlap.py) · [Referenz](dialog-words/rule-combinations.json.gz)
