# Die Abstände zwischen vier Ziffern verändern den Lernerfolg

**Bei unveränderten Entscheidungszeitpunkten steigen die vollständigen
Antworten von 1.559 auf 3.671 von 8.000.** Dafür verlegen wir vier
der acht Leertakte nach dem Fragezeichen in die vier Lücken zwischen
den fünf Eingabeereignissen. Kein Netz erhält zusätzliche Ziffern oder
mehr interne Rechenschritte. Die Pläne gelten jeweils beim Lernen
und bei der freien Erzeugung.

## Vorab festgelegter Vergleich

| Plan | 17111 | 17112 | 17113 | 17114 | Neu / 8.000 | Geübt / 32.000 | Neu mit Wiederholung / 3.968 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `swap`, ohne Abstand | 352 | 502 | 236 | 469 | 1.559 | 6.338 | 793 |
| `spaced`, ein Leertakt | 1.274 | 1.016 | 912 | 469 | 3.671 | 14.691 | 1.787 |
| `held`, längerer Reiz | 478 | 503 | 482 | 471 | 1.934 | 7.898 | 1.026 |
| `short`, vier Takte weniger | 409 | 341 | 314 | 429 | 1.493 | 5.986 | 907 |
| `extended`, vier Takte mehr | 628 | 1.244 | 1.105 | 896 | 3.873 | 15.879 | 1.792 |

Die [relative Grenze](dialog-words-serial-digit-clock-protocol.md)
ist erreicht. `spaced` gewinnt 2.112 neue Folgen
gegenüber `swap`, verbessert sich bei drei Starts und hält beim
vierten die Zahl der richtigen Folgen. Geübt kommen 8.353 Treffer
hinzu. Auch bei gleicher Pause nach dem letzten Eingabereiz hilft der
Abstand. Gegenüber `short` gewinnt `spaced` 2.178 Folgen, gegenüber
`swap` gewinnt `extended` 2.314. Die absolute Zielmarke von
7.200 neuen Folgen wird verfehlt. Der Versuch mit länger anhaltenden
Reizen verändert auch die Dauer der rückgeführten Ausgabezeichen.

## Was trotzdem schwer bleibt

| Plan | Erste zwei richtig / 8.000 | Beide Folgen nach benachbarter Vertauschung / 10.800 | Unveränderte Antwort / 10.800 | Alle Umordnungen richtig / 564 |
|---|---:|---:|---:|---:|
| `swap` | 3.981 | 645 | 2.314 | 1 |
| `spaced` | 6.135 | 2.692 | 1.379 | 6 |
| `held` | 5.436 | 733 | 1.417 | 2 |
| `short` | 4.673 | 371 | 2.234 | 0 |
| `extended` | 5.952 | 3.146 | 1.433 | 14 |

Die letzte Spalte enthält nur Gruppen, die mehr als eine Anordnung
haben. Die acht Fälle mit vier gleichen Ziffern zählen separat.
Ein einzelner Treffer sagt wenig darüber aus, ob die gleiche Menge
von Ziffern in jeder Reihenfolge gelingt.

Bei vier verschiedenen Ziffern und richtigem ersten Zeichen
wiederholt `swap` die erste Ziffer 1.221-mal in 3.508 Fällen.
Bei `spaced` tritt das 484-mal in 3.855 Fällen auf. Bei der
[gezielten Unterbrechung der Rückmeldung](dialog-words-serial-digit-feedback.md)
hatte sich diese Art Fehler nur selten korrigieren lassen. Hier ändern
sich auch die gelernten Gewichte. Ob der Vorteil einen Wechsel der
Taktung nach dem Lernen übersteht, ist damit offen.

## Aufwand und Kontrolle

| Plan | Takte je Übung | CPU-s Training | CPU-s Antworten | CPU-s Export | Maximale KiB |
|---|---:|---:|---:|---:|---:|
| `swap`, früher gemessen | 25 | 469,264 | 38,366 | 0,043 | 81.888 |
| `spaced` | 25 | 548,521 | 43,219 | 0,048 | 81.796 |
| `held` | 25 | 543,130 | 42,745 | 0,046 | 80.148 |
| `short` | 21 | 436,993 | 34,218 | 0,045 | 81.788 |
| `extended` | 29 | 626,077 | 50,314 | 0,049 | 81.964 |

Jeder Plan umfasst vier Graphen mit je 192.000 Übungen, 56 Zellen und
996 Synapsen. Die CPU-Zeiten sind Summen auf einem gemeinsam genutzten
Rechner. Die [Auswertung](tools/dialog_word_serial_digit_clock.py)
prüft alle Einstellungen und Trainingspakete gegen das
[erste Archiv](dialog-words-serial-digits.md). Sie vergleicht auch die
Programmdatei, mit der alle Antworten entstanden.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_digit_clock.py \
    docs/benchmarks/dialog-words/serial-digit-clock.json.gz
~~~

Für eine eigene Messung mit dem gleichen Programm zusätzlich
`--train clock --jobs 2 --binary target/release/examples/neural_dialog`
und einen frischen Archivpfad verwenden. Für den
[Anschlussversuch](dialog-words-serial-digit-rhythm-protocol.md)
testen wir zwei Leertakte in jeder Lücke und eine andere Kerngröße.
