# Zusätzliche Vergleiche verbessern vertraute Aufträge stärker als den Transfer

**Die primäre Vorgabe wird verfehlt.** Bei den vier kurzen
Aufgabentypen verbessert `first` die Zahl vollständiger Antwortpaare
um 23 bei vertrautem Wortlaut und um vier nach einer Umformulierung.
[Vorab verlangt](dialog-assistant-contrast-protocol.md) waren 24 und
acht. In den übrigen vier Gebieten sinkt die Summe richtiger Antworten
von 234 auf 222 und bleibt innerhalb des zulässigen Verlusts.

Die zweite Vorgabe wird erreicht. `span` gewinnt gegenüber `first`
bei den übrigen Aufgaben 13 vollständige Paare mit vertrautem Wortlaut
und bei den vier kurzen Aufgaben acht. Auch hier bleibt eine Grenze
sichtbar. Die 77 längeren Paare liegen zwei unter dem Plan ohne
Zusatzterm. Ein allgemeiner Vorteil des längeren Lernsignals ist damit
offen.

## Welche Antworten gelingen zusammen?

Jede Spalte verlangt beide gegensätzlichen Aufträge einschließlich
freiem Ende. Die kurzen Aufgaben umfassen Wortwahl, Änderung, Beleg
und Zahlenvergleich. Die übrigen sind Python lesen, JSON erzeugen
und Ausdrücke mit einem einfachen oder zusammengesetzten Namen
schreiben. Pro Spalte gibt es 192 Paare.

| Plan | Kurz vertraut | Kurz neu | Übrige vertraut | Übrige neu |
| --- | ---: | ---: | ---: | ---: |
| [`all`](dialog-assistant/all-17034.json.gz), bisherige Sortierung | 34 | 5 | 60 | 3 |
| [`quartets`](dialog-assistant/quartets-17034.json.gz), nur Gruppierung | 47 | 4 | 79 | 8 |
| [`first`](dialog-assistant/first-17034.json.gz), erste Position | 70 | 8 | 64 | 8 |
| [`span`](dialog-assistant/span-17034.json.gz), bis Position neun | 78 | 9 | 77 | 6 |

## Gemeinsame Qualität

„Beide“ verlangt dieselbe inhaltliche Frage in der vertrauten und
der umformulierten Fassung richtig. „Alle acht“ verlangt das für
eine vollständige Vierergruppe. Diese Bewertung ist strenger als
zwei Aufträge im selben Wortlaut. Kein Plan erreicht die
[gemeinsamen Ziele](dialog-assistant-transfer-protocol.md).

| Plan | Vertraut /768 | Neu /768 | Beide /768 | Alle acht /192 | Kunstwörter /288 | Text /64 | Kontrolle /60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 374 | 141 | 94 | 1 | 40 | 0 | 2 |
| `quartets` | 426 | 156 | 101 | 3 | 47 | 0 | 0 |
| `first` | 440 | 144 | 111 | 1 | 47 | 0 | 0 |
| `span` | 462 | 146 | 85 | 1 | 50 | 0 | 1 |

Bei den Kunstwörtern löst kein Plan eine vollständige der 72 Gruppen.
`span` trifft bei vertrautem Satzbau 58 von 96 JSON-Antworten,
nach der Umformulierung keine einzige. Auf die 64 zurückgelegten
natürlichen Textfragen antwortet dieses Netz 50-mal mit einem
Endsignal und 14-mal bis zum Limit. Keine der Antworten ist die
richtige Textstelle. Ein einzelner Startwert erlaubt keine Aussage
über die Robustheit der Rangfolge.

## Aufwand und Kontrolle

Alle Graphen nutzen denselben Startwert 17034, dieselben 12.544
Übungsfragen pro Epoche, 24 Epochen, 4.704 Updates, 9.278.208
Tokenübergänge und 1.396.392 reguläre Antwortziele. In allen Fällen
entstehen 32 neue Neuronen, 64 Relaiskontakte und 768 neue
Verbindungen. 96 Verbindungen werden entfernt. Am Ende sind
es 1.508 Neuronen und 59.146 Synapsen. Zwischen den letzten drei
Plänen ändert sich nur das Lernsignal. Sie verwenden 24-mal
jeweils dieselben 196 Pakete in der Reihenfolge der jeweiligen
Epoche. Der Zusatzterm beeinflusst nur das Training.

| Plan | Training s | CPU-Sekunden | Prozessspitze KiB | GPU-Stichprobe MiB | Prüfzeit s | CPU-Prüfzeit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quartets` | 808,53 | 793,89 | 457.092 | 842 | 31,27 | 31,00 |
| `first` | 767,85 | 749,01 | 456.932 | 810 | 31,78 | 31,56 |
| `span` | 816,01 | 783,82 | 458.828 | 842 | 79,51 | 71,06 |

Die größte Prozessspitze der Ausgabemessungen beträgt 308.120 KiB.
Die GPU wurde zeitweise parallel genutzt. Die Zeitwerte messen
keine isolierte Beschleunigung. Die [Referenzkosten](dialog-assistant-joint.md)
stammen aus dem früheren Lauf.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_contrast.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~

[Auswertung](tools/dialog_assistant_contrast.py) · [Testfälle](tools/test_dialog_assistant_contrast.py)
