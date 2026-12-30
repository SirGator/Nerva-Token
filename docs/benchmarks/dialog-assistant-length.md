# Zusätzliche Zeit erklärt nur einen Teil der verlorenen Antworten

Für jede vertraute Frage haben wir exakt die zusätzliche Eingabezeit
ihrer [Umformulierung](dialog-assistant-format.md) vor die Frage gelegt.
Bei `all` gehen durch Stille 42 der 280 Antworten verloren, die auch
bei der Umformulierung scheitern. Bei `oja` sind es 150 von 333.
Keiner der beiden Vergleiche erreicht die [vorab festgelegten Grenzen](dialog-assistant-length-protocol.md).
Auch Leerzeichen und zwei verschiedene Textausschnitte stellen das
Fehlermuster nur teilweise nach.

## Was kostet die Vorgeschichte?

Die Treffer zählen alle 768 Antworten. Die Spalten „gleicher Verlust“
betrachten nur die Fragen, die in vertrauter Form gelangen und in
der neuen Form misslangen. Die letzte Spalte zählt Antworten mit
mindestens vier unmittelbar aufeinanderfolgenden Ausgaben desselben
Textports, jeweils für `all` und `oja`.

| Vor der Frage | `all` richtig | Gleicher Verlust /280 | `oja` richtig | Gleicher Verlust /333 | Wiederholungen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ohne | 374 | 0 | 427 | 0 | 28 / 21 |
| Vollständiger Reset nach Flusstext | 374 | 0 | 427 | 0 | 28 / 21 |
| Stille | 353 | 42 | 292 | 150 | 21 / 12 |
| Leerzeichen | 350 | 41 | 399 | 60 | 24 / 15 |
| Fluss | 319 | 74 | 357 | 91 | 37 / 41 |
| Winter | 305 | 97 | 350 | 95 | 46 / 30 |
| Fluss ohne Schreiben in Spuren | 311 | 76 | 363 | 90 | 39 / 41 |
| Fluss, Spuren anschließend gelöscht | 312 | 75 | 361 | 90 | 40 / 41 |
| Fluss, Aktivität zurückgesetzt, Spuren erhalten | 373 | 5 | 428 | 3 | 29 / 18 |
| Zum Vergleich die umformulierte Frage | 141 | 280 | 143 | 333 | 132 / 97 |

Bei Stille scheitern zusätzlich sechs bzw. zehn der 94 Aufgaben, die
beide Formulierungen überstanden. Im Gegenzug gelingen 27 bzw. 25
vorher falsche Antworten. Im Netz `oja` betrifft die Veränderung vor
allem einfache Python-Ausdrücke. Hier sinkt die Trefferzahl von
89 auf 2. Beim Netz `all` sind es 94 und 92. Bei den anschließenden
Umformulierungen erreicht keines dieser Netze einen richtigen Ausdruck.

Die Eingriffe nach dem Flusstext lokalisieren einen Teil der Störung.
Bleibt die Zellaktivität erhalten, liegt die Leistung trotz gelöschter
Spuren nahe beim ungestörten Ablauf **mit** Flusstext. Nach dem
Zurücksetzen der Aktivität ist dagegen der Anfangszustand der Frage
funktional wieder nahe am Fall **ohne** Vorgeschichte. Selbst dann
gelingen im Hauptnetz fünf der früher verlorenen Antworten weiterhin
nicht. Alle Eingriffe enden vor der eigentlichen Frage. Der Befund
bewertet die Wirkung dieser Vorgeschichte und erlaubt keine allgemeine
Aussage über die Nützlichkeit von Synapsenspuren.

Die vollständigen Rücksetzungen und die Versuche ohne Vorspann
reproduzieren alle ursprünglichen Antworten einschließlich der
Tokenfolgen. Die zwei Modelle stammen vom selben Startwert 17034.
Andere Ursachen einer misslungenen Umformulierung wie andere
Wörter, die Platzierung der Aufgabeninformation, längere Abstände
innerhalb der Frage und neue Wortfolgen sind hier noch vermischt.

## Aufwand und Reproduktion

Neun Bedingungen je Graph, insgesamt 13.824 freie Antworten bei
unveränderten Gewichten. Zwei Takte je Token, 7 bis 34 zusätzliche
Tokens oder deren Dauer in internen Takten. Alle drei Arten von
Vorreizen verwenden bereits im Training belegte Eingabeports.
Die Präfixe werden für jeden Längenwert bis zur Verzweigung
einmal berechnet. Die unabhängigen Fragen beginnen von einer
exakten Kopie dieses Zustands. Es gibt keinen Zugriff auf die
richtige Antwort während der Generierung.

| Graph | Sekunden mit GPU | CPU-Sekunden | Prozessspitze KiB |
| --- | ---: | ---: | ---: |
| [`all`](dialog-assistant/length-all-17034.json.gz) | 32,24 | 31,48 | 305.928 |
| [`oja`](dialog-assistant/length-oja-17034.json.gz) | 30,01 | 29,43 | 305.836 |

Die GPU lief gleichzeitig mit einem Training. Die Prozessspitze erfasst
Arbeitsspeicher, der Grafikspeicher wurde hier nicht getrennt gemessen.

~~~sh
d=docs/benchmarks
for arm in all oja
do
  python3 -B "$d/tools/dialog_assistant_length.py" \
    "$d/dialog-assistant/length-$arm-17034.json.gz" \
    "$d/dialog-assistant/$arm-17034.json.gz" --data "$GERMANQUAD"
done
~~~

[Auswertung](tools/dialog_assistant_length.py) · [Tests](tools/test_dialog_assistant_length.py) · [Trainingsvergleich](dialog-assistant-joint.md)
