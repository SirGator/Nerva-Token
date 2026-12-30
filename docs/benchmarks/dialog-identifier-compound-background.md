# Welche Wirkung haben wechselnde Vorspänne beim Programmieren?

In einem Netzstart erhöhte Fließtext vor zufällig ausgewählten
Übungsfragen die Zahl der **unter fünf Bedingungen zuverlässig gelösten
Aufgaben von 9 auf 64 von 96**. Auch ganze Vierergruppen gelangen
erstmals in 11 von 24 Fällen. Auf der gemeinsamen Sammlung weiterer
Programmieraufgaben sank die Zahl der Treffer von 694 auf 544.
Das [gemeinsame Ziel](dialog-identifier-compound-background-protocol.md)
ist damit verfehlt. Erlaubt war ein Verlust von höchstens 103.

## Fünf Fassungen derselben Aufgabe

Die [Vorspänne](dialog-identifier-compound-prefix.md) verändern weder die
geforderte Berechnung noch die richtige Ausgabe. Die ersten fünf
Zahlenspalten zählen vollständige Ausdrücke mit Stopp aus je 96
unabhängigen Anfragen. Die vorletzte Spalte verlangt für **dieselbe**
Aufgabe alle fünf Fassungen. Die letzte verlangt zusätzlich beide
Namensrichtungen mit und ohne abschließenden Punkt, also 20 richtige
Ausgaben pro Gruppe.

| Erfahrung im Training | Ohne | Präzisierung | Umgestellt | Wolken | Bitte | Alle fünf /96 | Ganze Gruppen /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Einzelaufgaben | 61 | 21 | 24 | 34 | 52 | 9 | 0 |
| Zwei Aufgaben im Gespräch | 70 | 65 | 66 | 69 | 69 | 50 | 6 |
| Stille | 65 | 14 | 12 | 39 | 50 | 9 | 0 |
| Leerzeichen | 73 | 31 | 26 | 6 | 14 | 2 | 0 |
| Fließtext | 67 | 68 | 70 | 70 | 67 | 64 | 11 |

Im Training mit Fließtext, Leerzeichen und stillen Phasen kamen jeweils
2.177.280 neuronale Schritte hinzu. Leerzeichen und Fließtext begannen
zu den gleichen Zeitpunkten. Die Dauer und die bloße Präsenz eines
Reizes erklären damit den Gewinn in diesem Versuch nur unzureichend.
Die stille Phase verwendet eine andere Anordnung der Zeitpunkte.

Bei der Präzisierung ergaben sich mit Fließtext 68 Treffer im intakten
Netz. Wenn das Schreiben während des Vorspanns ausblieb, waren es 67.
Löschen der Kurzzeitspuren nach dem Vorspann ergab 69. Zurücksetzen der
Zellzustände und Detektoren unter Beibehaltung der Spuren ergab 68.
Die entsprechenden Werte für die ursprünglichen Einzelaufgaben sind 21,
20, 22 und 59. Die Eingriffe dienten der Diagnose. Für die Hauptwertung
lief das Netz jeweils ohne Eingriff weiter.

## Was kostet die Robustheit?

Für den [größeren Namenstest](dialog-identifier-compound.md) müssen
pro Gruppe beide Namensrichtungen mit und ohne abschließenden Punkt
über dieselbe Rechenoperation mit derselben Zahl gelingen. Es gibt
192 Gruppen. Die letzten sieben Spalten zerlegen die weiteren 2.048
Programmieraufgaben in ihre ursprünglichen Teilmengen.

| Erfahrung | Gruppen nach 9 → 18 Epochen | Kombination /256 | Reihenfolge /256 | Umschreibung /256 | Zahlen /256 | Neue Namen /256 | Freiere Fragen /256 | Buchstaben /512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Einzelaufgaben | 36 → 86 | 174 | 201 | 200 | 49 | 0 | 70 | 0 |
| Im Gespräch | 11 → 90 | 157 | 174 | 217 | 34 | 0 | 11 | 0 |
| Stille | 29 → 83 | 221 | 199 | 236 | 51 | 0 | 86 | 0 |
| Leerzeichen | 40 → 101 | 194 | 209 | 223 | 33 | 0 | 49 | 0 |
| Fließtext | 52 → 100 | 122 | 204 | 130 | 33 | 0 | 55 | 0 |

Von den 694 ursprünglich richtigen Antworten blieben 438 richtig. Bei
256 Aufgaben lag nur das ursprüngliche Netz richtig, bei 106 nur das
mit Fließtext trainierte Netz. Insbesondere die Umschreibungen verloren
70 und die Kombinationen 52 Treffer. Bei den vollständig neuen
Variablennamen blieb jede Bedingung erfolglos. Auch beim verschobenen
zusammengesetzten Namen in der Mitte oder am Anfang einer Anfrage
erreichte das mit Fließtext trainierte Netz in beiden Fällen 0/384.
Eine irrelevante Einleitung tolerieren und einen nützlichen Hinweis
früh im Satz verwenden sind zwei getrennte Anforderungen.

## Messaufwand und Daten

Alle fünf Graphen wurden mit Start 16464 trainiert. Für die drei neuen
Läufe nennt die Tabelle Prozessdauer und CPU-Zeit in Sekunden, höchsten
Prozess-RSS in KiB und das beobachtete GPU-Maximum in MiB. Die letzte
Spalte summiert die Prozesszeiten der drei regulären Auswertungen und
der 2.976 freien Antworten im Vorspannversuch. Die GPU war zwischenzeitlich
auch mit anderen Versuchen beschäftigt.

| Übung | Dauer | CPU | RSS | GPU | Prüfungen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stille | 377,43 | 376,29 | 405.104 | 426 | 28,42 |
| Leerzeichen | 437,07 | 435,84 | 407.528 | 586 | 28,89 |
| Fließtext | 462,58 | 461,13 | 426.288 | 554 | 100,15 |

Der [Datenplan](dialog-identifier-compound-background-protocol.md)
beschreibt die verwendeten 512 Absätze des Trainingsanteils von
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad).
Die [gesonderte Wiederholung](dialog-identifier-compound-stream-check-protocol.md)
betrifft das Lernen mit zwei Aufgaben im Gespräch. Ein belastbarer
Vergleich für Fließtext über mehrere Starts steht aus.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound_background.py \
  docs/benchmarks/dialog-lexicon
~~~

[Auswertung](tools/dialog_identifier_compound_background.py) · [Kontrolltests](tools/test_dialog_identifier_compound_background.py) · [Rohmessungen zu Training und Vorspann](dialog-lexicon)
