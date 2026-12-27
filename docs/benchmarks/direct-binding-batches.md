# Beide Tiere erkannt, die Frage entscheidet selten

Bei zwölf Tieren und kurzen Sätzen kommt das erste frei erzeugte Verb in **384 von 384** Fällen von einem der beiden Tiere im Text. Diese Zahl umfasst dieselben 96 unbekannten Validierungen unter vier Trainingsreihenfolgen mit einem Netzwerkstart. Wechseln wir im selben Text allein die Frage nach Tor oder Bach, ändert sich das erste Verb nur in **5 von 192** Vergleichen. Die getrennte Prüfung beider Fragen zeigt ein deutlich größeres Problem als die Zahl der einzelnen korrekten Antworten.

| Reihenfolge | Kurz, beide im Training /168 | Kurz, ganze Antworten /96 | Kurz, erster Laut wechselt /48 | Kurz, beide richtig /48 | Lang, beide richtig /48 |
|---|---:|---:|---:|---:|---:|
| Gruppen desselben Tierpaares | 16 | 46 | 0 | 0 | 0 |
| Zufällig | 13 | 42 | 1 | 0 | 0 |
| Fragen zusammen | 8 | 42 | 1 | 0 | 0 |
| Alle Laute ausgeglichen | 12 | 43 | 3 | 1 | 0 |

Außer der ersten Zahlenspalte beziehen sich die Ergebnisse auf die zwölf unbekannten Tierkombinationen der Validierung. Die langen Varianten liefern in derselben Reihenfolge 0, 18, 33 und 24 ganze Einzelantworten. Beim ausgewogenen Training sinkt die kurze Verb-NLL von 0,686 gegenüber der Gruppenfolge auf 0,593. Der [vorgegebene Wert](direct-binding-batches-protocol.md) von 34 vollständigen Fragepaaren bleibt weit entfernt. Der Testsatz bleibt geschlossen.

Bei vier Tieren gibt es nur Trainingskombinationen. Hier erreichen die Varianten kurz 5, 5, 4 und 6 von 24 Fragepaaren, lang 0, 2, 2 und 2. Die Mengen pro Update sind innerhalb jeder Größe gleich. Der Vergleich mit [kleineren Batches](direct-binding-load.md) bei zwölf Tieren enthält auch die veränderte Trainingsmenge.

Die 16 CPU-Läufe benötigen zusammen 4.274,99 Prozesslaufsekunden bei maximal 31.052 KiB RSS pro Prozess. Kurze und lange Zwölferläufe umfassen 453.600 und 562.464 Zielübergänge, Viererläufe jeweils ein Drittel davon. Das Training verwendet ausschließlich direkte Tokenneuronen. Der [Folgeversuch](direct-binding-order-protocol.md) erhält die beiden Lautziele jeder einzelnen Trainingszeile und verändert die Reihenfolge der Ortsangaben.

[Messungen](direct-binding-batches/results.tsv) · [Ungekürzte Ausgaben](direct-binding-batches/free.tsv) · [Prüfung](tools/direct_batches.py)

~~~bash
python3 -B docs/benchmarks/tools/direct_batches.py --jobs 8
python3 -B docs/benchmarks/tools/direct_batches.py --report docs/benchmarks/direct-binding-batches
~~~
