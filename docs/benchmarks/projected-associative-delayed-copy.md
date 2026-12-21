# Trainierte assoziative Readouts mit komprimierten Schlüsseln

```sh
cargo run --locked --release --example memory_copy -- --projected-associative
```

Der Versuch erweitert den [gepaarten Trainingsvergleich](associative-delayed-copy.md)
um die Blockbreiten 2, 4 und 8 für additive und Delta-Schreibregeln.
Blockbreite 1 ist die unkomprimierte Referenz. Bei Value-Breite 8
ergeben sich Key-Breiten 8, 4, 2 und 1. Die assoziative Matrix
enthält entsprechend 64, 32, 16 oder 8 persistente Skalare.
Der diagonale Readout dient als Vergleich mit acht Skalaren und
einem trainierbaren Retention-Parameter. Der Basis-Readout hat
keinen Kontextzustand.

Alle Varianten starten pro Seed vom gleichen 32-Neuronen-Modell
mit vier internen Schritten. Jeder Lauf erhält 20 Batch-Updates
auf 54 Trainingssequenzen. Die getrennten Validierungs- und
Testsplits umfassen 12 beziehungsweise 15 Payloads. Die
Kopierverzögerungen sind 16 und 64. Der Speicher erhält jeweils
Retention 0,90 und Kontextanteil 0,35 als Startwerte. Es gibt
keinen Positionshinweis. Die Speicher-Readouts haben pro
Verzögerung identische Parameterzahlen und gleich viele
Trainingsupdates. Die Rechenkosten pro Update unterscheiden
sich je nach Matrixform und Schreibregel.

Die Pareto-Front verwendet den Validierungsverlust, die Zahl
trainierbarer Parameter und die persistente Kontextgröße.
Die Testdaten werden nach Bestimmung der Front ausgewertet.
Die Tabellen berichten Mittelwerte über fünf Seeds. Die
[Rohdaten](projected-associative-delayed-copy.csv) enthalten
auch die trainierte Retention pro Seed.

## Verzögerung 16

| Readout | Parameter | Kontextskalare | Val. Verlust | Testverlust | Testgenauigkeit | Pareto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 202 | 0 | 1,1391 | 1,1292 | 25,7 % | ja |
| diagonal | 203 | 8 | 1,1397 | 1,1307 | 27,7 % |  |
| additive | 203 | 64 | 1,1372 | 1,1371 | 28,3 % | ja |
| delta | 203 | 64 | 1,1393 | 1,1324 | 26,7 % |  |
| additive-block-2 | 203 | 32 | 1,1539 | 1,1451 | 29,3 % |  |
| additive-block-4 | 203 | 16 | 1,1673 | 1,1619 | 26,7 % |  |
| additive-block-8 | 203 | 8 | 1,1606 | 1,1583 | 28,7 % |  |
| delta-block-2 | 203 | 32 | 1,1399 | 1,1330 | 26,0 % |  |
| delta-block-4 | 203 | 16 | 1,1427 | 1,1345 | 26,7 % |  |
| delta-block-8 | 203 | 8 | 1,1412 | 1,1337 | 27,3 % |  |

## Verzögerung 64

| Readout | Parameter | Kontextskalare | Val. Verlust | Testverlust | Testgenauigkeit | Pareto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 202 | 0 | 1,1391 | 1,1292 | 25,7 % | ja |
| diagonal | 203 | 8 | 1,1385 | 1,1304 | 27,7 % | ja |
| additive | 203 | 64 | 1,1495 | 1,1369 | 29,7 % |  |
| delta | 203 | 64 | 1,1394 | 1,1320 | 26,7 % |  |
| additive-block-2 | 203 | 32 | 1,1567 | 1,1474 | 29,0 % |  |
| additive-block-4 | 203 | 16 | 1,1628 | 1,1591 | 27,7 % |  |
| additive-block-8 | 203 | 8 | 1,1675 | 1,1532 | 29,3 % |  |
| delta-block-2 | 203 | 32 | 1,1403 | 1,1329 | 26,0 % |  |
| delta-block-4 | 203 | 16 | 1,1427 | 1,1345 | 26,7 % |  |
| delta-block-8 | 203 | 8 | 1,1392 | 1,1336 | 26,3 % |  |

## Befund

Die unkomprimierten Referenzen reproduzieren ihre bisherigen
Verluste, Genauigkeiten und Retentionswerte je Seed. Keine
komprimierte Variante liegt auf der Validierungsfront. Mit
Blockbreite 8 sinkt der assoziative Zustand von 64 auf 8
Skalare. Bei Verzögerung 64 steigt der mittlere Testverlust
gegenüber der unkomprimierten Regel von 1,1369 auf 1,1532
für additive Writes und von 1,1320 auf 1,1336 für Delta.

In allen zwölf gepaarten Vergleichen aus Schreibregel,
Verzögerung und Blockbreite steigt der mittlere Testverlust
gegenüber Blockbreite 1. Die Unterschiede sind für Delta
kleiner. Einzelne Konfigurationen verbessern die
Testgenauigkeit. Additive Blockbreite 2 erreicht bei Verzögerung
16 im Mittel 29,3 Prozent gegenüber 28,3 Prozent ohne
Kompression. Keine Variante erreicht die Zufallsreferenz
von 33,3 Prozent. Der Versuch zeigt den Speicherbedarf und
die Modellqualität in dieser synthetischen Aufgabe.
