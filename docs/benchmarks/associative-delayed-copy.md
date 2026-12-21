# Trainierte assoziative Readouts bei verzögertem Kopieren

```sh
cargo run --locked --release --example memory_copy -- --associative
```

Der CPU-Vergleich verwendet den Generator und die disjunkten
Payload-Splits aus dem [Mehrskalenvergleich](multiscale-delayed-copy.md).
Bei beiden Verzögerungen trainieren vier Varianten je Seed vom selben
kontinuierlichen 32-Neuronen-Modell mit vier internen Schritten pro Token.
Die Referenz hat keinen Kontextspeicher. Die drei Speicher-Readouts
beginnen mit Retention 0,90 und Kontextanteil 0,35. Die diagonale Variante
verwendet eine Skala. Die assoziativen Varianten verwenden dieselbe
Zustandsgröße, dieselben normalisierten Features als Query und Key
und unterscheiden sich in der Schreibregel.

Jede Variante erhält 20 Batch-Updates auf 54 Trainingssequenzen.
Validierung und Test umfassen 12 beziehungsweise 15 andere Sequenzen.
Pro Sequenz werden vier Zieltoken bewertet. Der Präfix wärmt Backbone
und Speicher vor. Bei aktiven Speichern trainieren beide rekurrenten
Pfade gemeinsam, einschließlich der Retention mit anfänglicher
SGD-Lernrate 0,1. Es gibt keinen Positionshinweis. Die Anzahl der
Updates und Sequenzen ist gleich. Die Rechenkosten pro Update
unterscheiden sich.

Die Pareto-Front verwendet den Validierungsverlust, die trainierbaren
Parameter und die persistenten Kontextskalare. Der Testsplit wird erst
nach der Auswahl ausgewertet. Kontextskalare erfassen weder
Backbone-Zustand noch Trainings-Tapes oder temporäre Kopien.

| Verzögerung | Readout | Parameter | Kontextskalare | Val. Verlust | Testverlust | Testgenauigkeit | Pareto |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | Basis | 202 | 0 | 1,1391 | 1,1292 | 25,7 % | ja |
| 16 | Diagonal | 203 | 8 | 1,1397 | 1,1307 | 27,7 % | |
| 16 | Additiv | 203 | 64 | 1,1372 | 1,1371 | 28,3 % | ja |
| 16 | Delta | 203 | 64 | 1,1393 | 1,1324 | 26,7 % | |
| 64 | Basis | 202 | 0 | 1,1391 | 1,1292 | 25,7 % | ja |
| 64 | Diagonal | 203 | 8 | 1,1385 | 1,1304 | 27,7 % | ja |
| 64 | Additiv | 203 | 64 | 1,1495 | 1,1369 | 29,7 % | |
| 64 | Delta | 203 | 64 | 1,1394 | 1,1320 | 26,7 % | |

Die [Rohdaten](associative-delayed-copy.csv) enthalten fünf Seeds,
beide Splits und die gelernten Retentionswerte. Alle Mittelwerte der
Testgenauigkeit liegen unter der Referenz von 33,3 Prozent für eine
gleichverteilte Vorhersage über die drei Nutzsymbole. Der additive
Speicher verbessert bei beiden Verzögerungen den Testverlust von drei
der fünf gepaarten Seeds. Einzelne größere Verschlechterungen heben
diesen Vorteil im Mittel auf. Delta liefert im Mittel weniger
Testverlust als die additive Regel, erreicht aber weniger richtige
Vorhersagen. Bei diesem Trainingsbudget zeigt keine der drei
Speichervarianten einen Vorteil beim mittleren Testverlust gegenüber
der Basisvariante.
