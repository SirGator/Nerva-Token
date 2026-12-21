# Affine und gemittelte Schlüssel bei gleichem Zustandsspeicher

```sh
cargo run --locked --release --example memory_copy -- --affine-associative
```

Der Versuch erweitert den [Vergleich komprimierter Readouts](projected-associative-delayed-copy.md)
um affine Blockprojektionen. Die Value-Breite bleibt bei acht.
Blockmittelwerte der Breite zwei und affine Blöcke der Breite
vier ergeben jeweils vier Key-Koeffizienten und 32 persistente
Kontextskalare. Blockmittelwerte der Breite vier und affine
Blöcke der Breite acht ergeben jeweils zwei Koeffizienten und
16 Kontextskalare. Beide Paare werden mit additiver und
Delta-Schreibregel verglichen. Unkomprimierte Readouts,
diagonaler Speicher und die Basis ohne Kontext laufen als
Referenzen mit.

Alle Kandidaten starten pro Seed vom selben 32-Neuronen-Modell
mit vier internen Schritten und erhalten 20 Batch-Updates.
Die 54 Trainingssequenzen, zwölf Validierungssequenzen und 15
Testsequenzen haben disjunkte Payloads. Die beiden Verzögerungen
betragen 16 und 64. Die Speicher-Readouts starten mit Retention
0,90 und Kontextanteil 0,35. Die Retention wird mittrainiert.
Der Versuch benutzt keinen Positionshinweis. Gleiche
Zustandsgröße und Updatezahl bedeuten bei unterschiedlichen
Projektionen keine identische Laufzeit.

Die Pareto-Front minimiert Validierungsverlust, Parameterzahl
und Kontextskalare. Der Testsplit wird erst nach Bestimmung
der Front bewertet. Die [Rohdaten](affine-associative-delayed-copy.csv)
enthalten die Einzelwerte aller fünf Seeds.

| Verzögerung | Regel | Kontextskalare | Val. Verlust Mittel | Val. Verlust Affin | Testverlust Mittel | Testverlust Affin | Testgen. Mittel | Testgen. Affin |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Additiv | 32 | 1,1539 | 1,1528 | 1,1451 | 1,1432 | 29,3 % | 29,0 % |
| 16 | Additiv | 16 | 1,1673 | 1,1681 | 1,1619 | 1,1728 | 26,7 % | 26,3 % |
| 16 | Delta | 32 | 1,1399 | 1,1400 | 1,1330 | 1,1325 | 26,0 % | 26,3 % |
| 16 | Delta | 16 | 1,1427 | 1,1444 | 1,1345 | 1,1334 | 26,7 % | 25,3 % |
| 64 | Additiv | 32 | 1,1567 | 1,1535 | 1,1474 | 1,1493 | 29,0 % | 29,0 % |
| 64 | Additiv | 16 | 1,1628 | 1,1653 | 1,1591 | 1,1640 | 27,7 % | 26,0 % |
| 64 | Delta | 32 | 1,1403 | 1,1400 | 1,1329 | 1,1320 | 26,0 % | 26,7 % |
| 64 | Delta | 16 | 1,1427 | 1,1444 | 1,1345 | 1,1334 | 26,7 % | 25,3 % |

Die affine Projektion senkt den mittleren Testverlust in fünf
der acht Vergleiche bei gleichem Zustand. Bei der Delta-Regel
tritt das in allen vier Fällen auf. Bei additiven Writes und
16 Zustandsskalaren steigt der Verlust bei beiden Verzögerungen.
Die Genauigkeit entwickelt sich je nach Paar unterschiedlich.
Alle mittleren Testgenauigkeiten liegen unter der
Zufallsreferenz von 33,3 Prozent.

Die Validierungsfront enthält bei Verzögerung 16 die Basis
und den unkomprimierten additiven Readout, bei Verzögerung 64
die Basis und den diagonalen Readout. Damit erreicht in diesem
Versuch keine affine Variante die Front. Die eingebetteten
Referenzläufe reproduzieren ihre Verluste, Genauigkeiten
und Retentionswerte aus dem vorherigen Vergleich pro Seed.
