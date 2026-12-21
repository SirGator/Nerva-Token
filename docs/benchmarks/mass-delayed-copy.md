# Massenbudget bei verzögertem Kopieren

```sh
cargo run --locked --release --example attention_copy -- --mass-budgets
cargo run --locked --release --example attention_copy -- --mass-budgets --no-prior
```

Der Versuch erweitert den [gepaarten Top-k-Vergleich](top-k-delayed-copy.md)
um Budgets von 0,10, 0,35 und 0,70 für die maximal verworfene
Softmax-Masse. Je Verzögerung starten alle sechs Varianten pro Seed
vom selben 32-Neuronen-Modell mit vier internen Schritten pro Token.
Sie erhalten 20 Updates auf 54 Trainingssequenzen. Die disjunkten
Validierungs- und Testsplits umfassen 12 beziehungsweise 15
Sequenzen. Je Sequenz zählen die vier Zieltoken im Kopiersuffix.
Der Positionshinweis initialisiert für alle Kandidaten den Bias
am korrekten Abstand mit 2,0. In der Ablation starten alle
Biaswerte bei 0,0. Die Biasparameter und diagonalen Projektionen
sind in beiden Durchläufen trainierbar.

Die Pareto-Front minimiert Validierungsverlust, Parameterzahl und
die Summe der ausgewählten Keys über die beaufsichtigten
Validierungsabfragen. Alle Kandidaten haben pro Verzögerung
dieselbe Anzahl Parameter und Validierungsabfragen. Die berichtete
mittlere Key-Anzahl stammt von denselben Abfragen. Alle Varianten
berechnen die Scores aller sichtbaren Keys, halten das ganze
KV-Fenster und erhalten gleich viele Updates. Die Zahl der
ausgewählten Keys misst deshalb nur einen Teil des Rechenaufwands.

CPU-Vergleich mit NERVA `71439c0`. Die Tabellen mitteln über fünf
Seeds. Die Rohdaten enthalten auch die Key-Anzahl im Testsplit.

## Mit Positionshinweis

Die [Rohdaten](mass-delayed-copy.csv) enthalten alle Seeds und beide Splits.

| Verzögerung | Auswahl | Pareto | Validierungsverlust | Keys/Query (Validierung) | Testverlust | Testgenauigkeit |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 16 | Top-1 | ja | 1,0772 | 1,00 | 1,0879 | 39,0 % |
| 16 | Top-4 | nein | 1,0880 | 4,00 | 1,0996 | 27,7 % |
| 16 | Dicht | nein | 1,1128 | 22,50 | 1,1229 | 28,3 % |
| 16 | Budget 0,1 | nein | 1,1093 | 14,06 | 1,1202 | 28,7 % |
| 16 | Budget 0,35 | nein | 1,0962 | 7,48 | 1,1069 | 28,3 % |
| 16 | Budget 0,7 | nein | 1,0929 | 2,84 | 1,1057 | 31,7 % |
| 64 | Top-1 | ja | 1,0772 | 1,00 | 1,0879 | 39,0 % |
| 64 | Top-4 | nein | 1,0880 | 4,00 | 1,0996 | 27,7 % |
| 64 | Dicht | nein | 1,1261 | 70,50 | 1,1371 | 28,0 % |
| 64 | Budget 0,1 | nein | 1,1228 | 50,36 | 1,1337 | 26,7 % |
| 64 | Budget 0,35 | nein | 1,1132 | 29,44 | 1,1239 | 27,3 % |
| 64 | Budget 0,7 | nein | 1,1192 | 9,81 | 1,1247 | 26,7 % |

## Ohne Positionshinweis

Die [Rohdaten](mass-delayed-copy-no-prior.csv) enthalten alle Seeds und beide Splits.

| Verzögerung | Auswahl | Pareto | Validierungsverlust | Keys/Query (Validierung) | Testverlust | Testgenauigkeit |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 16 | Top-1 | ja | 1,1402 | 1,00 | 1,1298 | 27,3 % |
| 16 | Top-4 | ja | 1,1387 | 4,00 | 1,1332 | 27,0 % |
| 16 | Dicht | nein | 1,1397 | 22,50 | 1,1347 | 29,0 % |
| 16 | Budget 0,1 | nein | 1,1400 | 14,18 | 1,1343 | 26,7 % |
| 16 | Budget 0,35 | nein | 1,1407 | 8,25 | 1,1331 | 27,3 % |
| 16 | Budget 0,7 | ja | 1,1397 | 3,64 | 1,1316 | 28,0 % |
| 64 | Top-1 | ja | 1,1402 | 1,00 | 1,1298 | 27,3 % |
| 64 | Top-4 | ja | 1,1387 | 4,00 | 1,1332 | 27,0 % |
| 64 | Dicht | nein | 1,1392 | 70,50 | 1,1337 | 28,3 % |
| 64 | Budget 0,1 | nein | 1,1387 | 51,94 | 1,1337 | 27,7 % |
| 64 | Budget 0,35 | nein | 1,1397 | 31,42 | 1,1339 | 27,7 % |
| 64 | Budget 0,7 | nein | 1,1424 | 11,27 | 1,1331 | 27,0 % |

Mit Hinweis liegt Top-1 bei beiden Verzögerungen allein auf der
Validierungsfront und erreicht 39,0 Prozent Testgenauigkeit.
Das beste Massenbudget erreicht 31,7 Prozent bei Verzögerung 16
und 27,3 Prozent bei Verzögerung 64. Ohne Hinweis liegt Budget
0,70 bei Verzögerung 16 mit 3,64 Keys pro Abfrage auf der
Validierungsfront. Bei Verzögerung 64 benötigt es im Mittel
11,27 Keys und wird von den festen Budgets dominiert. Ohne
Hinweis bleibt jede Variante unter der Zufallsreferenz von
33,3 Prozent. Die Ergebnisse beziehen sich auf die synthetische
Kopieraufgabe und diese Trainingsbudgets.
