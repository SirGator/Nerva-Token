# Delayed Copy ohne Positionshinweis

```sh
cargo run --locked --release --example attention_copy -- --no-prior
```

Der [gepaarte Attention-Versuch](top-k-delayed-copy.md) wird mit
demselben Modell, denselben fünf Seeds, getrennten Datensplits und
20 Trainingsupdates je Variante wiederholt. Der einzige Eingriff
betrifft die Initialisierung des relativen Bias. Alle Einträge
starten bei null. Die Bias-Tabelle bleibt genauso groß und
trainierbar wie im Versuch mit dem Positionshinweis. Bei Top-1
verschwindet der direkte Score-Gradient innerhalb einer
festgehaltenen Auswahl weiterhin.

Die Pareto-Auswahl wird anhand der Validierungsdaten abgeschlossen,
bevor der Testsplit ausgewertet wird. Die [CSV](top-k-delayed-copy-no-prior.csv)
enthält beide Splits. Gemessen mit NERVA `6308126` und NERVA Token
`c97ee6e` auf CPU.

| Zusätzliche Trenntoken | Variante | Validierungsverlust | Testverlust | Testgenauigkeit |
| ---: | --- | ---: | ---: | ---: |
| 16 | Top-1 | 1,1402 | 1,1298 | 27,3 % |
| 16 | Top-4 | 1,1387 | 1,1332 | 27,0 % |
| 16 | Dicht | 1,1397 | 1,1347 | 29,0 % |
| 64 | Top-1 | 1,1402 | 1,1298 | 27,3 % |
| 64 | Top-4 | 1,1387 | 1,1332 | 27,0 % |
| 64 | Dicht | 1,1392 | 1,1337 | 28,3 % |

Top-4 erreicht jeweils den niedrigsten Validierungsverlust. Top-1
bleibt aufgrund seines kleineren Key-Limits ebenfalls auf der Front.
Ohne Positionshinweis sinkt die Testgenauigkeit von Top-1 bei beiden
Verzögerungen von 39,0 auf 27,3 Prozent. Alle Varianten bleiben unter
der Zufallsreferenz von 33,3 Prozent. Damit zeigt dieses Budget keinen
zuverlässigen Abruf ohne Positionshinweis.
