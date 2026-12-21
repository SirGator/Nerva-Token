# Dichte und Top-k-Attention bei verzögertem Kopieren

```sh
cargo run --locked --release --example attention_copy
```

Der Versuch verwendet denselben Generator und dieselben disjunkten
Payload-Splits wie der [Speichervergleich](multiscale-delayed-copy.md).
Die drei Varianten behalten pro Query einen Key, vier Keys oder
das vollständige kausale Fenster. Je Verzögerung und Seed beginnen
sie am selben kontinuierlichen 32-Neuronen-Modell mit vier internen
Schritten pro Token. Alle erhalten 20 Trainingsupdates und dieselbe
Zahl trainierbarer Parameter. Trainiert und bewertet werden jeweils
die vier Zieltoken im Kopiersuffix.

Alle Varianten erhalten dieselbe Aufgabeninformation. Der initiale
relative Bias beträgt 2,0 am bekannten Kopierabstand und 0,0 an
den übrigen Abständen. Diagonale Query-, Key- und Value-Projektionen
sowie der relative Bias werden mittrainiert. Der Attention-Anteil
beträgt 0,5. Der Versuch untersucht damit, wie Varianten mit einem
vorgegebenen Positionshinweis umgehen.

Die Pareto-Auswahl minimiert Validierungsverlust, Parameterzahl und
die Obergrenze für ausgewählte Keys. Erst nach der Auswahl werden
die drei Varianten auf dem Testsplit ausgewertet. Das Key-Limit
misst die Größe der Attention-Auswahl. Alle Varianten berechnen
weiterhin die Scores aller sichtbaren Keys und halten das ganze
KV-Fenster. Laufzeit und Gesamtspeicher sind eigene Messgrößen.

Gemessen auf CPU mit NERVA `08dcc13` und NERVA Token `ecfe0c4`.
Die [Einzelwerte](top-k-delayed-copy.csv) enthalten fünf Seeds und
beide Splits für jeweils 16 und 64 zusätzliche Trenntoken.

| Zusätzliche Trenntoken | Keys | Validierungsverlust | Testverlust | Testgenauigkeit |
| ---: | --- | ---: | ---: | ---: |
| 16 | Top-1 | 1,0772 | 1,0879 | 39,0 % |
| 16 | Top-4 | 1,0880 | 1,0996 | 27,7 % |
| 16 | Dicht | 1,1128 | 1,1229 | 28,3 % |
| 64 | Top-1 | 1,0772 | 1,0879 | 39,0 % |
| 64 | Top-4 | 1,0880 | 1,0996 | 27,7 % |
| 64 | Dicht | 1,1261 | 1,1371 | 28,0 % |

Top-1 liegt für beide Verzögerungen allein auf der Validierungsfront.
Die erreichte Genauigkeit liegt über der Referenz von 33,3 Prozent
einer gleichverteilten Vorhersage über die drei Nutzsymbole, bleibt
aber weit von zuverlässigem Kopieren entfernt. Bei Top-1 hat der
gewählte Key Softmax-Gewicht eins. Innerhalb einer festgehaltenen
Auswahl verschwinden daher die direkten Score-Gradienten.
Der Test begründet keine Aussage zum Erlernen der Positionsregel
ohne den gemeinsamen Positionshinweis.
