# Größe und Kontaktzahl beim direkten Sprachtraining

Bei gleichem Training auf 360.448 Zielübergängen erzielt die Kombination
aus **1.730 Zellen und 32.000 Synapsen** auf der Validierung den
kleinsten Verlust. Bei 1.000 Zellen schadet die gleiche Verdopplung
der Synapsenzahl. Allein eine bessere Erreichbarkeit zwischen Ein- und
Ausgabe sagt die Qualität also kaum voraus.

## Validierung

Jeder Wert ist das Mittel der drei Starts 14601 bis 14603. Die
Trefferquote ist der Anteil der 16.896 Vorhersagen, bei denen das
aktivste Ausgabeneuron dem folgenden Token entspricht. Die Abdeckung
gibt an, welcher Anteil der 135 × 135 möglichen Eingang-Ausgang-Paare
über genau eine Zwischenzelle verbunden ist. Die Verlustwerte stammen
aus 256 Blöcken von pg12 nach dem Training auf 2.048 Blöcken von pg11.

| Zellen | Synapsen | Wege über eine Zwischenzelle | Abdeckung | NLL nach 1.024 Updates | NLL nach 4.096 Updates | Treffer |
|---:|---:|---:|---:|---:|---:|---:|
| 526 | 16.000 | 113.800 | 99,93 % | 4,8095 | 4,5472 | 5,55 % |
| 526 | 32.000 | 455.365 | 100 % | 4,8948 | 4,6409 | 2,89 % |
| 1.000 | 16.000 | 39.866 | 90,20 % | 3,6929 | 3,4254 | 19,45 % |
| 1.000 | 32.000 | 159.632 | 100 % | 4,8712 | 4,5706 | 4,26 % |
| 1.730 | 16.000 | 19.872 | 67,26 % | 3,8878 | 3,6223 | 18,24 % |
| 1.730 | 32.000 | 80.076 | 98,96 % | 4,2997 | 3,3148 | 19,37 % |

Der gewählte Graph liegt nach 1.024 Updates noch hinter der Referenz.
Nach 4.096 Updates verbessert er die NLL um 0,1106 Nats. Die Referenz
erzielt 15 mehr richtige Vorhersagen. Die Auswahl folgt der
[vorab bestimmten NLL](direct-density-protocol.md). Bei gleicher Zahl
der Übergänge verarbeitet der größere Graph doppelt so viele
Synapsenbeiträge. Die 18 CUDA-Läufe benötigten zusammen 5.111,09 s
Prozesslaufzeit bei paralleler Ausführung und höchstens 298.548 KiB RSS
je Prozess. Die [Aktivitätsmessungen](direct-response.md) untersuchen
die anfängliche Sättigung bei den schlechteren Varianten.

~~~bash
python3 -B docs/benchmarks/tools/direct_density.py --report docs/benchmarks/direct-density-validation.tsv
~~~

[Verläufe und Ressourcen](direct-density-validation.tsv)
