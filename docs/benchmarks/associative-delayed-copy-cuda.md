# CPU- und CUDA-Profil der assoziativen Token-Readouts

```sh
cargo run --locked --release --features cuda --example memory_copy -- --associative-profile-cuda
```

Der Lauf reproduziert die CPU-Trainingskonfiguration des
[Qualitätsvergleichs](associative-delayed-copy.md) auf einem AMD
Ryzen 9 7900X und einer NVIDIA GeForce RTX 3060. Die Trainingszeit
umfasst 20 Batch-Updates inklusive Aufnahme und Rückwärtslauf
der Tapes. CPU und CUDA inferieren mit demselben trainierten Modell.
CUDA verwendet die kompakte Synapsenaggregation für den Backbone.
Der diagonale und der assoziative Speicher bleiben auf der CPU.

Pro Modell, Seed und Backend gibt es einen Aufwärmdurchlauf und
drei gemessene Durchläufe über die zwölf Validierungssequenzen.
Die Messung erfasst `forward` pro Token einschließlich
Speicherreadout, Vokabularprojektion und nötiger Transfers.
Backend-Wechsel und Sitzungsinitialisierung liegen außerhalb
der Zeitmessung. Die Reihenfolge der beiden Backends variiert
deterministisch mit dem Seed. Ein weiterer Durchlauf vergleicht
alle Logits aller Validierungssequenzen.

Die Tabelle zeigt Mediane über fünf Seeds. Die p95-Spalte ist
der Median der fünf pro Seed berechneten p95-Werte. Die
[Rohdaten](associative-delayed-copy-cuda.csv) enthalten auch
p50 und die maximale absolute Logit-Abweichung.

| Verzögerung | Readout | CPU-Training (ms) | CPU Token/s | CUDA Token/s | CPU p95 (µs) | CUDA p95 (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | baseline | 318,0 | 254.736 | 24.969 | 3,99 | 52,05 |
| 16 | diagonal | 317,1 | 255.067 | 24.911 | 3,94 | 52,18 |
| 16 | additive | 342,6 | 234.997 | 24.989 | 4,38 | 52,12 |
| 16 | delta | 345,0 | 238.981 | 24.818 | 4,27 | 52,39 |
| 64 | baseline | 991,7 | 254.608 | 24.913 | 3,99 | 52,13 |
| 64 | diagonal | 957,5 | 252.141 | 24.922 | 4,10 | 52,16 |
| 64 | additive | 1.035,0 | 236.194 | 24.827 | 4,33 | 52,30 |
| 64 | delta | 1.044,2 | 235.557 | 24.873 | 4,30 | 52,18 |

In allen acht Vergleichen hat die CPU den höheren Durchsatz.
Die größte beobachtete absolute Abweichung der Logits beträgt
2,861 × 10⁻⁶. Das Profil gilt für den 32-Neuronen-Backbone
mit vier internen Schritten und jeweils einer aktiven Sequenz.
Die Zahlen messen den gesamten Pfad, einschließlich
Kernelstarts und Transfers. Aussagen über größere Modelle
oder gebündelte Inferenz benötigen eigene Messungen.
