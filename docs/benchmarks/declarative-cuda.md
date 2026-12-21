# Deklarative Token-Inferenz auf CPU und CUDA

Der deklarative Graph verwendet das gesetzte CUDA-Backend
für die kontinuierlichen Graphschritte. Die State-Space-
Speicher, der Planinterpreter und die Logit-Projektion laufen
in diesem Versuch auf dem Host.

```bash
cargo run --release --locked --features cuda,checkpoint --example declarative_cuda
```

Der Versuch lädt je Graph dasselbe deklarative INT8-Synapsenarchiv
für alle drei Backends. Die Graphen haben 32 oder 256 Neuronen,
vier Kanten pro Neuron und vier interne Schritte pro Token.
Die Archive stammen aus deterministisch initialisierten
Modellen mit Seed 17. Es geht um Ausführungskosten und
numerische Parität. Trainierte Modellqualität wird hier nicht
bewertet. Die 15 Testsequenzen stammen aus dem Kopierdatensatz
mit Verzögerung 64. Der Durchsatz zählt alle 1.080 ausgeführten
Tokens je Messung einschließlich Präfixen. Pro Backend
erfolgt ein Aufwärmlauf und fünf Messungen mit rotierender
Reihenfolge. Die Tabelle zeigt die Mediane inklusive
Planaufbau sowie Session-Erzeugung.

| Neuronen | Backend | Median (ms) | Tokens/s |
| ---: | :--- | ---: | ---: |
| 32 | CPU | 5,497 | 196.464 |
| 32 | CUDA | 44,625 | 24.202 |
| 32 | CUDA mit kompakter Aggregation | 114,642 | 9.421 |
| 256 | CPU | 38,224 | 28.255 |
| 256 | CUDA | 79,652 | 13.559 |
| 256 | CUDA mit kompakter Aggregation | 143,260 | 7.539 |

Messung unter Linux auf Ryzen 9 7900X und RTX 3060 mit
Treiber 620.85.02. Die Trefferzahlen aller ausgewerteten
Sequenzen stimmten überein. Die größte absolute
Verlustabweichung betrug rund (1{,}19\cdot10^{-7}).
Die CPU war bei beiden getesteten Graphgrößen schneller.
Die Zahlen gelten für seriell ausgeführte Sequenzen dieses
deklarativen Plans und bestimmen keinen Umschlagpunkt für
größere oder gepackte CUDA-Workloads.

[Rohdaten](declarative-cuda.csv)
