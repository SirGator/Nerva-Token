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

## Gepackte deklarative Batch-Auswertung

`evaluate_declarative_batch_packed` führt die Graphschritte
mehrerer Sequenzen gemeinsam aus. Die Kontexte laufen in
unabhängigen Interpreter-Sessions pro Sequenz. Der Ablauf
behält die ursprüngliche Reihenfolge auch bei unterschiedlichen
Sequenzlängen. Für die deklarative Auswertung startet jede Lane
mit demselben Seed wie ihr serieller Referenzlauf. Der native
gepackte Token-Pfad behält seine eigenen pro Lane abgeleiteten Seeds.

Das obige Kommando erfasst jetzt zusätzlich die beiden gepackten
Pfade. In der Wiederholungsmessung wurden alle fünf Pfade
aufgewärmt und in rotierender Reihenfolge gemessen.

| Neuronen | Backend | Seriell (ms) | Gepackt (ms) |
| ---: | :--- | ---: | ---: |
| 32 | CPU | 5,380 | 4,606 |
| 32 | CUDA | 44,333 | 7,553 |
| 256 | CPU | 37,776 | 34,389 |
| 256 | CUDA | 79,184 | 35,703 |

Batching beschleunigte den CUDA-Pfad um den Faktor 5,9
beziehungsweise 2,2, berechnet als Verhältnis der gemessenen
Mediane. Bei 256 Neuronen lag gepacktes CUDA
vor der seriellen CPU-Ausführung. Die gepackte CPU-Ausführung
war in beiden Größen am schnellsten. Die größte absolute
Verlustabweichung betrug erneut rund (1{,}19\cdot10^{-7}).
Die Treffermetriken stimmten für alle Messsequenzen überein.

[Rohdaten des gepackten Vergleichs](declarative-packed.csv)
