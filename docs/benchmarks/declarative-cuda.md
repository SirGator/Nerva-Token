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

## Skalierung nach Graphgröße und Batchbreite

```bash
cargo run --release --locked --features cuda,checkpoint --example declarative_cuda -- --scaling
```

Der Skalierungslauf verwendet dieselbe Konfiguration mit
32, 256, 1.024 und 4.096 Neuronen sowie 1, 4 und 15
Sequenzen pro Batch. Verschiedene Batchbreiten verwenden
Präfixe desselben Testsets. Innerhalb einer Zeile lesen
beide Backends dasselbe Archiv und dieselben Sequenzen.
Die Rohdaten enthalten alle fünf Ausführungspfade, inklusive
der seriellen und kompakten CUDA-Referenzen.

| Neuronen | Sequenzen | CPU gepackt (ms) | CUDA gepackt (ms) | CPU-Zeit ÷ CUDA-Zeit |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 0,322 | 2,921 | 0,110 |
| 32 | 4 | 1,228 | 3,916 | 0,314 |
| 32 | 15 | 4,582 | 7,548 | 0,607 |
| 256 | 1 | 2,294 | 5,064 | 0,453 |
| 256 | 4 | 9,216 | 13,203 | 0,698 |
| 256 | 15 | 34,408 | 35,701 | 0,964 |
| 1.024 | 1 | 9,211 | 13,166 | 0,700 |
| 1.024 | 4 | 36,875 | 37,648 | 0,979 |
| 1.024 | 15 | 139,360 | 127,661 | 1,092 |
| 4.096 | 1 | 37,441 | 38,590 | 0,970 |
| 4.096 | 4 | 149,470 | 139,673 | 1,070 |
| 4.096 | 15 | 561,623 | 506,665 | 1,108 |

Auf dem Ryzen 9 7900X und der RTX 3060 war gepacktes CUDA
bei 1.024 Neuronen und 15 Sequenzen sowie bei 4.096 Neuronen
und 4 oder 15 Sequenzen schneller als gepackte CPU-Ausführung.
Die Rangfolge nahe bei 1,0 kann sich bei einer Wiederholung
ändern. Über alle 60 Rohdatenzeilen stimmten die Trefferzahlen
mit der seriellen CPU-Referenz überein. Die größte absolute
Verlustabweichung betrug (4{,}77\cdot10^{-7}).
Der Skalierungslauf verwendet vier Kanten pro Neuron und
vier interne Schritte pro Token. Er bestimmt daher keine
allgemeine Auswahlgrenze für andere Topologien oder Geräte.

[Rohdaten des Skalierungslaufs](declarative-cuda-scaling.csv)
