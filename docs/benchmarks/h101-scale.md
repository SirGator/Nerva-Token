# H101 · Eine Million Zellen und 32.768 direkte Tokenports

Ein einzelner CPU-Pilot kombiniert eine Million Zellen,
vier Millionen Kanten und 32.768 Token-IDs. Derselbe Prozess
berechnet je zwei Vorhersagen und ein Fast-Update pro
Trainingsphase. Die Eingabe- und Ausgabematrizen entfallen
vollständig. Je Token existiert eine Eingabe-ID und eine
Ausgabe-ID. Ihre Zeilenindizes und IDs benötigen zusammen
**1 MiB**. [Rohdaten](h101-scale.tsv) ·
[Programm](../../examples/neural_token_scale.rs)

| Phase | Zellen danach | Kanten danach | Sekunden | Prozessspitze |
|---|---:|---:|---:|---:|
| Aufbau und Kalibrierung | 1.000.000 | 4.000.000 | 9,49 | 6,47 GiB |
| Zwei Vorhersagen | 1.000.000 | 4.000.000 | 0,31 | 6,47 GiB |
| Entwicklung | 1.000.001 | 4.000.001 | 7,51 | 9,53 GiB |
| Stabilisierung | 1.000.001 | 4.000.000 | 7,54 | 9,62 GiB |
| Fine-Tuning | 1.000.001 | 4.000.000 | 2,93 | 9,62 GiB |

Der Startgraph verbraucht je Zelle vier ausgehende Kanten.
Er verwendet den nicht ringförmigen Graphen aus
[`seed_graph`](../../src/model/neural_token.rs).
Die Sequenz besteht aus den Token-IDs 0, 16.384 und 32.767.
Jedes der beiden Ziele bewertet das ganze Vokabular.
Im ersten Schritt entstehen ein Relais und zwei Kanten
an einem gewählten Pfad. Gleichzeitig entfernt Pruning
eine schwache Kante. Der zweite Schritt entfernt eine
weitere Kante und erzeugt keine Zelle. Der dritte Schritt
beendet den Piloten mit derselben Topologie. Die
Portlisten werden nach jedem Update exakt verglichen.
Ein abschließender Generierungsschritt verwendet denselben
Strom wie das Eingabetoken.

Die `VmHWM`-Spitze umfasst Graphkopien, Gradienten, lokale
Plastizität, BPTT und Optimierer. Sie beschreibt die
konkrete kurze Folge auf einem Ryzen 9 7900X.
Die Ausführung zeigt die gemeinsame technische Größe.
Sprachqualität und Ressourcenverbrauch langer Folgen
werden dafür separat benötigt.

## GPU-Pfad

Eine RTX 3060 führt den hybriden Fast-Schritt eines direkten
Graphen mit 1.024 Zellen und 135 Tokens aus. Der vollständige
Verlust für zwei Ziele beträgt in CPU und CUDA 4,909199238 Nats.
Eine zweite CUDA-Variante verwendet kompakte Aggregation bei
der Inferenz. [GPU- und CPU-Messzeilen](h101-cuda.tsv)

Die hybride Variante führt die Zellübergänge auf der GPU aus.
Synapsenschreibung, Rückwärtsrechnung und Optimierer laufen auf
dem Host. Wachstum, Pruning und lokale Oja-Updates verwenden
im aktuellen Fast-Training den CPU-Pfad. Kompakte CUDA-Aggregation
ist als Inferenzmodus getestet.

~~~bash
bash docs/benchmarks/tools/h101_scale_reproduce.sh
bash docs/benchmarks/tools/h101_scale_reproduce.sh --cuda
~~~

Die Reproduktion vergleicht alle diskreten Werte und Verluste.
Zeit und Prozessspitze werden neu gemessen.
Der kombinierte Millionentest wurde vollständig ausgeführt
und bei einem zweiten Lauf in diesen Feldern reproduziert.
