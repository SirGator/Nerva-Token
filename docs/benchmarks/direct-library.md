# Welche Buchausschnitte lohnen sich bei gleichem Übungsbudget?

Bei 360.448 Vorhersagezielen pro Lauf erreicht das abwechselnde Training auf acht Büchern den geringsten mittleren Validierungsverlust. Es verwendet mehr unterschiedliche Ausschnitte als die Ein-Buch-Referenz. Der reine Vorteil gegenüber global gemischten, ansonsten identischen Beispielen beträgt nur 0,0071 Nats pro Ziel.

## Auswahl auf drei Büchern

Das [Protokoll](direct-library-protocol.md) legt die Auswahl vor der Messung fest. Alle 15 Graphen mit 526 Zellen, 32.000 Synapsen und 135 direkten Eingangs- und Ausgangsneuronen haben einen festen Aufbau und lernen durch drei Phasen. Der Startgraph ist für jede Strategie bei gleichem Startwert identisch. Gemessen wird mit gegebenem korrektem Präfix. Pro Zeile der Tabelle fließen je 5.632 Positionen aus drei Validierungsbüchern und drei Netzwerkstarts ein.

| Strategie | Verschiedene Blöcke | NLL nach 1.024 Updates | Nach 2.048 | Nach 4.096 | NLL-Rückgang pro 100.000 Ziele | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| single | 2.048 | 3,6390 | 3,4926 | 3,4075 | 0,6491 | 17,86 % |
| diverse | 2.048 | 3,5529 | 3,4265 | 3,3286 | 0,6710 | 18,07 % |
| full | 16.384 | 3,5618 | 3,4075 | 3,2799 | 0,6845 | 17,89 % |
| interleaved | 16.384 | 3,5730 | 3,3951 | **3,2728** | 0,6865 | 17,83 % |
| blocked | 16.384 | 3,6836 | 3,4667 | 3,3902 | 0,6539 | 16,26 % |

Die mittlere NLL vor dem ersten Update beträgt 5,7473. Bei gleicher Zahl verschiedener Blöcke senkt die Quellenvielfalt den Endverlust um 0,0789. Weitere 0,0487 kommen beim Wechsel von acht Wiederholungen zu mehr verschiedenen Blöcken mit globaler Mischung hinzu. Die Präsentation ganzer Bücher nacheinander ist um 0,1174 schlechter als das Abwechseln. Diese Vergleiche gelten für die gewählten Buchausschnitte und das feste Budget. Bei der Top-1-Genauigkeit führt diverse. Beim einzelnen Validierungsbuch pg12 liegt single mit 3,1727 vor interleaved mit 3,2129.

Für dieselben Trainingsblöcke wie bei interleaved erreicht das geglättete Bigramm 3,3857 Nats, das Trigramm 2,8960 und das Viergramm 2,7973. Das direkte neuronale Modell hat beim Viergramm noch einen Rückstand von 0,4756 Nats pro Ziel. Interleaved wird anhand der NLL für die unabhängige Bestätigung ausgewählt.

Die Trainingszeit der 15 Läufe summiert sich auf 4.656,22 Sekunden. Die Prozesse liefen insgesamt 5.530,48 Sekunden mit maximal 290.552 KiB RSS je Prozess und bis zu 138 MiB beobachteter GPU-Belegung des jeweiligen Prozesses. Die Validierung lief auf der CPU. Weitere Arbeiten nutzten zeitweise dieselbe GPU. Alle 15 Modellprüfsummen wurden anhand der getrennt gespeicherten Archive kontrolliert.

[Verluste, Treffer und Ressourcen](direct-library-validation/results.tsv) · [Häufigkeitsmodelle](direct-library-validation/frequencies.tsv) · [Datenaufteilung](../../examples/neural_signal/library/data.rs)

~~~bash
python3 -B docs/benchmarks/tools/direct_library.py --report docs/benchmarks/direct-library-validation
python3 -B docs/benchmarks/tools/direct_library.py --export-dir /tmp/new-library-validation
~~~
