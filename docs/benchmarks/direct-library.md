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

## Bestätigung auf vier weiteren Büchern

Das gemischte Training auf acht Büchern senkt die mittlere NLL pro Token
um **0,2023 Nats** gegenüber acht Durchgängen durch dieselben 2.048
Blöcke eines Buches. Auf den drei neuen Starts 14804, 14805 und 14806
beträgt der Vorteil jeweils 0,2094, 0,2024 und 0,1950. Der Unterschied
übersteigt die vorab gewählte Schwelle von 0,02. Der Einzelvergleich
verändert sowohl die Zahl der Quellen als auch die Zahl verschiedener
Lernblöcke und ihre Anordnung.

| Training | pg46 | pg76 | pg345 | pg98 | Mittlere NLL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| single | 3,4745 | 3,3368 | 3,4410 | 3,4871 | 3,4349 | 17,21 % |
| interleaved | 3,2519 | 3,1998 | 3,2189 | 3,2597 | **3,2326** | **18,54 %** |

Pro Start und Bedingung sind es viermal 11.264 Vorhersagen. Die
Wiederholungen verwenden dieselben Bücher. Die Modelle mit bis zu
zwei, drei und vier aufeinanderfolgenden Tokens erhalten jeweils
genau dieselben 16.384 verschiedenen Lernblöcke wie interleaved.

| Vergleich | NLL | Top-1 | NLL des Vergleichs abzüglich NLL des Netzes |
|---|---:|---:|---:|
| Bigramm | 3,3398 | 14,44 % | +0,1073 |
| Trigramm | 2,8236 | 26,51 % | −0,4090 |
| Viergramm | 2,7167 | 31,86 % | −0,5159 |

Das direkte Netz übertrifft das Bigramm bei allen drei Starts.
Die beiden längeren Häufigkeitsmodelle führen weiterhin deutlich.
Beim Abschalten neuer synaptischer Spuren für die Prüfung ändert sich
der mittlere Verlust von 3,232583 auf 3,232588. Die Messung liefert
wenig Evidenz dafür, dass diese Spuren die Vorhersage in den kurzen
Blöcken unterstützen. Eine Aussage über lange freie Generierung wäre
damit nicht begründet.

Die sechs Prozesse benötigten zusammen 1.229,65 s, davon 423,42 s
für die Updates. Die Messung lief mit der [optimierten CUDA-Aufteilung](direct-launch.md)
und wiederverwendeten Graphindizes, die Auswertung weiterhin auf der CPU.
Maximaler RSS pro Prozess 290.812 KiB, beobachtete GPU-Belegung pro
Prozess bis zu 138 MiB. Alle sechs gespeicherten Graphen samt
Tokenizer stimmen mit den archivierten SHA-256-Prüfsummen überein.

[Einzelmessungen](direct-library-test/results.tsv) ·
[Kontrollen](direct-library-test/frequencies.tsv) ·
[Folgeversuch mit mehreren Durchgängen](direct-passes-protocol.md)

~~~bash
python3 -B docs/benchmarks/tools/direct_library.py --confirm docs/benchmarks/direct-library-validation --report docs/benchmarks/direct-library-test
python3 -B docs/benchmarks/tools/direct_library.py --cuda-reuse --confirm docs/benchmarks/direct-library-validation --export-dir /tmp/new-library-test
~~~
