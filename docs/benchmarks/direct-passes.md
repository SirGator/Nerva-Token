# Wiederholungen und Batchgröße auf acht Büchern

Das direkte Netz erreicht auf den drei Validierungsbüchern nach zwölf
Durchgängen mit je 16 Blöcken pro Update die geringste abschließende NLL.
Die [Auswahlregel](direct-passes-protocol.md) betrachtet den letzten
Messpunkt. Der zwischenzeitliche Tiefstwert von 3,169158 im zehnten
Durchgang bleibt eine Beobachtung. Die Ergebnisse beziehen sich auf das
nächste Token bei gegebenem Präfix in Blöcken mit 22 Zielen.

## Auswahl mit drei Netzstarts

| Durchgänge | Blöcke je Update | NLL | Top 1 | Sekunden Training je Start | Gewinn je 100.000 Ziele |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 3,269088 | 17,86 % | 71,37 | 0,65005 |
| 1 | 16 | 3,294753 | 16,80 % | 53,57 | 0,64293 |
| 4 | 4 | 3,232791 | 18,99 % | 290,71 | 0,16503 |
| 4 | 16 | 3,198349 | 19,25 % | 220,43 | 0,16742 |
| 12 | 4 | 3,220613 | 19,53 % | 900,47 | 0,05529 |
| 12 | 16 | 3,174455 | 20,08 % | 661,63 | 0,05636 |

Jedes Netz sieht 360.448 verschiedene Zielpositionen je Durchgang.
Bei zwölf Durchgängen und Batch 16 sinkt der mittlere Verlust gegenüber
vier Durchgängen und Batch 16 um weitere 0,023894 Nats für 2.883.584
zusätzliche Zielübergänge. Alle drei Starts profitieren. Der auf die
verarbeiteten Ziele bezogene Gewinn seit Initialisierung fällt deutlich.
Bei 16 Blöcken ändert sich gegenüber vier Blöcken pro Update auch die
Zahl der Optimierungsschritte. Die Wirkung von Gradientenglättung und
Zahl der Updates lässt sich hier nicht getrennt bestimmen.

Das Trigramm erreicht 2,895971 Nats und 26,26 % Treffer. Das Viergramm
liegt bei 2,797269 und 31,45 %. Beide beruhen auf demselben Textbestand.
Der Abstand bleibt auch nach dem längeren Training groß.

Die 18 GPU-Läufe auf der RTX 3060 dauerten zusammen 6.675,95 Sekunden.
Der maximale RSS eines Kindprozesses betrug 291.284 KiB. Der höchste
abgetastete Prozesswert auf dem Gerät war 266 MiB. Andere Anwendungen
liefen gleichzeitig. Die archivierten Prüfsummen stimmen für alle 18
Graphen. Die Datei engine.sha256 identifiziert das für die Auswahl
genutzte Programm. Mit der Option `--binary` kann die Bestätigung
genau diese lokale Datei verwenden. Ohne diese Option baut der Treiber
aus dem aktuellen Quelltext.

[Kurven und Ressourcen](direct-passes-validation/results.tsv) ·
[Häufigkeitsmodelle](direct-passes-validation/frequencies.tsv)

```bash
python3 -B docs/benchmarks/tools/direct_passes.py --report docs/benchmarks/direct-passes-validation
python3 -B docs/benchmarks/tools/direct_passes.py --export-dir /tmp/nerva-selection
python3 -B docs/benchmarks/tools/direct_passes.py --confirm /tmp/nerva-selection --binary /tmp/nerva-selection/neural_signal --export-dir /tmp/nerva-confirmation
```

## Bestätigung auf vier neuen Büchern

Das Ergebnis bestätigt sich auf den Starts 14814 bis 14816 mit
derselben ausführbaren Datei wie in der Auswahl. Die vier Bücher
pg174, pg2701, pg1400 und pg1184 liefern je 11.264 Vorhersagen pro Netz.
Die 135.168 Entscheidungen je neuronaler Variante enthalten die
Wiederholungen derselben 45.056 Ziele auf drei Graphen. Alle sechs
eingefrorenen Graphen stimmen mit den gespeicherten Prüfsummen überein.

| Verfahren | Test-NLL | Top 1 |
|---|---:|---:|
| 1 Durchgang, Batch 4 | 3,289114 | 18,30 % |
| 12 Durchgänge, Batch 16 | 3,208044 | 19,92 % |
| Bigramm | 3,411120 | 13,92 % |
| Trigramm | 2,932823 | 25,90 % |
| Viergramm | 2,833532 | 30,93 % |

Der Vorteil gegenüber der neuronalen Referenz beträgt 0,081070 Nats.
Er liegt bei jedem Start über 0,078 Nats und tritt in jedem der vier
Buchmittel auf. Die Treffer steigen von 24.735 auf 26.928. Die
vorgegebene Schwelle wird auch gegenüber dem Bigramm überschritten.
Das Trigramm und das Viergramm erzielen bessere Werte. Das Ausschalten
der synaptischen Schreibvorgänge erhöht die NLL des länger trainierten
Netzes nur auf 3,208046. Eine bessere Nutzung dieses Kontextmechanismus
ist durch den Qualitätssprung hier nicht nachgewiesen.

Der längere Lauf verarbeitet zwölfmal so viele Ziele und benötigt im
Mittel 535,31 statt 63,52 Sekunden Training je Start. Die sechs Prozesse
liefen insgesamt 1.835,66 Sekunden bei maximal 289.960 KiB RSS und
abgetasteten 234 MiB Gerätespeicher je Prozess.

[Testwerte](direct-passes-test/results.tsv) ·
[Vergleichsmodelle](direct-passes-test/frequencies.tsv)

```bash
python3 -B docs/benchmarks/tools/direct_passes.py --report docs/benchmarks/direct-passes-test --confirm docs/benchmarks/direct-passes-validation
```
