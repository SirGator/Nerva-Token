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
