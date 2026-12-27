# Was ändert sich durch den GPU-Trainingslauf?

Das Training über je 1.024 Updates lief auf einer RTX 3060 im Median über drei
Startgraphen bei Büchern 3,89-mal und bei Geschichten 3,38-mal so schnell
wie auf einem einzelnen CPU-Kern des Ryzen 9 7900X. Die Laufzeitfaktoren
vergleichen jeweils gepaarte Trainingszeiten ohne Start und Validierung.
Parallel liefen weitere CPU-Experimente. Die Werte hängen von der Last,
dem kleinen Graphen und der Batchgröße ab.

## Qualität bei gleicher Auswertung auf der CPU

Je Korpus und Backend zählen 3 × 64 × 22 Vorhersagen. Die NLL wird in Nats
pro Ziel gemessen. Der [Versuchsplan](direct-cuda-protocol.md) legt
Einstellungen, Startwerte und Prüfschwellen fest. Alle sechs Paare
beginnen mit der gleichen NLL innerhalb des Paars.

| Validierung | CPU | CUDA |
| --- | ---: | ---: |
| Bücher, mittlere NLL | 3,5819333 | 3,5819329 |
| Bücher, Treffer | 694 | 694 |
| Geschichten, mittlere NLL | 0,6844119 | 0,6844183 |
| Geschichten, Treffer | 3.188 | 3.194 |
| Freie Geschichten mit richtigem Verb | 192/192 | 192/192 |
| Vollständig gültige freie Geschichten | 190/192 | 190/192 |
| Gültige Paare | 94/96 | 94/96 |

Beide Aufgaben erfüllen die vorab gesetzten Kriterien. Bei 32 von 192
freien Fortsetzungen unterscheiden sich die Wörter. In keinem Fall
ändert sich die Bewertung des Verbs oder der gesamten Fortsetzung. Die
exakte Zielfolge trifft die CPU achtmal und die GPU neunmal. Die Grammatik
lässt verschiedene Mittelsätze zu. Pro Start bleiben 32, 32 und 30
gültige Paare erhalten. Die drei Starts begründen keine allgemeine
Gleichwertigkeit.

## Rechenaufwand

Pro Zeile sind die Zeiten der drei Prozesse addiert. Die maximale
residente Speichermenge (RSS) bezieht sich auf den größten Einzelprozess.
Die Gesamtzeit enthält Start, GPU-Initialisierung, Training und Validierung.
Der CUDA-Pfad rechnet die Zellübergänge und die lokale Schreibdynamik
einschließlich der Ableitungen auf dem Gerät. Die Zielfunktion, die
Gradienten für die beobachteten Ports und die Optimierung bleiben auf
der CPU. Das Training verwendet je vier Folgen, je 22 Ziele und vier
Schritte pro Eingabe, insgesamt 90.112 Ziele je Start.

| Korpus und Backend | Training in s | Gesamt in s | Max. RSS in KiB |
| --- | ---: | ---: | ---: |
| Bücher CPU | 281,87 | 290,13 | 28.308 |
| Bücher CUDA | 72,22 | 81,30 | 279.320 |
| Geschichten CPU | 238,59 | 247,99 | 28.392 |
| Geschichten CUDA | 71,14 | 81,23 | 280.508 |

Der RSS umfasst keinen Grafikspeicher. [Die Implementierung im Framework](https://github.com/SirGator/NERVA/blob/main/docs/research/cuda-activity.md)
beschreibt die Speicherbelegung der Spuren. Der gemessene Vorteil gilt für
feste Graphen mit 1.000 Zellen, 16.000 Synapsen und 135 Ausgaben.
Experiment und Auswertung lassen sich getrennt starten.

~~~bash
python3 -B docs/benchmarks/tools/direct_cuda.py --books ../../Messungen/token-text/gutenberg-prose
python3 -B docs/benchmarks/tools/direct_cuda.py --report docs/benchmarks
~~~

[Einzelmessungen](direct-cuda.tsv) und [Fortsetzungen](direct-cuda-free.tsv)
enthalten die vollständigen Trainings- und Ausgabevergleiche. Alle
Ausgaben wurden hier mit dem CPU-Verfahren erzeugt. Die [gesonderte
Ausgabeprüfung](direct-replay.md) verwendet für beide Backends dieselben
eingefrorenen Parameter.

Der [Vergleich mit Strukturentwicklung](direct-plastic.md) ergänzt
lokales Oja-Lernen, Neurogenese, Synapsenbildung und Pruning.

## Textdateien mit kurzem Schlussabschnitt

Der Texttrainer kann Training und Validierung mit `--device 0` auf der GPU ausführen. Beim Batch mit unterschiedlich langen Ausschnitten verwendet er aufeinanderfolgende Gruppen gleicher Länge. Die Reihenfolge bleibt erhalten. Alle Gruppen sehen dieselben Gewichte. Die lokalen Oja-Summen werden nach der Zahl tatsächlich beobachteter Zeitschritte normiert, der Sprachverlust nach dem Gesamtgewicht aller Ziele. Der Optimierer führt ein gemeinsames Update aus. Eine kontrastive Gruppe aus zwei oder vier Beispielen muss innerhalb einer Gruppe gleicher Länge liegen.

Die Regression mit fünf unterschiedlich langen Beispielen, Gewichtung einzelner Ziele bis hin zu null und lokaler Plastizität prüft vier Updates mit gemeinsamer sowie zellspezifischer Dynamik. Die maximale Differenz zu den CPU-Werten über Verluste, Gewichte, interne Parameter und Optimierermomente betrug 2,99 · 10⁻⁸. Die getrennte Auswertungsprüfung über 218 Ziele ergab höchstens 7,46 · 10⁻⁹ Logitabweichung.

Der CLI-Test mit 64 Trainings- und 31 Validierungszeichen verwendet 17 direkte Eingänge und Ausgänge ohne BPE-Merges. Die Abschnitte im Training umfassen 23, 23 und 18 Tokens. Das sind 61 Vorhersagen je Update. Die Graphen beider Backends wuchsen von 100 Zellen und 800 Synapsen auf 103 und 806. Nach der Stabilisierung blieben 103 und 800. Nach zwölf Updates betrug die Validierungs-NLL auf beiden Backends gerundet 2,806683. Nach dem Laden lieferten alle vier Kombinationen aus Trainings- und Ausgabegerät die gleichen 24 frei erzeugten Zeichen. Der kurze Test prüft die technische Verarbeitung.

~~~bash
cargo test --release --locked --features cuda,checkpoint --lib fast_training::language:: -- --include-ignored --nocapture
cargo test --release --locked --features cuda,checkpoint --example train_neural -- --include-ignored --nocapture
~~~
