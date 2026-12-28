# Kleine Unterschiede werden beim Schreiben verstärkt

Auf den ersten 256 Aufgaben des [Wortversuchs](direct-local-live.md)
tritt die erste messbare Abweichung **vor der ersten unterschiedlichen
Freisetzung** auf. Auch eine CPU-Rechnung mit den auf CUDA aufgezeichneten
Freisetzungszeitpunkten weicht von der GPU ab. Bereits eine geringfügige
Änderung der Eingabestärke auf der CPU erzeugt Abweichungen ähnlicher
Größe. Dies spricht für eine Empfindlichkeit der Dynamik.

## Zeitliche Reihenfolge

Wir spielen die beiden erlernten Zuordnungen des Graphen 15934
gemäß [Prüfplan](direct-local-drift-protocol.md) mit denselben
1.024 Wörtern erneut ab. Alle fünf Logits der ursprünglichen
Farb- und Punktentscheidungen stimmen pro Gerät exakt mit dem
früheren Archiv überein. Die CPU mit separat geführtem eigenem
Zeitgeber reproduziert jeden Zell- und Spurenwert der normalen
CPU-Sitzung. Für den Eingriff ändern wir ausschließlich die Maske
der freisetzenden Quellen. Werte stammen weiterhin aus der CPU.

| Beobachtung bei α = 0,13, m = −12, a = −8 | Zuordnung 0 | Zuordnung 1 |
|---|---:|---:|
| Erster Tick mit einer Zellabweichung über 0,00001 | 649 | 762 |
| Erster Tick mit verschiedener Freisetzung | 1.609 | 2.269 |
| Abweichende Freisetzungen von 1.048.576 Entscheidungen | 13 | 40 |
| Größte Logitabweichung CPU gegen CUDA | 0,016457 | 0,019850 |
| CPU mit CUDA-Zeiten gegen CUDA | 0,016457 | 0,019856 |
| CPU mit CUDA-Zeiten gegen normale CPU | 0,0000013 | 0,008842 |
| CPU mit nächsthöherer FP32-Eingabestärke gegen normale CPU | 0,020870 | 0,013138 |

Die unterschiedlichen Zeitpunkte können später selbst eine Rolle
spielen. Die erste Abweichung erklären sie hier nicht. Bei den Logits
betrachten wir die beiden Entscheidungspunkte je Aufgabe. Bei den
Zellabweichungen betrachten wir alle 256 Neuronen zu jedem Tick.

## Schreibtätigkeit

Jede Zeile verwendet erneut die vollständigen korrekten Sätze als
Eingabe. Die letzten beiden Spalten zählen die korrekten einzelnen
Entscheidungen auf dieser vorgegebenen Vorgeschichte. Beide Geräte
sowie die beiden CPU-Eingriffe ergeben dafür dieselben Summen.

| Regel | Max. Logitabweichung 0 | Max. Logitabweichung 1 | Korrekt 0 / 512 | Korrekt 1 / 512 |
|---|---:|---:|---:|---:|
| Gedämpft | 0,016457 | 0,019850 | 512 | 512 |
| Ohne Schreiben | 0,0000007 | 0,0000008 | 512 | 512 |
| Schwächer mit α = 0,026 | 0,003894 | 0,004580 | 512 | 512 |
| Ohne Abhängigkeit von der bisherigen Spur | 0,0000010 | 0,0000016 | 352 | 375 |

Die letzte Zeile lässt die Freisetzungen und die Wirkung der Spuren
auf die Signalübertragung aktiv. Nur m und a werden auf null gesetzt.
Das isoliert einen Zusammenhang mit der Rückwirkung auf den Zuwachs.
Es belegt weder einen Backend-Fehler noch eine Instabilität aller
Graphen. Der [Folgeversuch](direct-local-bounds-protocol.md)
untersucht eine rechnerisch begrenzte Alternative.

## Reproduktion

[Protokolle jedes Ticks und Prozessmessungen](direct-local-drift).
Zwei Prozesse einschließlich Training und Diagnose, 9,82 CPU-Sekunden
und höchstens 269.880 KiB RSS. Die Aufzeichnung der GPU enthält hier
zusätzlich die internen Zustände und Zeitpunkte. Sie dient nur der
Diagnose. Der fortlaufende Textbetrieb benötigt diese Historie nicht.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint,cuda
python3 -B docs/benchmarks/tools/direct_local_drift.py
python3 -B docs/benchmarks/tools/direct_local_drift.py --collect /tmp/new-drift
~~~
