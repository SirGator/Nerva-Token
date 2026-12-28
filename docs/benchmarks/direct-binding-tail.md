# Gruppierung der Beispiele im letzten Viertel

**Keine der vier neuen Gruppierungen verbessert die bisherige Folge.**
Bei identischen Startparametern und Beispielen löst die zufällige
Referenz in der Validierung 119 von 144 Fragepaaren. Die stärkste
Alternative erreicht 114. Die Voraussetzung für eine zusätzliche
Bestätigung mit neuen Tiernamen ist damit verfehlt.

Jede der 15 Fortsetzungen beginnt beim [gespeicherten Zwischenstand](direct-binding-tail/prefix.tsv)
des zugehörigen Graphen nach 9.072 Updates. Die weiteren 3.024
Updates sind bis auf die [Gruppierung der Zeilen](direct-binding-tail-protocol.md)
identisch. Die Referenz liefert wieder dieselben Parameterprüfsummen
und freien Validierungsantworten wie die frühere gate27-Folge.

| Gruppierung | Fragepaare je 48 für 14701 / 14702 / 14703 | Alle acht Antworten je Tierpaar, insgesamt von 36 | Mittlere Verb-NLL | Fragepaare ohne neue Spuren von 144 |
|---|---:|---:|---:|---:|
| random | 40 / 39 / 40 | 18 | 0,15933 | 11 |
| paired | 40 / 32 / 38 | 16 | 0,23214 | 6 |
| balanced | 39 / 37 / 38 | 19 | 0,19427 | 8 |
| crossed | 30 / 35 / 33 | 10 | 0,25221 | 10 |
| reversed | 35 / 33 / 38 | 13 | 0,22148 | 8 |

Die [Analyse der ersten Verbwahl](direct-binding-tail/margins.tsv)
zeigt 54 von 72 vollständige Vierergruppen für random und 55 für
paired sowie balanced. Die Zahl der Fälle, in denen eine reine
Verschiebung der Grenze zwischen zwei Kandidaten reichen würde,
bleibt bei allen dreien 11. Die kleine Verbesserung bei der ersten
Entscheidung überträgt sich also nicht auf die vollständige freie
Fortsetzung. Es gab keinen Eingriff in die Ausgaberegel. Die Auswahl
betrifft diese Validierungsaufgabe und drei Startwerte.

Die [Laufdaten](direct-binding-tail/results.tsv) und
[Einzelantworten](direct-binding-tail/free.tsv) enthalten auch
Kontrollen ohne Schreiben. Die CPU-Prozesslaufzeiten summieren sich
auf 5.620,43 s für die drei gemeinsamen Vorläufe, 9.074,80 s für die
Fortsetzungen und 15,95 s für die zusätzliche Diagnose. Mehrere
Prozesse liefen parallel. Maximaler RSS pro Prozess 184.584 KiB.

```sh
python3 -B docs/benchmarks/tools/direct_tail.py --report docs/benchmarks/direct-binding-tail
python3 -B docs/benchmarks/tools/direct_tail.py --prefix /tmp/nerva-prefix
python3 -B docs/benchmarks/tools/direct_tail.py --resume /tmp/nerva-prefix --output /tmp/nerva-tail --jobs 6
```
