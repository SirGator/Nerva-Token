# Strukturelles Training auf CPU und GPU

Der direkte Graph durchläuft auf beiden Rechenwegen Entwicklung,
Stabilisierung und Fine-Tuning. Beim [Versuch mit Büchern](h108.md)
weichen die mittleren Verluste um weniger als 0,000001 Nats ab.
Bei den Geschichten enden die Durchläufe mit verschiedenen freien
Antworten, obwohl die Anzahlen der Zellen und Synapsen übereinstimmen.

| Aufgabe | Ausführung | NLL | Richtige Folgetokens /4.224 | Gültige freie Satzpaare /96 |
|---|---|---:|---:|---:|
| Bücher | CPU | 3,5347064 | 716 | – |
| Bücher | CUDA | 3,5347068 | 716 | – |
| Geschichten | CPU | 0,664520 | 3.188 | 86 |
| Geschichten | CUDA | 0,666379 | 3.196 | 82 |

Bei 123 von 192 Geschichten stimmt der erzeugte Text vollständig
überein. Unter den 69 verschiedenen Ausgaben sind 61 in beiden
Varianten gültig, fünf nur auf der CPU und eine nur auf der GPU.
Die übrigen zwei sind beiderseits ungültig. Schon nach 256 Updates
beträgt bei Start 14102 der Abstand der Verluste 0,0145 Nats.
Mit drei Starts lässt sich daraus keine systematische
Qualitätsrangfolge ableiten.

## Kontrollen

Alle 24 Messzeilen auf der CPU stimmen inhaltlich mit dem bisherigen
vollständigen H108-Arm überein, ebenso alle 192 freien Antworten.
Zeiten und Speicherwerte sind von dieser Prüfung ausgenommen. Das
Training beginnt mit 1.000 Zellen, 16.000 Synapsen und je 135 festen
Ein- und Ausgabezellen. Jeder Lauf verarbeitet 90.112 Ziele. In der
Entwicklung können höchstens 1.064 Zellen **gleichzeitig** vorhanden
sein. Bei den Büchern scheiden ein bis drei Zellen schon in dieser
Phase aus. Das erklärt 65 bis 67 Geburten. Der erste Auswerter hatte
fälschlich insgesamt 64 vorausgesetzt und stoppte nach dem Training.
Die korrigierte Prüfung kontrolliert die Bilanz und die Obergrenze
sowie das Ende der Neurogenese nach Update 256 anhand derselben
Rohdaten. Nach Update 512 bleibt die Struktur unverändert.

Der [Versuchsplan](direct-plastic-protocol.md) beschreibt die
Arbeitsteilung. Die folgenden Werte sind Summen der Laufzeiten von je
drei Prozessen und jeweils das größte RSS. Mehrere Aufgaben teilten
sich CPU und GPU. Für den Geschwindigkeitsvergleich mit fester
Topologie gibt es eine [separate Messung](direct-cuda.md).

| Aufgabe | Ausführung | Training in s | Gesamt in s | Max. RSS in KiB |
|---|---|---:|---:|---:|
| Bücher | CPU | 387,54 | 397,90 | 37.896 |
| Bücher | CUDA | 168,59 | 180,90 | 292.000 |
| Geschichten | CPU | 331,13 | 343,17 | 38.072 |
| Geschichten | CUDA | 156,25 | 168,96 | 291.704 |

~~~bash
python3 -B docs/benchmarks/tools/direct_plastic.py
python3 -B docs/benchmarks/tools/direct_plastic.py --report docs/benchmarks --compare-h108 docs/benchmarks
~~~

[Verläufe](direct-plastic.tsv) · [Antworten](direct-plastic-free.tsv)
