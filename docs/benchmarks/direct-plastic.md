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

## Wann treffen CPU und GPU unterschiedliche Entscheidungen?

Eine zweite Ausführung protokolliert die Geburt und Entfernung jeder
Zelle, das Entfernen jeder Synapse sowie die beiden Endpunkte und die
Identität jeder neuen Verbindung. Die [Auswertung](tools/direct_edits.py)
gleicht die strukturellen Änderungen mit den Zell- und Kantenzahlen
nach Update 256 und 512 ab. Sie prüft auch alle übrigen Kennzahlen
der ursprünglichen Durchläufe mit Ausnahme der Zeiten und des Speichers.
Die Messung der Identitäten verändert diese Ergebnisse in keinem der
zwölf Läufe.

Bei **allen drei Buchläufen** stimmen die aufgezeichneten
Strukturentscheidungen zwischen CPU und GPU überein. Für die
Geschichten zeigt die Tabelle jeweils das erste Update mit einer
Abweichung. Wir vergleichen die Menge der Endpunkte innerhalb eines
Updates unabhängig von der Vergabe der IDs. Die letzten Spalten
zählen am Ende die nur in einem der beiden Graphen enthaltenen
Verbindungen, über beide Richtungen summiert. Startkanten werden über
ihre gemeinsame ID verglichen, später entstandene Verbindungen über
ihre Endpunkte mit Vielfachheiten.

| Start | Zuordnung zu IDs | Andere entfernte Kante | Andere lokal gebildete Kante | Unterschied Startkanten | Unterschied neue Kanten |
|---|---:|---:|---:|---:|---:|
| 14101 | 80 | 109 | 96 | 48 | 28 |
| 14102 | 48 | 93 | 96 | 64 | 60 |
| 14103 | 80 | 92 | 96 | 38 | 32 |

Bei 14102 beispielsweise wechseln die Kontakte 970 → 250 und
428 → 220 in Schritt 48 die ID-Reihenfolge. Die Startkanten 194 und
125 werden in den Schritten 93 und 94 in umgekehrter Reihenfolge
entfernt. In Schritt 96 wählt die CPU 618 → 212 und die GPU
414 → 163. Die Zeitfolge allein beweist keine ursächliche Wirkung der
ID-Reihenfolge. Dafür müsste man bei gleichbleibenden numerischen
Bedingungen die ID-Vergabe gezielt ändern.

Die zusätzlichen Prozesse benötigen zusammen 1.082,90 s Laufzeit bei
teilweise paralleler Ausführung, das maximale RSS beträgt 284.768 KiB.

~~~bash
python3 -B docs/benchmarks/tools/direct_edits.py
python3 -B docs/benchmarks/tools/direct_edits.py --report docs/benchmarks
~~~

[Änderungsprotokoll](direct-edits.tsv) ·
[Kontrollmessungen](direct-edits-curves.tsv)
