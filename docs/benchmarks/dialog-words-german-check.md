# Verbwahl bei regelmäßig wechselnder Antwortlänge

**1.445 von 2.640 Gruppen** gelingen beim regelmäßigen Wechsel zwischen
Anfangsbuchstaben und ganzen Verben. Mit denselben Trainingsblöcken in
zufälliger Folge gelingen 1.100. Der Unterschied von 345 Gruppen entspricht
13,07 Prozentpunkten. In 16 der 20 gepaarten Starts ist der regelmäßige
Wechsel besser. Damit ist das [erste Kriterium](dialog-words-german-check-protocol.md)
aus Commit `2966c6c` erfüllt. Der Vergleich mit durchgehend vollständigen
Antworten verfehlt das zweite Kriterium.

## Wie stabil ist das Ergebnis?

Im [deutschen Satzversuch](dialog-words-german.md) bekommt das Netz zwei
Namen mit Tierarten. Die Frage bezieht sich auf einen der beiden Namen.
Eine Gruppe verlangt acht frei erzeugte Antworten einschließlich Punkt
für alle vier Zuordnungen und beide Fragen. Die Namen der Prüfung sind
im Training nicht vorgekommen. Die Ergebniseinheit für den Vergleich
der Lernpläne ist der Start des Graphen. Acht Antworten einer Gruppe
sind ebenso voneinander abhängig wie Gruppen desselben Graphen.

| Lernplan | Richtige Antworten /21.120 | Gruppen nach 4.894 | Nach 4.895 | Nach 4.896 | Bei allen drei Ständen | Starts ≥106/132 |
|---|---:|---:|---:|---:|---:|---:|
| A regelmäßig | 19.091 | 1.451 | 1.444 | 1.445 | 1.351 | 4 |
| B gemischt | 18.337 | 1.145 | 1.133 | 1.100 | 1.013 | 4 |
| C immer vollständig | 18.909 | 1.246 | 1.190 | 1.204 | 1.023 | 2 |

Die ersten 2.448 und die letzten beiden Updates von A und B verwenden
jeweils dieselben Batches. Die letzten beiden reichen damit als Erklärung
für die Differenz nicht aus. Gegen C erzielt A 241 Gruppen mehr. Für das
zweite Kriterium waren höchstens 132 Gruppen Gesamtverlust und höchstens
13 Gruppen Verlust in wenigstens 16 Starts zugelassen. Nur 14 erfüllen
die Bedingung pro Start. Bei Start 16803 erreicht A beispielsweise 15,
B 82 und C 66 Gruppen. Das Ergebnis des [kleinen Vorversuchs](dialog-words-german-stages.md)
von 309/396 unter A überschätzt den Erfolg auf diesen neuen Starts.

| Art der neuen Namen | A | B | C | Möglich |
|---|---:|---:|---:|---:|
| Silben umgekehrt | 113 | 86 | 114 | 240 |
| Gleiche erste Silbe | 62 | 38 | 35 | 240 |
| Gleiche letzte Silbe | 108 | 89 | 92 | 240 |
| Übrige Paare | 1.162 | 887 | 963 | 1.920 |

Am schwierigsten bleiben unter A Namen mit gleichem Anfang. Nur 207
der 240 Kontrollen mit einem einzelnen neuen Namen gelingen bei beiden
Tierarten. Ohne Definition gibt es keine eindeutige Antwort. Für solche
Eingaben stellt selbst ein syntaktisch korrektes Verb keinen Beleg für
Wortverständnis dar.

## Daten, Aufwand und Reproduktion

Je Start 16788–16807 drei Graphen mit 104 Zellen, 2.220 Synapsen,
direkten Zeichenports, zwei Takten je Zeichen und einem stillen Takt vor
der Ausgabe. 117.504 Fragen in 4.896 Updates pro Graph. Bei A und B
264.384 überwachte Übergänge von insgesamt 5.199.552, bei C 705.024
von 5.640.192. Damit sinkt die Zahl der überwachten Übergänge um 62,5 %,
die Gesamtzahl der Übergänge nur um 7,81 %. Der Umfang der Eingaben ist gleich.

Training 31.513,85 CPU-s, Prüfungen 3.818,37 CPU-s, Einfrieren 2,10 CPU-s,
zusätzliche Prüfungen der letzten drei Stände 435,57 CPU-s. Maximaler RSS
eines Prozesses 171.928 KiB. Nach einem Abbruch nach 47 vollständigen
Graphen wurden 13 ausstehende Messreihen mit den festgelegten Seeds
erneut gestartet. Die 39 schon vorliegenden Kurvenzeilen der sechs
teilweise vorliegenden Läufe stimmen bis auf Zeitangaben überein,
ebenso alle sieben vorhandenen Modelldateien von C bei 16803 byteweise.
Die Kosten des abgebrochenen Teils sind in den Summen nicht enthalten.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_german_check.py dialog-words/german-check.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_german_check.py'
~~~

[Programm](tools/dialog_word_german_check.py) ·
[Rohdaten](dialog-words/german-check.json.gz) ·
[Vorab festgelegter Vergleich](dialog-words-german-check-protocol.md)
