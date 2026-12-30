# Die Abfolge der Übungen beeinflusst 32 freie Vergleiche

**4.311 von 5.760 vollständigen Folgen** bei Übung ähnlicher und
dann beliebiger Namen, **388** mit genau denselben Batches in zufälliger
Reihenfolge. Beide vorab festgelegten Vergleiche bestehen. Die
Zuverlässigkeit über die Starts verfehlt das Ziel. Die Leistung ist
ungleichmäßiger als beim [Pilot mit drei Starts](dialog-words-stream-practice.md).

## Unabhängige Messung

20 neue Starts 16908–16927 gemäß [Plan](dialog-words-stream-practice-check-protocol.md)
aus `7ad1ec6`. Die 32 Fragen einer Folge werden am Stück beantwortet.
Es wird nie ein Fehler korrigiert oder das Netz während der Folge
zurückgesetzt. Jede Position enthält alle 144 Vergleiche zwischen
zwölf neuen Namen. Mit Wiederholungen sind beide möglichen Antworten
genau gleich oft richtig. Die Zahlen beziehen sich auf die letzte
Epoche einschließlich des generierten Punktes.

| Lernfolge | Übungslänge | Runde 1 /5.760 | Runde 32 /5.760 | Antworten /184.320 | Ganze Folgen /5.760 | Namen nach allen 24 Vorgeschichten /240 |
|---|---:|---:|---:|---:|---:|---:|
| Ähnlich, dann alle | 8 | 5.644 | 5.633 | 180.312 | 4.311 | **171** |
| Tausch, dann ähnlich | 8 | 5.522 | 5.536 | 177.097 | 2.241 | 14 |
| Batches der ersten Zeile gemischt | 8 | 4.906 | 4.932 | 157.407 | 388 | 13 |
| Erste Zeile mit fester Struktur ohne Oja | 8 | 5.670 | 5.654 | 181.033 | 4.277 | 133 |
| Ähnlich, dann alle | 2 | 5.752 | 5.701 | **182.355** | **4.383** | 124 |

* **Primär** 2.070 zusätzliche ganze Folgen und 16 Siege über die
  zweite Zeile, gefordert 1.152 und 14.
* **Reihenfolge** 3.923 zusätzliche Folgen und 19 Siege bei einem
  Gleichstand über die dritte Zeile, gefordert 576 und 14.
* **Zuverlässigkeit** 14 von 20 Starts mit wenigstens 230
  vollständigen Folgen. Gefordert waren 16.

Die letzte Spalte gehört zum [separaten Test über zwei Fragen](dialog-words-turns.md).
Ein Name muss alle zwölf Vergleiche am frischen Netz und nach
jeder der 24 festgelegten ersten Fragen bestehen. Dass ein Modell
in dieser Spalte vorne liegt, garantiert keine höhere Summe über
32 Runden. Das längere Training gewinnt gegen das kürzere in 15
der 20 Starts, verliert in der Summe aber 72 ganze Folgen.

## Warum der Durchschnitt täuscht

Die Anzahl ganzer Folgen je Start der ersten Zeile reicht von 1
bis 288. Die Werte in aufsteigender Reihenfolge der Startnummern sind

~~~text
287 277 287 280 288 280 288 243 287 288 27 228 16 288 17 285 287 242 1 115
~~~

Bei 16920, 16922 und 16926 liegt der Trainingsverlust am Ende
der zweiten Epoche bereits bei mindestens 0,248 und es gelingen
nur 16, 17 und 1 Folge. Auch bei 16918 mit 0,0405 in dieser Epoche
gelingen aber nur 27 Folgen. Diese nachträgliche Beobachtung taugt
noch nicht als Abbruchregel.

Auf 3.881 Fehler vor der letzten Position folgen 379 weitere Fehler.
Auf 174.679 korrekte Antworten folgen 3.513 Fehler. Eine Erklärung
durch unterschiedliche Schwierigkeit einzelner Graphen bleibt
möglich. Die Prüfung misst die wiederholte Ausführung derselben
Regel. Die folgenden Aufgaben sind inhaltlich unabhängig voneinander.

## Reproduktion

100 Graphen mit 2.448 Updates und je 117.504 Zielzeichen.
Feste Graphen haben 54 Neuronen und 945 Synapsen. Mit Entwicklung
sind es am Ende 85 Neuronen und 1.279–1.320 Synapsen. Training
1.937,10 CPU-s, Einzelmessungen und Einfrieren 27,45 CPU-s,
zwei Fragen 93,66 CPU-s und lange Folgen 147,57 CPU-s. Höchster
RSS 80.028 KiB je Prozess. Der erste Prozess endete nach 28 vollständigen
Messungen mit Status 143. Die übrigen 72 Graphen wurden mit denselben
Einstellungen neu gestartet. Aufgeführt sind die Kosten der 100
vollständigen Messungen. Die abgebrochenen Teilläufe sind nicht
enthalten.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_stream_practice_check.py dialog-words/stream-practice-check.json.gz
~~~

[Programm](tools/dialog_word_stream_practice_check.py) · [Daten](dialog-words/stream-practice-check.json.gz)
