# Übung mit verschiedenen Abständen zwischen zwei Namen

Bei der [Probe ohne erneutes Lernen](dialog-words-distance.md) bricht
die Leistung nach zwei zusätzlichen Takten ein. Die
[Frage nach dem Einfluss ungewohnter Zeitintervalle](https://pubmed.ncbi.nlm.nih.gov/19815926/)
führt zu einem Trainingsvergleich. Die beste von 16 Bedingungen löst
**13 von 36 neuen Namen gleichzeitig bei null, einem und zwei Takten**.
Bei null bis einschließlich vier Takten gelingt in keiner Bedingung
ein vollständiger Name über alle fünf Zeiten.

## Versuch

Alle Varianten verwenden dieselben drei Entwicklungsstarts 16530–16532,
die jeweils selben 58.752 Übungen und dieselben 117.504 Zielzeichen.
`AB?AB` verlangt `1.` und `AB?BA` verlangt `2.`. Die ersten
1.224 Updates vergleichen Übereinstimmung mit Umkehrung. In den
weiteren 1.224 Updates ist die Hälfte der Abweichungen eine Umkehrung,
die andere Hälfte betrifft einen einzelnen Buchstaben. Der Test umfasst
pro Start alle 144 Vergleiche der zwölf ungesehenen Namen.
Er verlangt beide autonom erzeugten Zeichen bei jeder der zwölf
Fragen zum jeweiligen Namen.

Pausen liegen im Training und Test vor `?`. Nur bei `post` und `after`
wird **im Training** nach `?` pausiert. »Block« verwendet eine Dauer je
Update, »Zeile« mehrere innerhalb desselben Updates. Jede Zeile im Batch
erhält über einen vollständigen Zyklus alle Listeneinträge gleich oft.
Die Kurve für `plain` reproduziert in allen vier gespeicherten
Modellständen die frühere Übung `near-1`. Die ersten beiden Stände
von `second` stimmen ebenfalls überein. Dort beginnen die Pausen erst bei
Update 1.225.

| Plan | Zusätzliche Takte im Training | Mittel | 0 | 1 | 2 | 3 | 0–2 gemeinsam |
|---|---|---:|---:|---:|---:|---:|---:|
| plain | 0 | 0 | 33 | 5 | 1 | 0 | 1 |
| small | 0, 1 je Zeile | 0,5 | 24 | 27 | 12 | 0 | 10 |
| one | 1 | 1 | 12 | 12 | 0 | 0 | 0 |
| near | 0, 1, 2 je Block | 1 | 24 | 13 | 5 | 1 | 4 |
| within | 0, 1, 2 je Zeile | 1 | 12 | 16 | 9 | 4 | 2 |
| outer | 0, 2 je Zeile | 1 | 24 | 20 | 24 | 5 | 13 |
| post | 0, 1, 2 je Zeile nach `?` | 1 | 0 | 0 | 0 | 0 | 0 |
| second | Spät 0, 2, 4 je Zeile | 1 | 2 | 2 | 0 | 4 | 0 |
| two | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| four | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| wide | 0, 2, 4, 4, 6, 8 je Block | 4 | 0 | 0 | 0 | 0 | 0 |
| spread | 0, 2, 4, 4, 6, 8 je Zeile | 4 | 0 | 0 | 0 | 0 | 0 |
| edge | 0, 8 je Zeile | 4 | 0 | 0 | 0 | 0 | 0 |
| middle | 2, 4, 6 je Zeile | 4 | 0 | 1 | 3 | 1 | 0 |
| after | Wie spread nach `?` | 4 | 0 | 0 | 0 | 0 | 0 |
| eight | 8 | 8 | 0 | 0 | 0 | 0 | 0 |

Die 13 gemeinsamen Treffer bei `outer` verteilen sich auf 7, 0 und 6
Namen. Betrachtet man nur die geübten Dauern 0 und 2, sind es 17.
Die Bedingungen `two` und `four` scheitern sogar bei der jeweils
geübten Dauer. Ein unbekanntes Intervall erklärt damit nur einen Teil
des Problems. Die Prüfung umfasst zusätzlich die Takte 4 bis 8,
12, 16, 24, 32 und 64. Die Auswahl der stärksten Bedingung ist explorativ.
Der [Vergleich der Zielzeichen](dialog-words-delay-period.md) trennt
die erste Entscheidung von der vollständigen Antwort.

## Aufwand und Prüfung

48 Graphen mit 54 Neuronen und 945 Synapsen. Pro Graph 352.512
Tokenübergänge und 117.504 stille Takte vor der ersten Antwort, dazu
das jeweilige Mittel der Tabelle mal 58.752 Takte. Training 640,09 CPU-s,
Prüfungen an vier Ständen 8,49 CPU-s und Einfrieren 0,45 CPU-s.
387.072 zusätzliche freie Antworten mit vier Arten von Zustandseingriffen
in 74,65 CPU-s. Höchster RSS je Prozess 38.936 KiB.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_training.py dialog-words/delay-training.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_training.py'
~~~

[Programm](tools/dialog_word_delay_training.py) · [Daten](dialog-words/delay-training.json.gz)
