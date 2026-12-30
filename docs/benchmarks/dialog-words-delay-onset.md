# Welche Rolle spielt der Zeitpunkt des ersten Buchstabens?

Bei der [Prüfung der Eingabezellen](dialog-words-delay-persistence.md)
zerstörte ein Takt vor dem ersten Buchstaben alle 75 Erfolge ohne
Zwischenpause. Hier variieren wir im Training den Beginn der Aufgabe.
Ein fester neuer Start verschiebt den erfolgreichen Moment. Über
verschiedene Startzeiten und verschiedene Pausen zugleich bleiben
nur wenige Erfolge.

## Zwei unabhängig variierte Zeiten

Pro Versuch zuerst S Leertakte, dann z. B. `AB`, D Leertakte, `?BA`,
zwei weitere Takte, freie Ausgabe zweier Zeichen. Weder S noch D
steht im Text. S ist für alle 24 Aufgaben eines Updates gleich.
Die Reihenfolge der Werte wird pro Block gemischt. D wechselt
innerhalb des Updates. Die vier [Zell- und Pausenpläne](dialog-words-delay-parameters.md)
bleiben unverändert. Drei Starts 16530–16532, 12 neue Namen je Start.

* `spread-more` und `spread-learn` üben D aus 0 2 4 4 6 8 mit
  rekurrentem Startwert −6 bzw. −4.
* `within-negative` übt D aus 0 1 2 mit Startwert −4 und einem
  langsamen Zustand mit anfänglich negativer Kopplung.
* `outer-learn` übt D aus 0 2 mit Startwert −4.

Wir prüfen alle 45 Kombinationen von S aus 0, 1, 2, 4, 8 und D von
0 bis 8. Ein gelöster Name verlangt alle zwölf Antworten einschließlich
selbst erzeugtem Punkt bei jeder der angegebenen Kombinationen.
Alle Kontrollen mit S fest bei null reproduzieren die vorherigen
Graphen und Erfolge. Hier fünf Auswertungen von `within-negative`.

| Geübtes S | S=0, D=0 | S=1, D=0 | S=2, D=0 | Alle S=0–2, D=0 | Alle S und D jeweils 0–2 |
|---|---:|---:|---:|---:|---:|
| 0 | 30 | 0 | 0 | 0 | 0 |
| 1 | 0 | 22 | 5 | 0 | 0 |
| 0 1 2 | 27 | 20 | 11 | 10 | 3 |
| 0 2 | 36 | 14 | 13 | 9 | 1 |
| 0 2 4 ab Update 1.225 | 31 | 9 | 8 | 5 | 0 |
| 0 2 4 4 6 8 | 27 | 6 | 2 | 2 | 0 |
| 4 | 0 | 1 | 0 | 0 | 0 |
| 0 1 2 4 8 9 | 14 | 9 | 3 | 0 | 0 |

Bei den drei anderen Plänen besteht kein Name die neun kurzen
Zeitkombinationen. `spread-more` löst bei S=0 und D=0 zunächst
26 Namen und bei S=1 keinen. Nach Übung mit S=1 lauten die Zahlen
0 und 22. Kein Name in den 96 Graphen besteht alle 45 Kombinationen.
Die Kontrolle trennt die Empfindlichkeit für zwei Zeitlagen.
Sie lokalisiert keine innere Uhr.

## Kosten und Daten

Je 2.448 Updates und 117.504 Zielzeichen, 54 Neuronen und
945 Synapsen. S kostet je nach Zeile null, 58.752 (Zeilen 2 bis 5)
oder 235.008 zusätzliche Takte (letzte drei). Training 1.217,21 CPU-s,
Zwischenprüfungen 15,95 CPU-s, Einfrieren 0,86 CPU-s, 622.080
zeitversetzte Antworten 79,75 CPU-s. Höchster RSS 44.664 KiB.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_onset.py dialog-words/delay-onset.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_onset.py'
~~~

[Programm](tools/dialog_word_delay_onset.py) · [Messdaten](dialog-words/delay-onset.json.gz)
