# Was geschieht nach der zweiten geübten Runde?

**Das erfolgreiche Verhalten über zwei Fragen kann schon an der
dritten Frage abbrechen.** Auf 20 neuen Starts mit langsamem Zustand
und einem Takt bleiben nach gemeinsamer Übung an Position zwei noch
4.920 richtige Antworten, an Position drei nur 1.274. Die 32er-Folgen
sind eine zusätzliche Diagnose an den [bereits geprüften
Netzen](dialog-words-turns-check.md).

## Gleiche Frageverteilung an jeder Position

Jeder Graph erhält 288 unterschiedliche Startverläufe mit je 32
Fragen. Ab der zweiten Frage geht die vollständige eigene Antwort in
die nächste Runde ein. Fehler werden nie berichtigt. An jeder Position
liegt dieselbe Sammlung aus allen 144 Vergleichen vor. Gleiche
Schreibweisen kommen zusätzlich elfmal und Umkehrungen einmal vor.
Damit sind an jeder Position genau 144 Mal `1.` und 144 Mal `2.`
richtig. Die Reihenfolge ist je Position deterministisch gemischt.

Die folgende Tabelle zählt richtige Antworten von je 5.760 pro
Position und durchgehend richtige Folgen. Beide Varianten verwenden
einen Takt pro Zeichen und zwei weitere vor der ersten Antwort.

| Zelle | Übung | 1 | 2 | 3 | 8 | 16 | 32 | Alle 32 /5.760 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | einzeln | 5.610 | 0 | 0 | 0 | 0 | 0 | 0 |
| Standard | zusammen | 5.089 | 4.616 | 4.596 | 3.878 | 3.518 | 3.265 | 181 |
| Langsam | einzeln | 5.272 | 0 | 0 | 0 | 0 | 2 | 0 |
| Langsam | zusammen | 5.299 | 4.920 | 1.274 | 1.499 | 1.459 | 1.482 | 10 |

Bei der langsamen Variante nach gemeinsamer Übung folgen auf
127.049 falsche Antworten 109.704 weitere Fehler. Auf 51.511
richtige folgen 21.162 Fehler. Diese bedingten Häufigkeiten mischen
verschiedene Graphen und Positionen. Eine kausale Wirkung der eigenen
Fehler lässt sich daraus allein nicht bestimmen.

## Ein wiederkehrender Name und ein anderer Takt

[Hölscher und Rolls](https://pubmed.ncbi.nlm.nih.gov/12458788/)
untersuchten bei einem Makaken unter anderem, wie dasselbe Bild
in der nächsten Aufgabe erneut wirksam wird. Für NERVA betrachten
wir, ob der zuletzt verglichene Name als Ausgangsname der nächsten
Frage wiederkehrt. Ein externer Reset erfolgt nur zwischen den
288 Folgen. Mit der langsamen Variante nach gemeinsamer Übung gehen
bei direkter Wiederholung 10.656 von 14.971 Antworten gegenüber der
jeweils frischen Frage von richtig auf falsch, bei einem anderen
Namen 109.199 von 163.589. Die Gruppen haben unterschiedliche
Vorgeschichten. Hierzu ist ein kontrollierter Austausch nötig.

Im [Pilot mit drei Starts](dialog-words-turns.md) sind Varianten
mit zwei Takten pro Zeichen und einem weiteren vor der Entscheidung
auffällig. Die Frageverteilung ist dieselbe. Alle folgenden Varianten
wurden über zwei Runden trainiert. Pro Position sind 864 Antworten
möglich.

| Variante | 1 | 2 | 3 | 32 | Alle 32 |
|---|---:|---:|---:|---:|---:|
| Standard, 1 Takt | 755 | 639 | 552 | 157 | 2 |
| Langsam, 1 Takt | 794 | 771 | 350 | 139 | 1 |
| Standard, 2 Takte | 810 | 801 | 793 | 801 | 111 |
| Rekurrenter Koeffizient −1, 2 Takte | 833 | 838 | 829 | 825 | 238 |

Die letzte Variante löst 26.555 von 27.648 Fragen. Auf 1.054 Fehler
folgen 45 weitere Fehler, auf 25.730 richtige Antworten 1.017 Fehler.
Die Leistung ist bei langen Verläufen viel gleichmäßiger. Die drei
Startwerte erlauben keine Aussage über zuverlässiges Training.
In beiden Versuchen benötigen die Folgefragen jeweils eine **neue**
Entscheidung. Eine frühere Information über viele solche Runden
gezielt weiter zu nutzen, ist eine getrennte Aufgabe.

## Reproduktion und Ressourcen

72 Graphen aus dem Pilot und 80 aus dem unabhängigen Test mit je
9.216 Entscheidungen. Die freie Inferenz benötigte 80,70 und 45,93
CPU-s, maximal 37.932 und 38.552 KiB RSS je Prozess. Der Prüfstand
gleicht den Takt vor jeder Antwort und die erste Antwort jeder Folge
mit der ungestörten Einzelfrage ab.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_streams.py dialog-words/streams.json.gz
python3 -B tools/dialog_word_streams.py dialog-words/streams-check.json.gz --source dialog-words/turns-check.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_streams.py'
~~~

[Programm](tools/dialog_word_streams.py) · [Pilot](dialog-words/streams.json.gz)
· [Nachmessung](dialog-words/streams-check.json.gz)
