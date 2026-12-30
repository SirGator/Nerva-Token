# Wie viele Fragen sollte das Netz am Stück üben?

Mit acht statt zwei Übungsfragen pro Trajektorie steigen die durchgehend
richtigen 32er-Folgen bei Strukturentwicklung von **288 auf 424 von
864**. Mit 24 Übungsfragen fallen sie auf 78. Bei den beiden anderen
Zelleinstellungen ist schon der Übergang von vier zu acht ungünstig.
Es gibt hier keine allgemein beste Länge.

## Kontrollierter Vergleich

Die drei Starts 16530–16532, die Reihenfolge aller 58.752 Aufgaben
und die [Prüfung über 32 Runden](dialog-words-streams.md) bleiben
gleich. Jede Aufgabe besteht aus fünf Eingabezeichen und zwei
Ausgabezeichen. Im Training wird die vorige Musterantwort eingespielt.
Der Übergang zum nächsten Reiz ist unbewertet. Im Test setzt das Netz
seine eigene Antwort fort, auch nach Fehlern. Die zwölf neuen
Zweibuchstabennamen enthalten nur Zeichen aus dem Training.

| Anfangskonfiguration | Zwei | Vier | Acht | 24 |
|---|---:|---:|---:|---:|
| Zwei Takte, rekurrenter Koeffizient −4 | 111 | 51 | 8 | 0 |
| Zwei Takte, Koeffizient −1 | 238 | 318 | 370 | 168 |
| Wie zuvor mit Strukturentwicklung und Oja | 288 | 317 | **424** | 78 |
| Ein Takt, Koeffizient −4 und langsamer Zustand | 1 | **386** | 27 | 18 |

Bei einem Takt je Zeichen folgen zwei weitere vor der Antwort, bei
zwei Takten folgt einer. Die rekurrenten Koeffizienten der Zellregel
werden im Training mit angepasst. Die vier Werte in einer Zeile
vergleichen unterschiedliche Übungslängen. Die Zeilen variieren zum
Teil mehrere Faktoren gemeinsam. Die Aussage gilt für die
[Lernfolge mit ähnlichen Namen](dialog-words-stream-practice.md).
Im letzten Abschnitt des Trainings werden lediglich Vertauschungen
und Änderungen einer Stelle als falsche Vergleiche angeboten.

Bei vier Übungsfragen und langsamem Zustand stammen die 386 vollständigen
Folgen aus **0, 154 und 232**. Mit acht Fragen und Strukturentwicklung
sind es 146, 180 und 98. Dort stimmen 27.000 von 27.648 einzelnen
Antworten. In der separaten [Prüfung aller Vorgeschichten über
zwei Runden](dialog-words-turns.md) bestehen trotzdem nur 2 von
36 Namen. Die Übungslänge allein erklärt den Fehler somit unzureichend.

## Ressourcen und Prüfung

48 Graphen, 54 Neuronen und 945 Synapsen zum Start. Die
Strukturentwicklung führt zu 85 Neuronen und 1.298–1.326 Synapsen.
2.448 Updates und 117.504 Zielzeichen pro Graph. Bei `n`
Übungsfragen pro Trajektorie gibt es `352512 + 58752 × (1 − 1/n)`
Übergänge. Die längeren Folgen benötigen somit mehr Arbeit und
längere Gradientenpfade. Training 748,29 CPU-s, Einzelmessungen und
Einfrieren 10,79 CPU-s, Tests über zwei Runden 36,91 CPU-s und über
32 Runden 55,86 CPU-s. Höchster RSS 37.936 KiB je Prozess.

Alle neun überlappenden Graphen mit zwei Fragen reproduzieren die
Modellprüfsumme, alle Dialogantworten und alle 32er-Verläufe aus den
beiden älteren Archiven.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_stream_length.py dialog-words/stream-length.json.gz
~~~

[Programm](tools/dialog_word_stream_length.py) · [Daten](dialog-words/stream-length.json.gz)
