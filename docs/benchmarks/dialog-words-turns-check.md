# Warum ein fehlerfreies Netz als Beleg noch nicht genügt

**Sechs von 20 Netzen lösen alle 3.456 Dialoge fehlerfrei. Zwölf
schaffen im strengen Namensvergleich keinen einzigen Namen.**
Der [vorab festgelegte Hauptvergleich](dialog-words-turns-check-protocol.md)
aus `ae01475` scheitert an der Streuung. Die Gesamtsumme steigt
um 83 Namen, aber nur acht statt der geforderten 14 Starts verbessern
sich. Der [Pilot](dialog-words-turns.md) hat die Möglichkeit einer
guten Lösung gezeigt. Ihr zuverlässiges Erlernen bleibt offen.

## Verlauf nach der ersten selbst erzeugten Antwort

20 neue Starts 16888–16907. Pro Start gibt es zwölf neue Namen mit je
zwölf Vergleichen. Die zweite Frage folgt im selben Netz auf jede der
24 ersten Fragen. Für den strengen Namenswert müssen die zwölf
Vergleiche frisch und nach **jeder** dieser Vorgeschichten gelingen.
Der Dialogwert verlangt beide richtigen Antworten samt Punkt. Das Netz
erhält bei der Prüfung keine Korrektur der ersten Antwort.

| Zelle | Übung | Frische Namen /240 | Zweite Antwort /69.120 | Beide Antworten /69.120 | Strenger Namenswert /240 |
|---|---|---:|---:|---:|---:|
| Standard | einzeln | 213 | 0 | 0 | 0 |
| Standard | zusammen | 127 | 58.174 | **55.186** | 19 |
| Langsamer Zustand | einzeln | 99 | 0 | 0 | 0 |
| Langsamer Zustand | zusammen | 96 | 59.857 | 44.399 | **83** |

Eine konstante Antwort `2.` träfe in den ungleich verteilten zweiten
Fragen 63.360 von 69.120. Deshalb ist die Anzahl richtiger Einzelantworten
isoliert wenig aussagekräftig. Der Standard mit zusammenhängendem
Training löst mehr ganze Dialoge. Der langsame Zustand führt in einem
Teil der Starts zu fast oder ganz fehlerfreien Netzen.

Die strengen Einzelwerte für gemeinsame Übung mit langsamem Zustand
in aufsteigender Startreihenfolge sind

~~~text
0 0 0 0 12 12 12 0 0 0 0 0 7 12 12 0 0 4 12 0
~~~

Der Zusatzvergleich gegen den Standard mit gemeinsamer Übung bringt
64 zusätzliche Namen, aber nur acht Siege bei neun Gleichständen.
Gefordert waren 48 und zwölf. Das Zuverlässigkeitsziel verfehlen
sieben erfolgreiche Starts gegenüber 16 geforderten. Bei
[32 Runden](dialog-words-streams.md) ändert sich die Rangfolge erneut.

## Reproduktion

80 Graphen mit 54 Neuronen und 945 Kontakten, je 2.448 Updates und
117.504 Zielzeichen. 764,92 CPU-s für das Training, 14,44 CPU-s für
Zwischenmessungen, 0,79 CPU-s für das Einfrieren und 47,32 CPU-s für
die Dialoge. Maximal 47.440 KiB RSS pro Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_turns_check.py dialog-words/turns-check.json.gz
~~~

[Programm](tools/dialog_word_turns_check.py) · [Antworten und Aufwand](dialog-words/turns-check.json.gz)
