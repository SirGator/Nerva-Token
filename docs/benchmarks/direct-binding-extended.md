# Längere gemeinsame Übung bei zwei Satzlängen

Der [vorab gewählte Vergleich](direct-binding-extended-protocol.md)
endet bei der Validierung. Die beste Reihenfolge schafft auf beiden
Längen 22 von 48 Fragepaaren. Für die Wiederholung waren 34 verlangt.
Die Testkombinationen wurden in dieser Serie nicht ausgewertet.

| Reihenfolge | Bekannte Paare kurz / lang, je 168 | Neue Validierungspaare kurz / lang, je 48 | Ohne neue Spuren kurz / lang | Anderer Zwischensatz / 48 |
|---|---:|---:|---:|---:|
| mixed | 94 / 64 | 13 / 10 | 9 / 1 | 3 |
| interleaved | 150 / 125 | 22 / 22 | 10 / 5 | 4 |
| short-then-mix | 141 / 138 | 26 / 20 | 4 / 0 | 9 |
| long-then-mix | 161 / 127 | 19 / 14 | 6 / 2 | 6 |

Die Auswertung erfordert beide Fragen zur selben Szene und jeweils die
vollständige freie Fortsetzung. Alle vier Abläufe reproduzieren die
ersten 9.072 Updates der [kürzeren Studie](direct-binding-lengths.md).
Danach ändern sich Stabilisierungsdauer und Lernratenverlauf gemeinsam.
Mit insgesamt 8.128.512 Zielübergängen pro Lauf steigt das schwächere
Ergebnis von interleaved von 1 auf 22. Das zuvor beste long-then-mix
fällt im Minimum von 21 auf 14 zurück. Der beste Mindestwert verbessert
sich über alle vier Abläufe nur von 21 auf 22. Bei interleaved fallen
die gelösten Paare ohne neue synaptische Spuren von 22 auf 10 und 5.
Eine andere Formulierung des eingeschobenen Satzes genügt ebenfalls
für deutliche Einbußen. Das begrenzt die Aussage über Generalisierung.

Alle Läufe nutzen denselben Entwicklungsstart 14701 auf der CPU.
Die Summe der vier parallelen Prozesslaufzeiten ist 23.509,90 s,
der größte gemessene Prozessspitzenwert 23.936 KiB RSS. Die Summe
enthält Wartezeit auf gemeinsam belegten Kernen. [Messwerte](direct-binding-extended/results.tsv)
und [freie Antworten](direct-binding-extended/free.tsv) sind archiviert.

```sh
python3 -B docs/benchmarks/tools/direct_lengths.py --extend --report docs/benchmarks/direct-binding-extended
python3 -B docs/benchmarks/tools/direct_lengths.py --extend --jobs 4
```
