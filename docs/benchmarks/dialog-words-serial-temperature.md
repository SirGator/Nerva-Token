# Zehn Trainingsbedingungen und keine Lösung für alle Wiederholungen

Im [Temperaturversuch](dialog-words-serial-temperature-protocol.md)
verfehlt das Verdoppeln von 0,02 auf 0,04 die Hauptanforderung.
In jedem der sechs Starts gibt es bei getrennter Wiederholung
mit Eingabepause null Treffer, bei beiden Temperaturen. Fünf zusätzliche
vollständig richtige Mengen aus drei verschiedenen Zeichen und drei
zusätzliche kürzere Wörter genügen dafür nicht.

| Taktung | T | Ein oder zwei Zeichen /216 | Geübte Dreier /360 | AAB /180 | ABA /180 | ABB /180 | Ungeübt AAA /36 | Neue Dreier /360 | Alle sechs /60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eingabepause | 0,005 | 200 | 273 | 36 | 0 | 171 | 3 | 255 | 8 |
| Eingabepause | 0,01 | 198 | 253 | 76 | 0 | 146 | 2 | 223 | 5 |
| Eingabepause | 0,02 | 208 | 250 | 92 | 0 | 143 | 6 | 234 | 14 |
| Eingabepause | 0,04 | 211 | 312 | 86 | 0 | 161 | 24 | 292 | 19 |
| Eingabepause | 0,08 | 213 | 249 | 145 | 0 | 117 | 36 | 223 | 6 |
| Ohne Pause | 0,005 | 4 | 335 | 144 | 40 | 176 | 3 | 322 | 33 |
| Ohne Pause | 0,01 | 5 | 344 | 139 | 50 | 175 | 2 | 340 | 45 |
| Ohne Pause | 0,02 | 5 | 330 | 113 | 59 | 175 | 0 | 305 | 28 |
| Ohne Pause | 0,04 | 1 | 316 | 89 | 59 | 179 | 0 | 298 | 19 |
| Ohne Pause | 0,08 | 0 | 298 | 75 | 50 | 176 | 0 | 284 | 17 |

Die Dreierspalten mit jeweils 360 Aufgaben betreffen drei verschiedene
Zeichen. Jedes der 60 Netze erhielt auch 360 ungeübte Viererfolgen,
zusammen null Treffer. Bei T = 0,01 ohne Pause gelingen 45 von 60
neuen Dreiermengen in jeder Reihenfolge und trotzdem nur fünf von
216 kürzeren Wörtern. Bei T = 0,08 mit Pause gelingen sogar alle 36
ungeübten AAA-Fälle, während die geübten ABA-Fälle weiterhin scheitern.
Es gibt keine einheitlich beste Temperatur für diese Aufgaben.

## Kontrolle

Die zwölf Läufe bei 0,02 reproduzieren alle vier früheren
Gewichtsstände der [Taktstudie](dialog-words-serial-clock.md).
Es wurden 60 Netze neu trainiert, jeweils auf 36.000 Aufgaben.
Zusammen 292,38 CPU-Sekunden Training, 14,84 für freie Ausgaben und
0,85 für Exporte. Höchstens 33.664 KiB pro Prozess. Der
[Anschlussversuch](dialog-words-serial-onset-protocol.md) trennt
die beiden Bestandteile der Eingabepause.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_temperature.py \
  docs/benchmarks/dialog-words/serial-temperature.json.gz
~~~

[Ausgaben](dialog-words/serial-temperature.json.gz) · [Analyse](tools/dialog_word_serial_temperature.py) · [Kontrollen](tools/test_dialog_word_serial_temperature.py)
