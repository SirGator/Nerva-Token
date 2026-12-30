# Eine Reizpause hilft bei neuen Folgen aus drei verschiedenen Zeichen

Im [vorab festgelegten Vergleich](dialog-words-serial-clock-protocol.md)
schafft ein kurzer Reiz mit je einem freien Takt bei Ein- und Ausgabe
in **40 von 60 neuen Dreiermengen** alle sechs Reihenfolgen. Der
bisherige durchgehende Reiz schafft 21. Alle sechs Startwerte gewinnen
Gruppen. Beide Pläne verbrauchen jeweils 432.000 neuronale Takte. Beim
gemeinsamen Üben von Wiederholungen genügen die Pausen noch nicht.

## Wo die Pause wirkt

Zu jeder der zehn neuen Dreiermengen pro Start fragen wir etwa `ABC?`,
`ACB?` und alle anderen Anordnungen ab. Nur die vollständige Ausgabe
einschließlich Punkt zählt. Keine der sechs Anordnungen wurde geübt.
Eingabe bezeichnet die Pause nach jedem Eingabezeichen einschließlich
Fragezeichen, Ausgabe die Pause nach jeder eigenen Rückmeldung.

| Gemischte Längen | Takte je Lauf | Geübte Einzelzeichen /36 | Paare /180 | Dreier /360 | Neue Dreier /360 | Alle sechs /60 | Letztes Zeichen anstelle der Mitte /360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zwei Takte Reiz | 432.000 | 36 | 179 | 321 | 279 | 21 | 71 |
| Ein Takt Reiz | 216.000 | 0 | 32 | 296 | 296 | 22 | 0 |
| Ein Takt, Eingabepause | 342.000 | 36 | 180 | 360 | **356** | 57 | 0 |
| Ein Takt, Ausgabepause | 306.000 | 6 | 180 | 360 | **359** | 59 | 0 |
| Ein Takt, beide Pausen | 432.000 | 36 | 180 | 360 | 337 | 40 | 12 |

Bei der Eingabepause sind vor der ersten Antwort die gleichen vier
Reize wie zuvor bereits durch acht Takte verarbeitet worden. Danach
ist das Netz bei der Wiedergabe doppelt so schnell getaktet. Alle vier
Fehler betreffen die erste Stelle. Bei der Ausgabepause stimmt die
erste Stelle immer, die letzte nur 359-mal. Wer ausschließlich auf
die neuen Dreier schaut, übersieht den Verlust der Einzelzeichen.

## Wenn sich ein Zeichen wiederholt

Hier sind 300 von 900 Dreierübungsgruppen durch geübte Wörter mit
einer Wiederholung ersetzt. A und B stehen für verschiedene Zeichen.
Die neuen Dreier bestehen weiterhin aus drei verschiedenen Zeichen.

| Plan mit Wiederholungen | Neu /360 | Alle sechs /60 | Geübte Dreier ohne Wiederholung /360 | AAB /180 | ABA /180 | ABB /180 | Ungeübt AAA /36 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zwei Takte Reiz | 106 | 0 | 116 | 0 | 0 | 40 | 0 |
| Ein Takt Reiz | 305 | 28 | 330 | 113 | 59 | 175 | 0 |
| Eingabepause | 234 | 14 | 250 | 92 | 0 | 143 | 6 |
| Ausgabepause | 122 | 1 | 143 | 5 | 26 | 46 | 6 |
| Beide Pausen | 205 | 3 | 243 | 12 | 0 | 115 | 36 |

Beide Pausen bringen zwar 87 zusätzliche geübte Wiederholungen,
aber nur drei zusätzliche neue Dreiermengen in drei Starts. Das
verfehlt das Kriterium. Ohne Übung von Wiederholungen erzielt keiner
der fünf Pläne auch nur einen Treffer bei AAB oder ABA. **Über alle
60 Netze gelingt keine der 21.600 vierstelligen Folgen.** Eine gute
neue Dreierfolge belegt damit weder eine längenunabhängige Kopierregel
noch die Fähigkeit, beliebige Namen wiederzugeben.

## Kontrolle und Aufwand

Alle zwölf Ausgangsnetze reproduzieren ihre vier früheren
Gewichtsstände exakt. 60 Trainingsläufe zu je 1.500 Updates, zusammen
367,95 CPU-Sekunden. Die Ausgaben und Exporte kosteten zusätzlich
18,96 und 0,93 CPU-Sekunden, höchstens 32.932 KiB Prozessspeicher.
Im separaten Gerätevergleich stimmen auf den zwölf Netzen mit beiden
Pausen alle 7.344 vollständigen Fünfzeichenausgaben von CPU und GPU
überein. Das prüft die zeitlichen Abstände im freien Betrieb.
GPU-Läufe einschließlich Prozessstart und Laden zusammen 38,95 s,
12,88 CPU-Sekunden, bis 271.820 KiB Prozessspeicher.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_clock.py" "$d/dialog-words/serial-clock.json.gz" \
  --device-check "$d/dialog-words/serial-clock-gpu.json.gz"
~~~

[CPU-Daten](dialog-words/serial-clock.json.gz) · [GPU-Daten](dialog-words/serial-clock-gpu.json.gz) · [Prüfung](tools/test_dialog_word_serial_clock.py) · [Unabhängiger Folgeversuch](dialog-words-serial-confirm-protocol.md)
