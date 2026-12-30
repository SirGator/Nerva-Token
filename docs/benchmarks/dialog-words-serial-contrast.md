# Das mittlere Zeichen gewinnt häufiger und bleibt die Schwachstelle

Die Gegenüberstellung von AAB und ABA bringt **47 statt 11**
vollständig richtige ABA-Antworten. Der Vergleich von AAB mit ABB
bei identischer zusätzlicher Gewichtung bringt 17. Alle sechs
Startwerte verbessern sich beim direkten Vergleich mit ABA.
Der [vorab festgelegte Test](dialog-words-serial-contrast-protocol.md)
scheitert trotzdem. Der Vorsprung gegenüber dem gleich stark
gewichteten Vergleich beträgt 30 statt 36 und gegenüber dem Plan
ohne Zusatzterm gehen fünf vollständige neue Dreiermengen verloren.
Höchstens drei waren vorgesehen.

| Vergleich | Kurz /216 | Geübte Dreier /360 | AAB /180 | ABA /180 | ABB /180 | AAA /36 | Neue Dreier /360 | Alle sechs /60 | Vierer /2.160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ohne | 216 | 360 | 179 | 11 | 180 | 35 | 358 | 58 | 3 |
| AAB mit ABA | 216 | 357 | 180 | **47** | 179 | 35 | 352 | 53 | 0 |
| AAB mit ABB | 216 | 359 | 178 | 17 | 180 | 35 | 353 | 53 | 3 |

Nach jeweils 1.500 weiteren Updates liegt die Zahl korrekter
ABA-Antworten im gezielten Plan bei 0, 8, 21 und 47. Die Gewinne
gegenüber dem Plan ohne Vergleich betragen am Ende je Start
+4, +12, +8, +1, +7 und +4. Gegenüber dem gleich gewichteten Plan
sind es +2, +12, +7, +1, +4 und +4. Ein Leistungsplateau ist damit
noch offen. Gegenüber dem [älteren Versuch mit 22 Treffern](dialog-words-serial-onset.md)
ändert sich die Zusammenstellung der Pakete. Für eine Prüfung des
Fehlersignals zählen deshalb nur die drei oben genannten Pläne.

Bei den 18 Trainingsläufen entstanden je Graph 864.000
Tokenübergänge und 1.368.000 neuronale Takte. Je 504.000 reguläre
Ziele plus 0 oder 9.600 gewertete Unterschiede mit Gewicht 4.
Die Auswertung prüft jede der 30 Buchstabenkombinationen auf
genau 320 Vergleiche je trainiertem Graphen mit Zusatzterm.
Der Vergleich ist nur im Training aktiv. Alle Ausgaben stammen
von den elf direkten Neuronen.

Die Trainingsprozesse benötigten zusammen 434,55 CPU-Sekunden
und maximal 49.624 KiB Prozessspeicher, die Ausgabemessungen
5,36 CPU-Sekunden und die Exporte 0,23.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_contrast.py" "$d/dialog-words/serial-contrast.json.gz"
~~~

[Archiv](dialog-words/serial-contrast.json.gz) · [Prüfung](tools/dialog_word_serial_contrast.py) · [Tests](tools/test_dialog_word_serial_contrast.py)
