# Der direkte Vergleich ähnlicher Dreier reicht nicht aus

Der [vorab festgelegte Test](dialog-words-serial-neighbors-protocol.md)
scheitert. Mit Eingabepause und gezieltem gemeinsamen Üben ähnlicher
Dreier gelingen 254 von 540 geübten Wiederholungen. Bei der zeitlichen
Verschiebung gelingen 255. Über die sechs Starts betragen die
Differenzen +1, −2, 0, +2, −2 und 0. Die Schwelle lag bei 54
zusätzlichen Treffern und vier positiven Starts.

## Ergebnisse auf denselben Aufgaben

Die drei neuen Pläne verwenden bei jeder Folge von fünf Dreierupdates
dieselben 120 Aufgaben. `near` hält jede Wiederholung mit zwei
Folgen zusammen, die sich nur an einer der gleichen Stellen ändern.
`shift` verschiebt diese beiden Folgen gemeinsam. `loose` mischt
die 120 Aufgaben einzeln. Der [ursprüngliche Plan](dialog-words-serial-clock.md)
hat identische Gesamthäufigkeiten und trennt Übungen mit und ohne
Wiederholungen in eigene Updates.

| Taktung | Plan | Geübte ein oder zwei Zeichen /216 | Geübte Dreier ohne Wiederholung /360 | AAB /180 | ABA /180 | ABB /180 | Alle drei Typen /540 | Neue Dreier /360 | Neue Mengen vollständig /60 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eingabepause | Ursprünglich | 208 | 250 | 92 | 0 | 143 | 235 | 234 | 14 |
| Eingabepause | `near` | 212 | 320 | 83 | 0 | 171 | 254 | 292 | 23 |
| Eingabepause | `shift` | 214 | 327 | 81 | 0 | 174 | 255 | 309 | 29 |
| Eingabepause | `loose` | 215 | 316 | 80 | 0 | 169 | 249 | 290 | 26 |
| Ohne Pause | Ursprünglich | 5 | 330 | 113 | 59 | 175 | 347 | 305 | 28 |
| Ohne Pause | `near` | 7 | 321 | 133 | 51 | 173 | 357 | 302 | 20 |
| Ohne Pause | `shift` | 5 | 330 | 135 | 44 | 175 | 354 | 310 | 26 |
| Ohne Pause | `loose` | 6 | 334 | 147 | 53 | 174 | 374 | 308 | 26 |

**Keiner der vier Pläne mit Eingabepause löst eine ABA-Frage.**
Obwohl `fast` hier besser abschneidet, löst es höchstens sieben der
216 kürzeren Wörter. Bei der ungeübten Form AAA erreichen die neuen
Pläne mit Pause 27, 26 und 27 von 36, ohne Pause 1, 3 und 4. In der
zusätzlichen Viererprüfung erzielt kein Netz einen Treffer.

## Hat sich der direkte Vergleich tatsächlich verändert?

Eine Wiederholung hat vier mögliche geübte Nachbarn, wenn man beide
Positionen berücksichtigt. Über 43.200 Wiederholungen je Taktung
erscheinen zugleich mindestens zwei verschiedene solche Nachbarn
bei `near` in allen 43.200 Fällen, bei `shift` in 9.436 und bei
`loose` in 13.707. Die Manipulation hat damit die beabsichtigte
Wirkung auf die Zusammensetzung. Sie kann auch die Streuung der
Gradienten verändern. Ein nutzbringender Einfluss der engsten
Gruppierung lässt sich an diesen sechs Pilotstarts nicht zeigen.

Die 36 zusätzlichen Netze verbrauchten zusammen 167,40 CPU-Sekunden
für das Training und 8,72 sowie 0,46 CPU-Sekunden für Antworten und
Exporte. Maximal 32.972 KiB pro Prozess. Vier Messungen zu je 612
Fragen ergeben 88.128 Ausgaben. Die alten Kontrollen sind separat
archiviert.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_neighbors.py \
  docs/benchmarks/dialog-words/serial-neighbors.json.gz
~~~

[Messdaten](dialog-words/serial-neighbors.json.gz) · [Kontrollen](dialog-words/serial-clock.json.gz) · [Berechnung](tools/dialog_word_serial_neighbors.py) · [Tests](tools/test_dialog_word_serial_neighbors.py)
