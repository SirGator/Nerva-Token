# Die erste Rückmeldung hilft beim Wechsel zur zweiten Ziffer

**Bei 1.205 der 1.221 unerwünschten Wiederholungen gewinnt die
erste Ziffer auch ohne Rückmeldung erneut.** Die korrekte Rückgabe
verhindert in 436 anderen Fällen eine Wiederholung und lässt die
zweite Ziffer gewinnen. Ein pauschales Entfernen des eigenen Signals
würde gerade dort schaden.

## Kontrollierter Eingriff

Aus den [vier Tauschläufen](dialog-words-serial-digits.md) bleiben
3.508 neue Folgen mit vier unterschiedlichen Ziffern und richtigem
ersten Zeichen. Wir verwenden die gleichen eingefrorenen Netze,
Fragen und Entscheidungszeitpunkte. Die Spalten Verlust und Gewinn
zeigen die Änderung bei Ersatz des ersten Zeichens durch gleich
lange Stille.

| Start | Geprüft | Zweite richtig mit Rückgabe | Mit Stille | Verlust | Gewinn | Davon korrigierte Wiederholungen |
|---|---:|---:|---:|---:|---:|---:|
| 17111 | 867 | 468 | 402 | 71 | 5 | 3 |
| 17112 | 876 | 526 | 303 | 225 | 2 | 1 |
| 17113 | 823 | 373 | 270 | 108 | 5 | 5 |
| 17114 | 942 | 575 | 542 | 37 | 4 | 3 |
| Gesamt | 3.508 | 1.942 | 1.517 | 441 | 16 | 12 |

Die [vorab formulierte Erklärung](dialog-words-serial-digit-feedback-protocol.md)
verlangte mit Stille mindestens 351 zusätzliche Treffer. Tatsächlich
gehen netto 425 verloren. Der Vorsprung der zweiten Ziffer über die
erste steigt mit Stille in 1.684 Fällen und fällt in 1.824. Die
mediane Änderung beträgt −0,00333. Eine kleine Verschiebung kann
über die Ausgabe entscheiden, wenn beide Ziffern knapp beieinander
liegen.

## Wann erreicht der Reiz die Ausgabe?

| Takt | Welche Ziffer gewinnt? | Erste | Zweite |
|---|---|---:|---:|
| 13 | Erste Entscheidung in der ausgewählten Teilmenge | 3.508 | 0 |
| 14 | Nach einem weiteren Takt | 3.130 | 344 |
| 15 | Nach zwei weiteren Takten | 2.412 | 994 |
| 16 | Nach drei Takten mit korrektem Rückreiz | 1.221 | 1.942 |
| 16 | Nach drei Takten ohne Rückreiz | 1.773 | 1.517 |

Die übrigen Ausgaben gehören zu anderen Zeichen. Für alle 8.000
neuen Fragen stimmen an den Takten 14 und 15 sämtliche zwölf
Ausgabewerte nach Rückgabe und Stille überein. Bei 1.216 der 1.221
unerwünschten Wiederholungen gewinnt die erste Ziffer durchgehend
von Takt 13 bis einschließlich Takt 16. Diese nachträgliche
Auswertung spricht für eine anhaltende Präferenz. Ob sie auf
bestimmte Zellen oder synaptische Spuren zurückgeht, bleibt offen.

Jede der sechs in einer Folge fehlenden Ziffern dient zusätzlich
einmal als Rückreiz. Die zweite Ziffer gewinnt bei 9.081 von
21.048 Versuchen, im Mittel bei 43,14 Prozent je Frage. Der fremde
Reiz gewinnt selbst kein einziges Mal. Wenn die ersten beiden
Ziffern tatsächlich gleich sein sollen und die erste stimmt,
gelingen mit Rückreiz 762 und ohne 770 von 799 zweiten Ziffern.
Diese kleine Gegenbewegung spricht dafür, gewollte Wiederholungen
getrennt zu bewerten.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_digit_feedback.py \
    docs/benchmarks/dialog-words/serial-digit-feedback.json.gz
~~~

Die [Prüfung](tools/dialog_word_serial_digit_feedback.py) verwendet auch
das Archiv `serial-digits.json.gz`. Die 128.000 Durchläufe kosteten
zusammen 20,856 CPU-Sekunden. Die maximale Prozessgröße betrug
42.432 KiB. Gespeichert sind die Gewinner, die beiden Differenzen
zwischen zweiter und erster Ziffer sowie Gleichheitsprüfungen der
frühen Ausgabewerte. Beim Erfassen werden alle zwölf Werte verglichen.
Der Prüfer kontrolliert die freie erste Wahl und bei korrektem Anfang
die freie zweite Wahl gegen die früheren Ausgaben. Für eine eigene
Messung mit demselben Programm und den vier ursprünglichen Exporten
zusätzlich `--root digits --binary target/release/examples/neural_dialog
--jobs 2` mit einem neuen Archivpfad verwenden.
