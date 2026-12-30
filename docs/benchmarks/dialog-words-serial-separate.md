# Zwei getrennte Fehlersignale reichen für ABA nicht aus

Das Netz gibt mit getrenntem Lernsignal **50 von 180** geübten
ABA-Folgen richtig aus. Im bisherigen gemeinsamen Vergleich sind es
47. Drei der sechs Netze verbessern sich. Beim längeren Vergleich bis
zur dritten Position kommen ebenfalls drei Antworten hinzu.
Beide verfehlen die [vorab gesetzte Grenze](dialog-words-serial-separate-protocol.md)
von 36 zusätzlichen Treffern. Im kürzeren Vergleich gehen zudem
neun ABB-Antworten verloren.

| Lernsignal | AAB /180 | ABA /180 | ABB /180 | Geübte Dreier ohne Wiederholung /360 | Neue Dreier /360 | Alle sechs /60 | AAA /36 | Vierer /2.160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemeinsam bis Stelle 2 | 180 | 47 | 179 | 357 | 352 | 53 | 35 | 0 |
| Getrennt bis Stelle 2 | 179 | 50 | 170 | 356 | 352 | 52 | 29 | 1 |
| Gemeinsam bis Stelle 3 | 180 | 28 | 180 | 360 | 356 | 56 | 34 | 2 |
| Getrennt bis Stelle 3 | 179 | 31 | 180 | 359 | 358 | 58 | 33 | 2 |

Alle vier Pläne erreichen 216 von 216 kurzen Antworten. Bei
1.500, 3.000, 4.500 und 6.000 Updates steigt die ABA-Leistung
des kurzen getrennten Vergleichs von 2 über 6 und 30 auf 50.
Die Differenzen zum gemeinsamen Vergleich betragen am Ende je
Start +2, −3, −7, +2, −2 und +11. Die
[mathematisch festgestellte Abschwächung des Lernsignals](dialog-words-serial-margins.md)
erklärt den beobachteten Fehler damit nur unzureichend. Die Werte
steigen am letzten Messpunkt noch. Ob mehr Übung hilft, bleibt offen.

## Reproduktion

Alle sechs Standardläufe stimmen an allen vier Messpunkten mit dem
[vorigen Vergleich](dialog-words-serial-contrast.md) bei der Prüfsumme
der Gewichte und sämtlichen freien Ausgaben überein. Das Programm
kontrolliert auch die Zahl der Unterschiede und das Gewicht je Intervall.
Die zusätzlichen Vergleiche laufen nur beim Lernen. Alle Ausgaben
entstehen weiterhin an den elf direkten Neuronen.

Die 24 Trainingsprozesse benötigten zusammen 634,18 CPU-Sekunden
und maximal 49.608 KiB Prozessspeicher, die Ausgabemessungen
7,03 CPU-Sekunden und die Exporte 0,31.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_separate.py" "$d/dialog-words/serial-separate.json.gz"
~~~

[Archiv](dialog-words/serial-separate.json.gz) · [Prüfung](tools/dialog_word_serial_separate.py) · [Tests](tools/test_dialog_word_serial_separate.py)
