# Mehr Übungszeit bringt mehr richtige Wiederholungen

Nach 18.000 statt 6.000 Updates lösen die Netze mit gemeinsamem
Vergleich **140 von 180** ABA-Folgen, beim getrennten Vergleich sind
es **141**. Die beiden Lernsignale lagen schon nach 6.000 Updates
nah beieinander. Selbst ohne Zusatzterm steigt die Zahl von
11 auf 121. Alle 18 Graphen verbessern sich bei dieser geübten
Wortform. **Kein Plan erreicht die geforderten 144** und somit auch
keiner die [gemeinsamen Qualitätsgrenzen](dialog-words-serial-duration-protocol.md).

| Vergleich | ABA nach 6.000 | ABA nach 18.000 | AAB /180 | ABB /180 | Neue Dreier /360 | Alle sechs /60 | AAA /36 | Vierer /2.160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ohne | 11 | 121 | 180 | 180 | 359 | 59 | 36 | 5 |
| Gemeinsam | 47 | 140 | 180 | 180 | 355 | 55 | 36 | 4 |
| Getrennt | 50 | 141 | 180 | 177 | 352 | 53 | 35 | 3 |

Bei jedem Plan gelingen zuletzt alle 216 kurzen und alle 360
geübten Dreier ohne Wiederholung. Die untrainierten Viererfolgen
zeigen weiterhin eine deutliche Längengrenze. Das untrainierte
Muster AAA gelingt auch dann, wenn viele geübte ABA-Folgen misslingen.

## Lernverlauf

Die Spalten folgen unmittelbar aufeinander. Jeder Abschnitt umfasst
1.500 Updates mit je 24 Aufgaben. Die erste Phase endet nach Spalte
eins, die zweite nach Spalte zwei. Nur der letzte Abschnitt wurde
über die bisherige Trainingsdauer hinaus verlängert.

| ABA /180 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ohne | 1 | 1 | 5 | 11 | 25 | 42 | 62 | 76 | 89 | 101 | 106 | 121 |
| Gemeinsam | 0 | 8 | 21 | 47 | 71 | 96 | 100 | 121 | 126 | 126 | 139 | 140 |
| Getrennt | 2 | 6 | 30 | 50 | 70 | 75 | 81 | 93 | 102 | 113 | 128 | 141 |

Die abschließenden ABA-Werte pro Start sind ohne Vergleich
21, 18, 20, 22, 25, 15, beim gemeinsamen Signal 24, 24, 24, 18,
25, 25 und beim getrennten Signal 23, 27, 24, 24, 15, 28.
In den ersten vier Abschnitten stimmen alle 72 Exporte und ihre
Antworten mit den [früheren](dialog-words-serial-contrast.md)
[Versuchen](dialog-words-serial-separate.md) überein.

Die Wiederholungen AAB, ABA und ABB werden im Training gezeigt.
Die Antwort auf eine ungeübte Buchstabenkombination prüfen wir
nur bei den neuen Dreiern aus verschiedenen Buchstaben. Der Versuch
trennt zusätzliche Übung noch nicht von der Zahl der Updates.

1.251,022 CPU-Sekunden im Training, 15,162 in den Messungen,
0,741 bei den Exporten. Höchster Prozessspeicher 129.108 KiB.
Pro Graph 1.512.000 reguläre Zielzeichen bei 4.104.000 neuronalen Takten.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_duration.py" "$d/dialog-words/serial-duration.json.gz"
~~~

[Archiv](dialog-words/serial-duration.json.gz) · [Prüfung](tools/dialog_word_serial_duration.py) · [Tests](tools/test_dialog_word_serial_duration.py)
