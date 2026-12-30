# Fast gleiche Wörter zuerst üben

Mit ähnlichen Beispielen zu Beginn gelingen **209 von 7.080**
neuen Paaren in allen vier Varianten. Bei gemischter Reihenfolge
sind es 100, bei verschiedenen Paaren zuerst 98. Von den 109
zusätzlichen Gruppen gegenüber der Mischung stammen 95 aus
dem ersten Startwert. Der [geforderte Unterschied](dialog-words-serial-similarity-protocol.md)
von jeweils 708 bleibt aus.

## Identische Lernpakete

Die drei neuen Pläne enthalten in der Entwicklung dieselben
1.180 Pakete mit jeweils 24 Fragen. Die Reihenfolge der Fragen in
jedem Paket ist gleich. Die anschließenden 3.540 Updates sind
in sämtlichen Plänen identisch. Für die frühere
[Kontrolle](dialog-words-serial-tempo.md) sind die Fragen und
Häufigkeiten dieselben, aber die Zusammensetzung der Pakete
während der Entwicklung unterscheidet sich.

| Reihenfolge | Erstes Wort / 14.160 | Zweites Wort / 14.160 | Neue Gruppen / 7.080 | Bekannte Gruppen / 7.080 | Neue Gruppen je Start |
|---|---:|---:|---:|---:|---|
| Ähnliche zuerst | 5.314 | 4.623 | 209 | 340 | 151, 11, 35, 12 |
| Verschiedene zuerst | 4.730 | 4.046 | 98 | 207 | 35, 43, 12, 8 |
| Pakete gemischt | 4.279 | 4.578 | 100 | 257 | 56, 20, 21, 3 |
| Frühere Kontrolle | 3.886 | 3.840 | 67 | 123 | 35, 17, 5, 10 |

Drei von vier Starts gewinnen in beiden Vergleichen. Die absolute
Leistung liegt noch weit unter 3.540 neuen vollständigen Gruppen.

## Wo tritt der Unterschied auf?

| Reihenfolge | Keine Stelle gleich / 4.200 | Eine Stelle gleich / 2.520 | Zwei Stellen gleich / 360 |
|---|---:|---:|---:|
| Ähnliche zuerst | 82 | 101 | 26 |
| Verschiedene zuerst | 13 | 60 | 25 |
| Pakete gemischt | 22 | 53 | 25 |
| Frühere Kontrolle | 11 | 43 | 13 |

Der zusätzliche Ertrag gegenüber der Mischung entfällt mit 60,
48 und einem Treffer vor allem auf die unähnlicheren Wortpaare.
Aus diesen vier bekannten Starts lässt sich keine allgemeine
Empfehlung zur Reihenfolge ableiten. Die [Studie zum Verberwerb](https://pubmed.ncbi.nlm.nih.gov/36410279/)
gab die Anregung für den Vergleich. Die Versuchspersonen und Aufgaben
dieser Studie sind mit unseren künstlichen Netzen nicht gleichzusetzen.

Die zwölf neuen Läufe benötigten im Training 484,744 CPU-Sekunden,
für die Auswertung 159,517 und für die Exporte 0,127. Der höchste
Prozessspeicher betrug 58.124 KiB.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_similarity.py" "$d/dialog-words/serial-similarity.json.gz"
~~~

[Archiv](dialog-words/serial-similarity.json.gz) · [Auswertung](tools/dialog_word_serial_similarity.py) · [Tests](tools/test_dialog_word_serial_similarity.py)
