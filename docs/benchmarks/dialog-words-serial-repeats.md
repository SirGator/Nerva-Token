# Die Wiederholungen erschweren auch geübte Wörter

Der [vorab formulierte Vergleich](dialog-words-serial-repeats-protocol.md)
scheitert. Bei Wiederholung des ersten Zeichens an der dritten Stelle
(`ABA`) bestehen null von 60 Gruppen den Test aller sechs Reihenfolgen,
bei `ABB` eine. Erwartet waren mindestens sechs Gruppen mehr für `ABA`
und ein Vorteil bei vier Starts. In fünf Starts liegen beide Varianten
gleichauf, im übrigen siegt `ABB`.

## Gleiche Anzahl Zeichen, andere Wiederholung

1.500 Updates pro Graph, je 36.000 Aufgaben und 126.000 Ziele.
300 Übungsgruppen aus jeweils 24 Aufgaben enthalten in jeder Variante
Wiederholungen. Die Referenz aus dem [vorigen Experiment](dialog-words-serial.md)
verwendet an denselben Stellen weitere Übungen mit drei unterschiedlichen
Zeichen. Das Netz hat 46 Neuronen, 713 Synapsen und zwei Takte je Token.
Die sechs bekannten Starts sind ein Pilotversuch.

| Zusatzübungen | Geübte Dreier / 360 | Neue Dreier / 360 | Mitte richtig / 360 | Mitte wiederholt letztes Zeichen | Alle Umstellungen / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Referenz | 321 | 279 | 289 | 71 | 21 |
| AAB | 108 | 90 | 177 | 183 | 0 |
| ABA | 103 | 87 | 161 | 199 | 0 |
| ABB | 168 | 172 | 179 | 181 | 1 |
| Gleichmäßig | 116 | 106 | 162 | 198 | 0 |

Die mittlere Stelle wurde bei jedem neuen Wort entweder korrekt oder mit
dem letzten Zeichen ausgegeben. Ein falsches drittes Zeichen kann außerdem
verhindern, dass ein Wort mit richtiger Mitte vollständig gelingt. Schon
bei den bekannten Dreiern brechen die Trefferzahlen ein. Es liegt daher
mehr vor als eine Schwierigkeit der Übertragung.

| Geübt | AAB / 180 | ABA / 180 | ABB / 180 | AAA / 36 | Zwei verschiedene Zeichen / 180 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AAB | 1 | 0 | 4 | 0 | 151 |
| ABA | 0 | 0 | 17 | 0 | 163 |
| ABB | 0 | 0 | 146 | 0 | 159 |
| Gleichmäßig | 0 | 0 | 40 | 0 | 159 |

Die ersten drei Zeilen enthalten je eine geübte und zwei ungeübte
Wiederholungsarten. In der letzten Zeile wurden alle drei geübt. Die
Einerfolgen bleiben bei 36 von 36, die Viererfolgen bei null von 2.160.
Die bloße Position gleicher Zeichen macht hier einen großen Unterschied.
Ein möglicher Einfluss der Reizdauer oder der Gruppierung innerhalb eines
Updates ist bisher offen.

Die [24 Trainingsläufe](dialog-words/serial-repeats.json.gz) benötigten
181,55 CPU-Sekunden zusammen, die Auswertung der Zwischenstände 9,58 und
deren Export 0,31. Höchster gemessener Prozessspeicher 31.028 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_repeats.py docs/benchmarks/dialog-words/serial-repeats.json.gz
~~~
