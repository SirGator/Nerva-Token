# Die Pause vor der Antwort hilft kurzen Folgen und schadet ABA

Im [vorab geplanten Vergleich](dialog-words-serial-onset-protocol.md)
bringt eine Pause nur nach dem Fragezeichen gegenüber Pausen sowohl
zwischen den Eingaben als auch danach **zwei Treffer weniger** bei
ABA. Das verfehlt das Ziel von 54 zusätzlichen Treffern. Bei den
einzelnen Starts sind es −2, +2, −6, −2, +3 und +3. Kürzere Folgen
bleiben vollständig richtig, die Zahl vollständiger neuer Dreiermengen
sinkt um eine.

| Zellparameter zu Beginn | Pause | Kurz /216 | Geübte Dreier /360 | AAB /180 | ABA /180 | ABB /180 | AAA /36 | Neue Dreier /360 | Alle sechs /60 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stark | keine | 34 | 292 | 179 | **110** | 146 | 28 | 292 | 20 |
| stark | zwischen | 163 | 50 | 180 | 28 | 20 | 36 | 50 | 0 |
| stark | danach | 216 | 358 | 152 | 20 | 169 | 34 | 351 | 52 |
| stark | beides | 216 | 360 | 177 | 22 | 180 | 36 | **353** | **53** |
| mild | keine | 21 | 318 | 176 | 38 | 159 | 36 | 318 | 37 |
| mild | zwischen | 52 | 42 | 176 | 10 | 0 | 36 | 34 | 0 |
| mild | danach | 216 | 350 | 171 | 5 | 173 | 36 | 328 | 40 |
| mild | beides | 216 | 355 | 179 | 28 | 157 | 36 | 302 | 22 |

Alle Varianten trainieren 6.000 Updates, jeweils mit denselben
144.000 Präsentationen und 504.000 Zielereignissen. 46 Neuronen
und 713 Synapsen pro Graph. Bei `strong-both` steigt ABA von 0 auf
6, 8 und 22 Treffer, während die neuen Dreiergruppen schon nach
3.000 Updates 54 von 60 erreichen. `strong-fast` löst bei ABA
35, 79, 95 und 110, scheitert zum Schluss aber an 182 der 216
kürzeren Folgen. Bei 2.160 ungeübten Viererfolgen pro Variante
erreicht `mild-both` 20, `strong-both` zehn, alle übrigen null.
Keine Variante erfüllt alle Kriterien.

## Überstimmt das wiederholte Zeichen die Mitte?

In einer nachträglichen Diagnose vergleichen wir `ABA?` mit `ACA?`
und allen entsprechenden Paaren. Nach dem Fragezeichen und der
jeweils vorgesehenen Pause erhält das Netz den richtigen gemeinsamen
Anfang `A`. Damit ist messbar, was es in der Mitte ausgeben würde,
auch wenn bereits der erste Buchstabe misslang. Wo der Anfang frei
richtig war, muss die Entscheidung mit dem ursprünglichen freien
Lauf übereinstimmen.

| Plan | Erster Buchstabe frei richtig | Mitte bei korrektem Beginn richtig | Mitte verliert gegen A | Dabei allein auf Rang zwei | Freie Folge AAA | Median Logit B minus A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `strong-fast` | 146 | 153 | 27 | 27 | 23 | +0,844 |
| `strong-before` | 98 | 87 | 93 | 93 | 70 | −0,066 |
| `strong-after` | 180 | 30 | 150 | 150 | 123 | −1,821 |
| `strong-both` | 180 | 47 | 133 | 133 | 108 | −0,747 |
| `mild-fast` | 159 | 48 | 132 | 132 | 120 | −0,526 |
| `mild-before` | 169 | 12 | 168 | 168 | 159 | −0,709 |
| `mild-after` | 180 | 12 | 168 | 168 | 139 | −2,371 |
| `mild-both` | 180 | 45 | 135 | 135 | 92 | −0,721 |

Je 180 Aufgaben. **In allen 1.440 Fällen schlägt das mittlere Zeichen
bei richtigem Anfang die vier übrigen Buchstaben außerhalb von A
und B.** Im Plan `strong-both` wird 25-mal AAB, 25-mal ABB und
108-mal AAA ausgegeben. Ein Eingriff, der ein früheres Zeichen
immer unterdrückt, würde gerade korrekte Wiederholungen gefährden.

## Wo lässt sich die Präferenz übertragen?

Für jeden Graphen gibt es 60 Paare mit gleichen Enden, zwei
verschiedenen mittleren Zeichen und 16 komplementären Kombinationen
der Zustände beider Fragen. Wir tauschen kurz vor dem gemeinsamen
ersten Ausgabezeichen die Aktivität von Eingabe-, Kern- und
Ausgabezellen sowie den Restzustand einschließlich der Synapsen
gruppenweise aus. Der Austausch gilt als erfolgreich, wenn in
beiden Richtungen das jeweils eingesetzte mittlere Zeichen das
andere überholt.

Bei `strong-both` genügt der Kern in 297 von 360 Paaren, die
Ausgabezellen in drei, beide zusammen in 360. Tauscht man beide
zusammen, gewinnen die eingesetzten Zeichen in nur 47 der 360
Paare auch gegen alle weiteren Ports. Die Paare überlappen sich.
Jede Folge kommt viermal vor. Der Versuch lokalisiert übertragbare
Information für diesen Zeitpunkt, ohne daraus den alleinigen
Speicherort abzuleiten.

## Aufwand und Kontrolle

48 Trainingsläufe mit zusammen 905,32 CPU-Sekunden und maximal
49.624 KiB Prozessspeicher, 11,92 CPU-Sekunden für die Ausgaben,
0,56 für den Export. Die 46.080 Zustandskombinationen benötigten
weitere 0,97 CPU-Sekunden und maximal 33.644 KiB. Der Code prüft
alle 16 Kombinationen in der tatsächlichen zeitlichen Reihenfolge,
die Modellprüfsummen und identische Ausgaben für einen unveränderten
Zustand unabhängig vom Vergleichspartner.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_onset.py" "$d/dialog-words/serial-onset.json.gz"
python3 -B "$d/tools/dialog_word_serial_competition.py" "$d/dialog-words/serial-competition.json.gz"
~~~

[Training](dialog-words/serial-onset.json.gz) · [Eingriffe](dialog-words/serial-competition.json.gz) · [Diagnose](tools/dialog_word_serial_competition.py) · [Tests](tools/test_dialog_word_serial_competition.py)
