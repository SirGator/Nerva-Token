# Wann braucht die Zeichenfolge Zeit?

Die [Eingabepause](dialog-words-serial-confirm.md) und die
[Temperatur](dialog-words-serial-temperature-protocol.md) führen bei der
geübten Form ABA noch zu keiner richtigen Antwort im Plan mit Eingabepause.
Als Orientierung für die nächste Zerlegung dienen
[Experimente zur zeitlichen Ordnung](https://pubmed.ncbi.nlm.nih.gov/18194059/)
und die [getrennte Messung der Antwortvorbereitung](https://pmc.ncbi.nlm.nih.gov/articles/PMC10028597/).
Wir trennen die Abstände während der Aufnahme vom Intervall bis zur
ersten Ausgabe. Die künstlichen Takte sind keine biologischen Zeitwerte.

## Plan

Sechs Pilotstarts 17035 bis 17040. Derselbe [Plan mit Wiederholungen](dialog-words-serial-repeats-protocol.md)
wird viermal in derselben Reihenfolge bearbeitet, über 6.000 Updates
mit einer durchgehenden Entwicklung, Stabilisierung und Feinabstimmung.
Gemessen wird nach 1.500, 3.000, 4.500 und 6.000 Updates. Durch die
längeren Phasen ist das erste Viertel keine Wiederholung der früheren
vollständig abgeschlossenen 1.500 Updates. Die Topologie bleibt fest.
Bei einem Takt je Zeichen variieren wir zwei Pausen getrennt.

| Name | Takt zwischen je zwei Eingaben einschließlich vor dem Fragezeichen | Takt nach dem Fragezeichen | Gesamttakte |
| --- | ---: | ---: | ---: |
| `fast` | 0 | 0 | 864.000 |
| `before` | 1 | 0 | 1.224.000 |
| `after` | 0 | 1 | 1.008.000 |
| `both` | 1 | 1 | 1.368.000 |

Die Antwort wird ohne weitere Pausen rückgekoppelt. Wir kreuzen
dieses Raster mit zwei bereits eingesetzten Startwerten der
[zellulären Aktualisierung](../neural-dialog.md#zustandsabhängige-aktualisierung).
Bei `strong` sind die Koeffizienten von früherer Aktivität,
Eingangsstrom und Offset (−4, 8, −0,5), bei `mild` (−1, 4, −0,5).
Die Gedächtniszahl bleibt zu Beginn 0,3. Während des Trainings lernen
diese Parameter. Beide Koeffizienten ändern sich gemeinsam.
Die gemeinsame Ausgabetemperatur beträgt 0,02.

## Entscheidung

Primär prüfen wir vor dem Lauf, ob unter `strong` der zusätzliche
Takt erst nach dem Fragezeichen genügt. Gegenüber `both` muss `after`
bei ABA mindestens 54 der 180 Fälle hinzugewinnen und bei mindestens
vier Starts mehr Fälle lösen, höchstens zehn von 216 kürzeren Wörtern
und höchstens drei vollständige neue Dreiermengen verlieren.

Für eine unabhängige Wiederholung suchen wir darüber hinaus wieder
mindestens 42 vollständige neue Mengen aus 60, 342 der 360 geübten
Dreier ohne Wiederholung, 206 von 216 kürzeren Wörtern und 144 der
180 Aufgaben **je** Wiederholungsform. Das Raster ist eine Suche
nach Kandidaten. Ein Training auf Viererfolgen findet hier noch nicht statt.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_onset.py onset.json.gz \
  --binary target/release/examples/neural_dialog --train onset --jobs 2
~~~
