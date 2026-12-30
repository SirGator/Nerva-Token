# Getrennte Lernsignale für zwei konkurrierende Buchstaben

Eine sehr sichere AAB-Antwort kann [den Fehler bei ABA überdecken](dialog-words-serial-margins.md).
Vor den ersten Trainingsläufen mit getrennten Vorsprüngen legen wir die
Auswertung fest. Alle Graphen verwenden das [identische Übungsprogramm](dialog-words-serial-contrast-protocol.md)
der Variante `outer`, denselben Takt und dieselben sechs Pilotstarts.
Die gewöhnliche Vorhersage des nächsten Zeichens bleibt aktiv.

Für die zwei korrekten gegenüber den vertauschten Zielen seien $x$ und
$y$ die einzelnen Vorsprünge. Bei $p(t)=\log(1+\exp(-t))$ sind die
beiden Varianten $p(x+y)$ sowie $(p(2x)+p(2y))/2$.
[Wert und Ableitungen bei gleichen Vorsprüngen stimmen überein](https://github.com/SirGator/NERVA_Math/blob/48fc58d/docs/response-margins.md).
Beide Varianten haben genau dieselbe Vergleichsmasse pro Paar.

| Kürzel | Bewertete Antwortpositionen | Zusatzgewicht je Unterschied | Anzahl Unterschiede |
| --- | --- | ---: | ---: |
| `joint`, `separate` | 1 bis 2 | 4 | 9.600 |
| `joint-full`, `separate-full` | 1 bis 3 | 1 | 52.800 |

Bei den längeren Vergleichen tragen auch weitere Paare mit gleicher
erster und zweiter Stelle ein Lernsignal. Sie werden getrennt
beurteilt, da die Gesamtsumme des Zusatzgewichts steigt.

## Entscheidung

Der erneute Standardlauf muss die archivierten Gewichte und freien
Ausgaben des [bisherigen Vergleichs](dialog-words-serial-contrast.md)
reproduzieren. Primär soll `separate` gegenüber `joint` mindestens
36 weitere ABA-Antworten vollständig richtig ausgeben und bei
mindestens vier Starts besser sein. Höchstens neun Treffer je
benachbartem Wiederholungstyp und drei vollständige neue
Dreiermengen dürfen verloren gehen. Sekundär legen wir denselben
Maßstab an den längeren Vergleich an. Für eine unabhängige
Wiederholung verlangen wir zusätzlich die
[gemeinsamen Qualitätsgrenzen](dialog-words-serial-onset-protocol.md#entscheidung).
Eine Aussage zur Sprachqualität erfordert eine eigene Messung im Dialognetz.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_separate.py split.json.gz \
  --binary target/release/examples/neural_dialog --train split --jobs 2
~~~
