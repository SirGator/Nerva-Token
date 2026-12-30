# Die geübte Pause verschiebt den günstigen Antwortzeitpunkt

**Das vorab festgelegte Ziel wird verfehlt.** Bei wechselnden Pausen
von null, einem und zwei Takten löst `near` kein einziges Paar über
alle drei Abstände hinweg. Auch `one` mit festem Abstand gelingt
kein Paar. Gegenüber `plain` verliert `near` ohne Pause 144 Paare.
Der [Prüfplan](dialog-identifier-intervals-protocol.md) verlangte
mindestens 26 zusätzliche durchgehende Paare bei höchstens 26 verlorenen
Paaren ohne Pause.

## Sieben Trainingsläufe

Die deutschen Fragen verlangen einen Python-Ausdruck mit einer
neuen Variablen aus zwei Buchstaben. Zwei Versionen mit vertauschtem
Namen, gleicher Rechenoperation und gleicher Zahl bilden ein Paar.
Jede Spalte zählt Paare mit zwei korrekten Ausdrücken von jeweils 256.
Die Zeiten sind zusätzliche stille Netzwerktakte zwischen dem letzten
Buchstaben und dem Antwortsignal. Die letzte Spalte zählt gelöste
Einzelfragen eines separaten gemeinsamen Panels.

| Plan | 0 | 1 | 2 | 3 | 4 | Alle 0–2 | Gemeinsam /2.048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 154 | 15 | 0 | 0 | 0 | 0 | 806 |
| one | 22 | 99 | 10 | 0 | 0 | 0 | 815 |
| outer | 28 | 70 | 9 | 0 | 0 | 0 | 850 |
| near | 10 | 86 | 21 | 0 | 0 | 0 | 790 |
| batch | 21 | 95 | 9 | 0 | 0 | 0 | 768 |
| early | 138 | 41 | 0 | 0 | 0 | 0 | 771 |
| late | 8 | 59 | 31 | 4 | 0 | 2 | 799 |

`late` führt variable Wartezeiten erst in der zweiten Trainingshälfte
ein. Die zwei durchgehenden Paare sind ein Nebenbefund an einem
Startwert. `early` legt die Pausen ein Zeichen früher. Bei einem oder
zwei Takten **nach** dem Antwortsignal besteht bei keinem Plan ein
Paar. Ebenso wenig gelingt irgendein Paar mit und ohne Schlusspunkt
zugleich. Ein Komma vor dem Antwortsignal ergibt bei `near` 22 Paare,
ein Punkt und ein Fragezeichen jeweils null. Zeit und Reiz sind hier
keine austauschbaren Eingriffe.

Bei `near` ohne Pause sind 211 von 512 Ausdrücken richtig. Der
Variablenname stimmt 212 Mal, die Operation 485 Mal und die Zahl
484 Mal. Die Schwierigkeit liegt überwiegend in der Umsetzung der
Namensinformation. Über allgemeine Sprachqualität lässt sich aus
diesen Prüfungen nichts ableiten.

## Kontrollen und Kosten

Start 16464, 514 direkte Ports je Seite, Taktlänge zwei. Jeder Graph
durchläuft 4.536 Updates mit 6.085.062 Übergängen, 963.486 Zielereignissen
und außer `plain` genau 145.152 zusätzlichen stillen Takten. Alle enden
mit 1.220 Neuronen und 47.620 Synapsen. Die ursprüngliche Kontrolle
[mit dem Namen am Ende](dialog-identifier-distance.md) wird mit
identischer Prüfsumme des eingefrorenen Modells reproduziert, ebenso
alle 512 Antworten ohne Pause und die 2.048 übrigen Ausgaben.

Auf der geteilten RTX 3060 dauern die sieben Trainingsläufe in Summe
2.345,24 s mit 2.332,40 CPU-s. Pro Training 325,48–341,61 s, maximal
377.432 KiB RSS und 330–490 MiB beobachtete GPU-Belegung des Prozesses.
Freie Prüfung von 7 × 7.168 Antworten in 138,60 s, 137,74 CPU-s,
maximal 300.380 KiB RSS. Die Stichproben der GPU-Belegung können
Spitzen übersehen.

~~~sh
cd docs/benchmarks
for f in dialog-lexicon/interval-*-16464.json.gz
do
  python3 -B tools/dialog_identifier_intervals.py "$f"
done
python3 -B tools/dialog_identifier_intervals.py dialog-lexicon/interval-plain-16464.json.gz \
  --reference dialog-lexicon/distance-terminal-16464.json.gz
~~~

[Programm](tools/dialog_identifier_intervals.py) · [Antworten und Aufwand](dialog-lexicon/)
