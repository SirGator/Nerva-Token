# Welche Zellen bestimmen die Antwort nach einer Korrektur?

**Im bislang vollständig erfolgreichen Lauf der [Abstandsübung](dialog-words-rule-spacing.md)
kann eine Gruppe von 16 internen Zellen die spätere Wahl in 63
von 72 Fällen in beiden Richtungen umkehren.** Keine einzeln
getauschte Zelle erreicht das in diesem Lauf. Das Ergebnis gilt für
einen explorativ ausgewählten Graphen mit 64 internen Zellen und für
die hier definierten Eingriffe. Es lässt offen, wie viele Zellen
mindestens erforderlich sind.

## Verlauf und Eingriff

Die Frage ist durch [Sawagashira und Tanaka](https://www.nature.com/articles/s42003-025-08271-w)
angeregt. In ihrer Studie zur Aktualisierung visueller Erinnerungen
unterschieden sich kurzzeitige und anhaltende Aktivität. Hier prüfen
wir in einem künstlichen Netz, an welchen Zellen eine frühere
Anweisung und ihre Korrektur die Entscheidung beeinflussen.

Wir spielen zwei fortlaufende Verläufe ein. Die Ziffernfolge `21`
fordert am Ende den ersten Buchstaben, `12` den zweiten. Die drei
Fragen vor der zweiten Anweisung sowie alle weiteren Zwischenfragen
haben die Form `AA?`. Sechs zyklisch verschobene Präfixe und zwölf
untrainierte letzte Paare ergeben 72 Vergleiche je Abstand. Die
erste Ziffer, die Zwischenantworten und der Zeitplan entsprechen
dem [freien Versuch](dialog-words-changing-rule.md). Im Abstand 0
steht die zweite Ziffer direkt vor der entscheidenden Frage.

Der Prüfstand rekonstruiert den Zustand unmittelbar vor dem letzten
Buchstabenpaar. Die Auswertung des Eingriffs verlangt zwei vollständig
korrekte freie Verläufe aus derselben Modelldatei. Alle vorherigen
Antworten müssen mit den eingespielten Zeichen übereinstimmen.
Beide unveränderten Kontrollen müssen dieselbe nächste Entscheidung
wie die freie Generierung treffen. Beim Eingriff zählt der gewählte
Buchstabe. Der folgende Punkt wird nur in der freien Kontrolle geprüft.

Vier Gruppen enthalten die Zustände der Eingabe-, Kern- und
Ausgabezellen sowie den Rest einschließlich der synaptischen Spuren.
Die [Runtime](https://github.com/SirGator/NERVA/blob/d84d77c/docs/research/cell-transfer.md)
übernimmt beim Zellwechsel auch den vorherigen Aktivitätswert
und gegebenenfalls den langsamen Zustand. Die vollständige Kontrolle
testet alle 16 Kombinationen aus den beiden Vorgeschichten. Ein
kombinierter Zustand kann außerhalb natürlich erreichbarer Verläufe
liegen. Das Modell hat bei der eigentlichen Generierung keinerlei
Zugriff auf die zweite Vorgeschichte.

## Aktivität und Entscheidung auseinanderhalten

In der [ersten Serie](dialog-words/rule-order.json.gz) bei
`growth-change` nach 15 weiteren Aufgaben ist in 12 von 18
Präfixen die aktuelle Aktivität beider Ziffernzellen bei `12` und
`21` exakt gleich. Im Kern bleibt in allen 18 Fällen ein messbarer
Unterschied. Dennoch gelingt kein einziger der 216 vollständigen
Wechsel in beide Richtungen. Der Unterschied in der aktuellen
Aktivität reicht als Erfolgskriterium nicht aus.

Beim Lauf `plain-stages` mit Start 16531 in der
[zweiten Serie](dialog-words/rule-spacing-order.json.gz) sieht
das anders aus. Die Spalte „Alle Kombinationen“ verlangt, dass
die Vorhersage für sämtliche 16 Kombinationen dem Kern folgt.
Die anderen Spalten tauschen ausschließlich die angegebenen
inneren Zellen in beiden Richtungen. Ein Fall zählt, wenn beide
Antworten mit denen der Spender übereinstimmen.

| Neutrale Fragen seit Änderung | Alle Kombinationen | Ganzer Kern | Beste Einzelzelle | 8 Zellen | 16 Zellen | 32 Zellen |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 72 | 72 | 0 | 71 | 72 | 72 |
| 3 | 56 | 63 | 0 | 17 | 50 | 62 |
| 7 | 61 | 70 | 0 | 26 | 58 | 70 |
| 15 | 66 | 69 | 0 | 35 | 63 | 69 |

Jede Zelle wird separat getestet. Für die Gruppen sortieren wir
sie vorab nach der absoluten **mittleren gerichteten**
Aktivitätsdifferenz über die sechs Präfixe bei `11` und `22`
nach drei neutralen Fragen. Dabei werden nur Bestätigungen
verwendet. Eine feste Rangfolge gilt für alle Abstände und alle
letzten Fragen. Es gehen keine Antworten auf die abschließenden
Buchstabenpaare in die Sortierung ein. Ausgewählt werden die
ersten oder letzten Zellen sowie gleich große Gruppen aus fünf
fest reproduzierbaren Permutationen. Die Zellnummern der ersten
acht lauten in diesem Lauf `46 44 42 31 26 30 50 25`.

## Wie typisch ist das?

Wir prüfen alle drei Starts von `plain-stages`, `back4-shuffle`
und `back12-shuffle`. Von 3.240 Vergleichen sind 2.035 in beiden
Richtungen frei richtig. Der ganze Kern vertauscht in 487 dieser
Fälle die Wahl. Auf den oben ausgewählten Graphen entfallen
davon allein 274. Nur in sechs Fällen der ganzen Serie wirkt eine
einzelne interne Zelle in beiden Richtungen. Alle sechs betreffen
Zelle 36 desselben anderen Graphen nach einer Zwischenfrage.

| Größe | Größte Differenz | Kleinste Differenz | Fünf zufällige Gruppen je Graph |
|---:|---:|---:|---|
| 1 | 0 | 0 | 0, 0, 0, 0, 0 |
| 2 | 19 | 0 | 0, 0, 0, 0, 0 |
| 4 | 18 | 0 | 0, 0, 0, 0, 0 |
| 8 | 190 | 0 | 0, 0, 0, 0, 0 |
| 16 | 393 | 0 | 0, 1, 0, 0, 0 |
| 24 | 455 | 0 | 1, 25, 0, 16, 0 |
| 32 | 482 | 0 | 31, 110, 12, 23, 62 |
| 48 | 487 | 0 | 170, 284, 50, 21, 282 |

Jede Spalte zählt Eingriffe unter den 2.035 vorab richtigen
Vergleichen. Gleiche Anzahlen bei unterschiedlicher Gruppengröße
garantieren keine identischen Einzelfälle. Insbesondere können
weitere getauschte Zellen eine Wirkung auch aufheben.
Die kleine Stichprobe und die gezielte Auswahl der drei Bedingungen
erlauben keine Aussage über die Häufigkeit solcher Schaltungen.

## Reproduktion

| Diagnose | Graphen | CPU-s | Max. Prozess-RSS KiB |
|---|---:|---:|---:|
| Frühe Übungspläne, alle Gruppen und Aktivitäten | 60 | 63,54 | 38.648 |
| Abstandsübung, alle Gruppen und Aktivitäten | 72 | 98,86 | 42.680 |
| [Einzelzellen](dialog-words/rule-cells.json.gz) | 9 | 43,83 | 49.728 |
| [Teilgruppen](dialog-words/rule-groups.json.gz) | 9 | 42,35 | 54.544 |

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_rule_order.py dialog-words/rule-order.json.gz
python3 -B tools/dialog_word_rule_order.py dialog-words/rule-spacing-order.json.gz --source dialog-words/rule-spacing.json.gz
python3 -B tools/dialog_word_rule_cells.py dialog-words/rule-cells.json.gz
python3 -B tools/dialog_word_rule_groups.py dialog-words/rule-groups.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_rule*.py'
~~~

[Gruppentransfer](tools/dialog_word_rule_order.py) ·
[Einzelzellen](tools/dialog_word_rule_cells.py) ·
[Auswahl und Vergleich](tools/dialog_word_rule_groups.py).
Zur Neumessung `--root` mit den jeweiligen Trainingsordnern und
`--binary` mit dem Pfad zu `neural_dialog` ergänzen. Das neue
Ausgabearchiv darf noch nicht existieren.
