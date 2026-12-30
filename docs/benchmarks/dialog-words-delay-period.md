# Erzeugt die Übung des Satzpunkts den Zeiteffekt?

Ohne Training des Punkts gewinnt er in den untersuchten Zeitfenstern
viel seltener. **Die Entscheidung zwischen Gleichheit und Abweichung
bleibt zeitabhängig.** Bei einem Timing hilft die kürzere Übung, bei
einem anderen verschlechtert sie das Ergebnis.

## Derselbe Anfang, verschiedene Fortsetzungen

Für acht [Pausenpläne](dialog-words-delay-training.md) verwenden wir
vier Formen der Rückmeldung. In der früheren Kontrolle wird immer
die Zahl mit Punkt verlangt. `number` gibt dem Netz ausschließlich
den Fehler der Zahl. Bei `late` kommt der Punkt nach der ersten
Trainingshälfte hinzu, `alternate` wechselt ab Anfang mit jedem Update
zwischen kurzen und vollständigen Antworten. Alle Modelle erzeugen in
der Prüfung zwei aufeinanderfolgende Zeichen. Für die Hauptauswertung
zählt hier allein die **erste** Entscheidung unter elf möglichen
Ausgabeneuronen.

Die Tabelle gibt je Plan die Zahl der neuen Namen mit korrekter
Entscheidung zu allen zwölf Fragen bei allen drei Abständen 0, 1 und 2 an.
Drei Starts, insgesamt 36 Namen je Plan.

| Pausenplan | Immer mit Punkt | Nur Zahl | Später mit Punkt | Abwechselnd |
|---|---:|---:|---:|---:|
| plain | 1 | 0 | 0 | 0 |
| one | 0 | 0 | 0 | 1 |
| two | 0 | 0 | 0 | 0 |
| near | 4 | 0 | 0 | 0 |
| within | 5 | 10 | 0 | 0 |
| outer | 17 | 6 | 0 | 5 |
| wide | 0 | 1 | 0 | 0 |
| spread | 0 | 5 | 0 | 0 |

Über vier zusätzliche Takte hinweg, also bei allen fünf Abständen
von 0 bis 4, erreicht keine Kombination einen vollständigen Namen.
Beim Training ohne Zusatzpause und ohne Punkt werden bei Abstand
null 36/36, bei einem Takt 1/36 und bei zwei Takten 0/36 Namen
erkannt. Der Punkt gewinnt unter diesen Bedingungen kein einziges Mal.
Mit Punkttraining lauten die Werte 33, 5 und 1 bei 0, 66 und 189
vorzeitigen Punkten in jeweils 432 Antworten.

Bei `outer` und durchgängiger Punktübung bleiben 17 Namen bei allen
ersten Entscheidungen richtig, aber nur 13 einschließlich der
Fortsetzung. Der bei [deutschen Verben](dialog-words-german-check.md) hilfreiche
regelmäßige Wechsel schneidet hier schwach ab.
Die Zahlen stammen aus Entwicklungsstarts. Der Punkt verändert auch
die Zahl der Übergänge und die Verteilung der Lernsignale.

## Reproduktion

72 zusätzliche Graphen, 58.752 Fragen pro Graph. Bei `number`
58.752 Zielzeichen, bei `late` und `alternate` 88.128, in den
wiederverwendeten Kontrollläufen 117.504. Die Eingaben und ihre
Taktpläne stimmen innerhalb eines Vergleichs überein. Die ersten
beiden gespeicherten Graphen von `number` und `late` sind für jeden
Start und jeden Pausenplan bytegleich. In allen Varianten werden
dieselben 144 Fragen mit gleich langen freien Antworten geprüft.

Training 875,36 CPU-s, Prüfungen 13,12 CPU-s, Einfrieren 0,67 CPU-s,
580.608 zusätzliche freie Antworten in 111,71 CPU-s. Höchster RSS
51.592 KiB je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_period.py dialog-words/delay-period.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_period.py'
~~~

[Programm](tools/dialog_word_delay_period.py) · [Rohdaten](dialog-words/delay-period.json.gz)
