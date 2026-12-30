# Welche Verzögerungen in der Frage überstehen die Netze?

Der beste der zwölf hier geprüften Pläne hält bei **56 von 288**
Paaren beide Antworten unter allen geübten Zeitmustern richtig.
Davon überstehen 32 auch die dritte Pausenposition an den Endsilben
der Frage. Bei zusätzlicher Variation der Definition schafft keines
der 36 Netze ein Paar über alle sieben Bedingungen.

## Was wird gezählt?

Das Netz entscheidet über einen unbekannten Namen. Lautet die Frage
`Wie viele Beine hat ein Kofemi?`, muss es für die Definition
von Kofemi die passende Zahl wählen und bei einer Definition von
Komife `?`. Wir prüfen die erste Tokenentscheidung auf derselben
Frage in diesen beiden Geschichten. Eine Vierergruppe verlangt
zusätzlich die entsprechenden Antworten auf die Frage nach Komife.
Die Zeitvergleiche zählen Schnittmengen derselben Fälle.
Siehe [Aufgaben und Namensaufteilung](dialog-words-suffix.md).

Pro Lernschritt erhalten alle 24 Beispiele denselben Pausenplan.
Eine 0 bedeutet den gewöhnlichen Takt. Positive Zahlen bezeichnen
die Zahl der vor der Pause gelesenen Tokens. Negative Zahlen geben
die Anzahl verbleibender Eingaben an. Bei `-4` liegen alle drei
Silben des fraglichen Namens und das Fragezeichen noch vor uns.
`-3`, `-2` und `-1` setzen je einen stillen Takt vor, zwischen
oder nach seinen beiden Endsilben. Die Definition bleibt dabei
gleich. `3`, `4` und `5` liegen in vollständigen Beispielen an den
entsprechenden Stellen des ersten Namens. Für Fragen ohne Definition
gelten dieselben Positionszahlen.

| Plan | Geübte Lücken | Normal | Alle geübten | Vierer geübt /144 | Frage in allen vier Zeiten | Ganze Namen normal /144 |
|---|---|---:|---:|---:|---:|---:|
| end | 0, −3, −1 | 1 | 0 | 0 | 0 | 0 |
| inside | 0, −3, −2 | 49 | 43 | 19 | 19 | 22 |
| stop | 0, −1, −2 | 67 | 56 | 24 | 32 | 22 |
| word | 0, −4, −1 | 1 | 0 | 0 | 0 | 0 |
| before | 0, 3, −3 | 0 | 0 | 0 | 0 | 0 |
| after | 0, 5, −1 | 33 | 19 | 1 | 8 | 12 |
| initial | 0, 1, −3 | 1 | 0 | 0 | 0 | 0 |
| last | 0, 1, −1 | 1 | 0 | 0 | 0 | 0 |
| initial-end | 0, 0, 1, 2, −3, −1 | 0 | 0 | 0 | 0 | 0 |
| both-end | 0, 0, 3, 5, −3, −1 | 1 | 0 | 0 | 0 | 0 |
| both | 0, 0, 0, 3, 4, 5, −3, −2, −1 | 4 | 0 | 0 | 0 | 0 |
| all | wie `both` ab dem ersten Update | 1 | 0 | 0 | 0 | 0 |

„Frage in allen vier Zeiten“ umfasst 0, −3, −2 und −1. Die letzte
Spalte verlangt bei normalem Takt vollständige Antworten einschließlich
Punkt bei beiden Tieren, allen abweichenden Anfragen und der Frage
ohne Definition. Die übrigen Spalten ohne Angabe eines Nenners
zählen Paare von 288.

Die 56 Paare von `stop` verteilen sich auf die drei Entwicklungsstarts
16530–16532 mit 48, 8 und 0 Treffern. Bei den vier Zeiten sind es
28, 4 und 0. Nur vier Vierergruppen überstehen alle vier Zeiten.
Bei `inside` stammen alle 43 geübten Paare aus Start 16530. Selbst
die besten Pläne bleiben damit stark vom Start abhängig.

Auf der [Seite der Definition](dialog-words-local-gaps.md) hatten
andere Übungen 44 Paare über sechs Zeiten erhalten. Hier gelingt
dies keinem Netz. Eine zeitliche Robustheit des gesamten Vergleichs
ist in diesen Versuchen offen.

## Daten, Abgleich und Kosten

Die [zwölf Pläne](tools/dialog_word_question_time.py) verwenden
dieselben 91 584 Trainingsfragen in 3 816 Updates, direkte Ports
und unveränderte Lernregeln. Je vollständigem Block erscheint jeder
Listeneintrag genau einmal. Die Mischung beginnt bei Update 1 909
und fügt 30 528 stille Takte ein. Nur `all` beginnt bei Update 1
und fügt 61 056 Takte ein. Die später beginnenden Läufe stimmen
in den ersten beiden Epochen in Modellprüfsumme, Fragen und
Antworten mit der Referenz `finish` überein.

Die 36 Trainingsprozesse benötigten 7 728,59 CPU-s, das Einfrieren
0,96 CPU-s und die regulären Messungen 732,71 CPU-s. Für die sieben
Zeitbedingungen kamen 51,38 CPU-s und für drei ergänzende
Bedingungen 22,53 CPU-s hinzu. Maximaler RSS pro Prozess 221 176 KiB.
Das sind Entwicklungsversuche ohne unabhängige Bestätigung.

~~~sh
cd docs/benchmarks
d=dialog-words/question-time
python3 -B tools/dialog_word_question_time.py "$d.json.gz" --prior dialog-words/suffix.json.gz
python3 -B tools/dialog_word_rhythm.py "$d.json.gz" "$d-rhythm.json.gz"
python3 -B tools/dialog_word_breaks.py "$d.json.gz" "$d-rhythm.json.gz" "$d-extra.json.gz"
~~~

Der erste Befehl erzeugt mit `--train FREIER_ORDNER --binary NEURAL_DIALOG`
ein neues Trainingsarchiv. Für die beiden Messungen dienen
`--root TRAININGSORDNER --binary NEURAL_DIALOG` und freie Dateinamen.
