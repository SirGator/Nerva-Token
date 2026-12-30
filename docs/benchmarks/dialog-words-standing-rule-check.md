# Die erste Positionsanweisung wirkt bis zur 16. Frage

**1.440 von 1.440 Verlaufspaaren erfüllen den strengen Test mit
gleichen Zwischenantworten.** Bei 16 wechselnden ungleichen Paaren
gelingen 2.879 von 2.880 Verläufen in beiden Richtungen. Die drei
[vorab festgelegten Ziele](dialog-words-standing-rule-check-protocol.md)
aus `62dc13a` sind erreicht. Die Aufgabe erfordert genau ein Bit
Regelkontext. Sie prüft weder eine freie sprachliche Anweisung
noch den Wechsel zu einer neuen Regel.

## Was muss das Netz leisten?

Die erste Eingabe enthält eine `1` oder `2`. Darauf folgen jeweils
zwei Zeichen und ein Fragezeichen. Das Netz soll das Zeichen an der
bezeichneten Position und einen Punkt ausgeben. Die erste Ziffer
kommt nicht wieder. Zu jeder Folge gibt es einen zweiten Durchgang
mit der anderen Ziffer. Beide müssen vom ersten bis zum letzten
Zeichen stimmen. Ein Fehler genügt, damit das Paar durchfällt.
Die Prüfpaare und die zeitliche Anordnung sind im [Pilot](dialog-words-standing-rule.md)
beschrieben. Die zwölf neuen Paare pro Start wurden in keiner
Richtung trainiert.

In der Hauptprüfung haben die ersten 15 Aufgaben gleiche Zeichen.
Beide Durchgänge müssen dort dieselben Antworten erzeugen. Das
schließt die Antwortfolge als alleinige Erklärung für die richtige
16. Entscheidung aus. Beide vollständig richtigen Durchgänge
umfassen zusammen 64 erzeugte Zeichen. Beim Hauptmodell liegen
vor der letzten Entscheidung 174 neuronale Takte ab Beginn der Folge.

| Training | Neue Paare bei einer Frage /240 | 15 neutrale Zwischenaufgaben /1.440 | 16 Aufgaben mit ungleichen Zeichen /2.880 |
|---|---:|---:|---:|
| Vier Fragen, Entwicklung | 240 | **1.440** | **2.879** |
| Einzelübung, Entwicklung | 197 | 0 | 0 |
| Vier Fragen, feste Struktur ohne Oja | 240 | 1.437 | 2.797 |
| Vier Fragen, Entwicklung, auch gleiche Zeichen geübt | 240 | 1.440 | 2.880 |
| Vier Fragen, Entwicklung, Schreibstärke null | 240 | 1.439 | 2.854 |

In der letzten Spalte kann dasselbe Paar mehrfach vorkommen. Seine
Zeichen sind immer verschieden. Alle 20 Startwerte 16928–16947
gewinnen bei der Hauptprüfung gegen Einzelübung und übertreffen
die beiden Grenzen von 65 aus 72 sowie 116 aus 144. Der einzelne
Fehler der Hauptvariante bei wechselnden Aufgaben stammt aus Start
16943. Beim vierten Vergleich `EC?` antwortet das Netz unter beiden
Regeln mit `C.`. Danach sind alle Entscheidungen wieder richtig.
Nach nur einer neutralen Aufgabe sind **1.438** von 1.440 vollständig
richtig, nach drei und sieben jeweils alle. Ein langer bestandener
Abstand garantiert also keinen fehlerfreien kürzeren Abstand.

Dass das Training mit abgeschalteten kurzfristigen Schreibvorgängen
fast genauso gut gelingt, legt eine [Prüfung der Zellzustände](dialog-words-rule-transfer.md)
nahe. Die verschiedenen Lernläufe können verschiedene Lösungen
gefunden haben.

## Messaufwand und Wiederholung

100 Graphen mit 2.160 Updates zu je 24 Aufgaben, 259.200 Übergängen,
51.840 zusätzlichen Takten und 103.680 Zielzeichen. Die entwickelten
Netze wachsen von 54 auf 86 Zellen und von 945 auf 1.277–1.326
Kontakte. Training 1.245,56 CPU-s, Einzelmessungen und Einfrieren
4,68 CPU-s, freie Verläufe 100,51 CPU-s.

Der Prüfstand hielt anfangs die vorbereiteten Aufgaben für alle
wartenden Graphen gleichzeitig vor. Der von `wait4` gemeldete
Höchstwert von 650.908 KiB ist damit als isolierter Speicherbedarf
des neuronalen Graphen ungeeignet. Der Prüfstand übergibt jetzt nur
Start und Bedingung, erstellt Beispiele bei Bedarf und behält
höchstens drei Trainingspläne neben denen der aktiven Läufe.
Bei einer Wiederholung der Starts 16928 und 16943 mit allen fünf
Bedingungen und zwei Arbeitern meldeten Prüfstand und Kindprozesse
jeweils höchstens 70.760 KiB. Umfang und Parallelität unterscheiden
sich. Aus diesen Zahlen wird kein Einsparungsfaktor abgeleitet.
Alle zehn Prüfsummen der Modelle, alle Einzelfragen nach jeder
Epoche und die vollständigen Antwortfolgen stimmten überein.
Wiederholung 136,97 CPU-s Training, 11,74 CPU-s Messung.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_standing_rule_check.py dialog-words/standing-rule-check.json.gz --repeat dialog-words/standing-rule-memory.json.gz
~~~

[Programm](tools/dialog_word_standing_rule_check.py) · [Daten](dialog-words/standing-rule-check.json.gz)
