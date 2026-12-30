# Lernen mit unterschiedlichen Startzeiten

Ein fester stiller Takt vor dem Satz verschiebt die erfolgreiche
Verarbeitung. Bei `one-late` stimmen mit diesem Takt **175 von 288**
Antwortpaaren und ohne ihn **0 von 288**. Alle 175 bleiben korrekt,
wenn wir den stillen Takt stattdessen direkt hinter „Ein“, hinter
das Leerzeichen oder hinter die erste Silbe setzen. Liegt er zwischen
den letzten beiden Silben, stimmen noch 32 Paare. Nach dem Namen gelingt
kein Paar.

Dieser Zeitvergleich hält in den fünf Varianten mit einer Pause die
Anzahl der Reize, Gesamtdauer und Länge der Frage konstant. Das erste
Token der Antwort muss auf die passende Definition korrekt reagieren
und bei Vertauschung der Endsilben in der Definition `?` werden.
Die Wechselwirkung mit dem Zeitpunkt eines Reizes bleibt trotz
unveränderter Antwortzeit bestehen.

## Was haben die Graphen geübt?

Alle 36 Netze der drei Entwicklungsstarts 16530 bis 16532 lernen an
denselben 91 584 Beispielen wie
[`finish`](dialog-words-suffix.md). Zu Beginn betonen die Lektionen
einzelne Silbenänderungen, später den Tausch der Endsilben. Das Training
ordnet jeder Gruppe aus 24 Fragen eine gemeinsame Startverzögerung zu.
Die Werte einer Liste erscheinen in jedem Durchgang durch die Liste
einmal, jeweils in neu gemischter Reihenfolge. `late` beginnt damit
bei Update 1 909, `all` bei Update 1.

Einheit sind vollständig richtige Paare unter den 288 neuen Fragen
mit jeweiligem Gegenbeispiel. „Alle geübten“ verlangt dasselbe Paar
unter jeder im zweiten Abschnitt geübten Startverzögerung. „Zusätzlich 0“
verlangt es zusätzlich ohne Startverzögerung, auch bei einer festen
Verzögerung. Die erste Hälfte von `late` hat bereits Verzögerung null.

| Training | Liste | Test 0 | Test 1 | Test 2 | Test 3 | Alle geübten | Zusätzlich 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one-late | 1 | 0 | 175 | 3 | 0 | 175 | 0 |
| edge-late | 0, 2 | 0 | 0 | 88 | 0 | 0 | 0 |
| range-late | 0, 1, 2 | 19 | 0 | 2 | 0 | 0 | 0 |
| rare-late | 0, 0, 3 | 96 | 0 | 0 | 0 | 0 | 0 |
| three-late | 3 | 13 | 7 | 2 | 16 | 16 | 0 |
| wide-late | 0, 1, 2, 3, 4, 8 | 13 | 0 | 0 | 0 | 0 | 0 |
| one-all | 1 | 0 | 141 | 1 | 0 | 141 | 0 |
| edge-all | 0, 2 | 0 | 0 | 0 | 6 | 0 | 0 |
| range-all | 0, 1, 2 | 1 | 0 | 0 | 2 | 0 | 0 |
| rare-all | 0, 0, 3 | 1 | 0 | 0 | 0 | 0 | 0 |
| three-all | 3 | 4 | 0 | 9 | 30 | 30 | 0 |
| wide-all | 0, 1, 2, 3, 4, 8 | 1 | 0 | 1 | 0 | 0 | 0 |

Die 175 Erfolge von `one-late` verteilen sich auf 79, 96 und 0 pro
Start. Alle 96 Erfolge von `rare-late` bei normalem Beginn stammen
aus Start 16531. Bei den tatsächlich variablen Listen gelingt kein
Paar für alle geübten Startverzögerungen. Die frühere Referenz ohne
Startverzögerung erreichte 145 Paare bei normalem Beginn. Kein Graph
dieses Versuchs beherrscht ein Paar über alle sieben Bedingungen der
[Zeitprüfung](dialog-words-rhythm.md) mit Pausen in Definition oder Frage.

## Zellen und Aufwand

Von 216 untersuchten Eingabezellen antworten 106 nach dem früheren Puls
stärker als nach dem späteren. Zwischen den Startzeiten 0 und 1 ändert
sich bei keiner das Vorzeichen dieser Differenz. Nach 32 und 64 stillen
Takten ist die spätere Antwort bei allen stärker. Die
[Zerlegung der Einzelpulse](dialog-words-onset.md) allein erklärt den
scharfen Wechsel von 0 auf 175 Paaren also nicht.

Je Graph 2 514 744 Übergänge und 183 168 zusätzliche Takte vor der
jeweils ersten Antwort. Innerhalb der ersten vier Listen sind die
Startkosten gleich. 45 792 weitere Takte bei `late` und 91 584 bei `all`.
Für die letzten beiden Listen jeweils das Dreifache. Alle 36 Graphen
verwenden dieselben Texte, Lernfolgen, Ports und Kennungen der
Vokabularbeispiele je Start. Bei `late` entsprechen die ersten beiden
Modelle samt Antworten exakt der Referenz.

Ein unterbrochener Prozess hatte 24 vollständige und vier angefangene
Läufe hinterlassen. Die vollständigen wurden weiterverwendet, die vier
angefangenen mit identischen Einstellungen neu gerechnet. Alle 36
gesicherten Zwischenzeilen aus diesen vier Läufen stimmen bis auf die
Zeiten mit den Wiederholungen überein. Für die vollständigen Trainingsläufe
fielen 8 015,63 CPU-s an, für Einfrieren und Antwortprüfung 732,48 CPU-s,
für die Portprüfung 1,00 CPU-s. Die drei Zusatzmessungen kosteten
53,82, 120,90 und 2,32 CPU-s. Maximaler RSS pro Prozess 243 208 KiB.

~~~sh
cd docs/benchmarks
t=tools/dialog_word
d=dialog-words
python3 -B "${t}_initial_time.py" "$d/warmup.json.gz" --prior "$d/suffix.json.gz" --onset "$d/warmup-onset.json.gz"
python3 -B "${t}_acquisition.py" "$d/warmup.json.gz" --details
python3 -B "${t}_rhythm.py" "$d/warmup.json.gz" "$d/warmup-rhythm.json.gz"
python3 -B "${t}_onset.py" "$d/warmup.json.gz" "$d/warmup-onset.json.gz" --rhythm "$d/warmup-rhythm.json.gz"
python3 -B "${t}_baseline.py" "$d/warmup.json.gz" "$d/warmup-baseline.json.gz"
~~~

Frisches Training mit `--train FREIER_ORDNER --binary NEURAL_DIALOG`
und neuem Archivnamen. Die drei Zusatzmessungen entstehen jeweils mit
`--root FREIER_ORDNER --binary NEURAL_DIALOG` und eigenem Ziel.
