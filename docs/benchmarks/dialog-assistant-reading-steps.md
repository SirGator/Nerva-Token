# An welcher Stelle scheitert die Antwort auf eine deutsche Textfrage?

**Auch nach einem vollständig richtigen Antwortanfang treffen die
vier Netze nur 26 bis 32 von 485 weiteren Texttokens.** Schon bei
den 256 Trainingsfragen gibt es große Schwierigkeiten. Das
[freie Lesen](dialog-assistant-transfer.md) scheitert damit an
mehreren Stellen. Eine reine Korrektur des Endsignals wäre zu wenig.

## Getrennte Prüfung jeder Entscheidung

Für jede Antwort ermitteln wir zuerst die vom Netz selbst gewählte
Ausgabe. Danach geben wir für genau einen Schritt das zugehörige
richtige Token als Reiz. Das nächste Token wählen alle 642
Ausgabeneuronen untereinander aus. Es gibt keine Kandidatenliste
und kein Zugriff auf spätere Teile der Antwort. Das Endsignal ist
ein eigenes Ziel. Die Diagnose verändert keine langfristigen
Parameter. Die Werte nach dem ersten Fehler sind bedingte
Entscheidungen und zählen nicht als frei erzeugte Treffer.

| Graph | Anfang geübt / 256 | Fortsetzung geübt / 1.799 | Ende geübt / 256 | Anfang neu / 64 | Fortsetzung neu / 485 | Ende neu / 64 |
|---|---:|---:|---:|---:|---:|---:|
| [`all`](dialog-assistant/reading-steps-all-17034.json.gz) | 49 | 200 | 126 | 14 | 27 | 20 |
| [`fixed`](dialog-assistant/reading-steps-fixed-17034.json.gz) | 37 | 236 | 8 | 9 | 32 | 7 |
| [`oja`](dialog-assistant/reading-steps-oja-17034.json.gz) | 54 | 191 | 144 | 15 | 26 | 25 |
| [`structure`](dialog-assistant/reading-steps-structure-17034.json.gz) | 40 | 222 | 92 | 12 | 32 | 13 |

In keiner der 320 Fragen je Graph gewinnt an jeder Stelle das
richtige Ausgabeneuron einschließlich des Endsignals. Bei 64
geübten und 64 neuen Fragen je Graph gleichen wir jede Entscheidung
bis einschließlich des ersten Fehlers mit der archivierten freien
Ausgabe ab. Alle stimmen überein. Alle 256 geübten und 54 der 64
neuen Antworten verwenden bei der regulären Zerlegung ausschließlich
Token, die zuvor Ziel waren. Eine andere Zerlegung ist prinzipiell
möglich.

## Eine richtige erste Ziffer ist mehrdeutig

Im Hauptgraphen `all` entfallen neun der 14 neuen richtigen Anfänge
auf Antworten, die ausschließlich aus Ziffern bestehen. Alle neun
sind vierstellige Jahreszahlen mit derselben ersten Ziffer `1`.
Eine konstante Ausgabe derselben Ziffer würde dafür ebenfalls neun
Treffer liefern. Keine der 27 weiteren Ziffern und kein Endsignal
dieser neun Folgen gelingt nach korrekter Vorgabe. Bei den übrigen
55 Fragen bleiben fünf richtige Anfänge und 27 von 458 weiteren
Inhaltstokens. Daher [ändern wir gezielt einzelne Ziffern](dialog-assistant-year-change-protocol.md).

## Eingriff nach dem Lesen der Frage

Nach der gesamten Eingabe und vor dem Antwortmarker löschen wir
entweder die synaptischen Spuren, die Zellaktivität samt lokaler
Freisetzungsdetektoren oder den gesamten Zustand. Bei `all` verändert
das isolierte Löschen der Spuren bei keiner der 64 neuen Fragen das
erste gewählte Token. Bei den 256 geübten Fragen wechselt es viermal.
Nach Entfernen der Zellaktivität wechselt es bei allen 320 Fragen.
Kein erstes Ziel gewinnt dabei. Auch nach vollständigem Zurücksetzen
gibt es null Treffer am Anfang. Die Aktivität prägt die Antwort,
auch wenn diese häufig falsch ausfällt. Aus einem Eingriff am Ende
der Eingabe folgt keine Aussage über den Beitrag der Spuren während
des Lesens.

## Nachprüfung

Die 5.120 Durchläufe der vier eingefrorenen Netze umfassen 46.784
Zielentscheidungen. Die GPU-Messungen dauerten zusammen 129,13
Sekunden bei 128,39 CPU-Sekunden. Höchster Prozessspeicher
307.856 KiB. Der GPU-Speicher wurde für diese Einzeldiagnose nicht
separat ausgewertet. Zeitweise lief ein weiteres Training auf
demselben Gerät.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_reading_steps.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~

Der [Datenschnitt](dialog-assistant-transfer-protocol.md) und die
[Netze](dialog-assistant-joint.md) bleiben unverändert. [Prüfung](tools/dialog_assistant_reading_steps.py)
und [Tests](tools/test_dialog_assistant_reading_steps.py) lesen die
archivierten Ausgabewerte ohne Auswertung des reservierten Testsatzes.
