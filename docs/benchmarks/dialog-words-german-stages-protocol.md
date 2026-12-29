# Die Zuordnung erhalten und die Antwort ausbauen

Eine [einfache Antwort](dialog-words-german-output.md) gelingt
häufiger als das ausgeschriebene Verb. Ein Vorbild für die
nächste Frage ist der schrittweise Aufbau feiner Unterscheidungen
in [Hörversuchen bei Menschen und Ratten](https://pmc.ncbi.nlm.nih.gov/articles/PMC2664539/).
Dort wurden akustische Reize verändert. Hier geben wir zunächst nur
für einen kurzen Anfang der richtigen Antwort ein Lernsignal.
Die Übertragbarkeit der Idee ist offen.

## Explorative Versuchsreihe

Wir übernehmen die 117.504 Fragen, beide Zeitpläne und die Starts
16530–16532 aus dem [deutschen Satzversuch](dialog-words-german.md).
Jede Prüfung erwartet immer ein frei erzeugtes Verb mit Punkt.
Alle Kopien eines Graphen bekommen zunächst dieselben 2.448
Trainingsupdates für den ersten Buchstaben. Ab dem Wechsel zum
Fine-Tuning üben sie auch Fälle mit übereinstimmenden Tierarten.

Die Tabelle gibt die Länge der geübten Verbpräfixe an. Jede Ziffer
steht für 612 Updates, jeder vollständige Block für 1.224 Updates.
„Wechsel“ wechselt nach jedem Update. Die Reihenfolge der Batches
innerhalb jeder der beiden Längen bleibt dabei erhalten.

| Verfahren | Erste Hälfte | Zweite Hälfte |
|---|---|---|
| Später Übergang | 1111 | 1166 |
| Stufen | 1111 | 1346 |
| Wechsel | 1111 | Einmal 1 und einmal 6, 1.224 Wiederholungen |
| Zufällige Folge | 1111 | Batches von 1166 gemischt |
| Früh mit Rückkehr | 1111 | 6611 |
| Verteilt | 1111 | 1616 |

Alle sechs Verfahren verwenden 264.384 überwachte Übergänge und
insgesamt 5.199.552 Übergänge. Fünf variieren nur die Reihenfolge
derselben Batches. Die Stufen ändern auch die Präfixlängen. Das Netz
erhält bei der freien Generierung weder die richtige Wahl noch einen
Teil des Verbs. Im Verlauf messen wir sowohl die vollständigen Gruppen
von acht Antworten als auch den richtigen ersten Buchstaben in allen
acht. Wir prüfen die Gleichheit der eingefrorenen Graphen bis zur
Verzweigung.

[Versuchscode](tools/dialog_word_german_stages.py) ·
[Tests](tools/test_dialog_word_german_stages.py)
