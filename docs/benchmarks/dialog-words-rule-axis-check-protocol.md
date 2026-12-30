# Direkter Vergleich deutscher Anweisungen auf neuen Trainingsstarts

Vor dem Training. Beim [Pilotversuch](dialog-words-rule-axis.md) lieferte die Paarung von „Gib“ und „Lass“ Hinweise auf bessere Regelkorrekturen. Die abwechselnde Paarung fiel durch viele fehlerfreie Achterfolgen auf. Wir übernehmen die Pläne einschließlich ihres jeweiligen Kontrolllaufs unverändert für die 20 neuen Starts 16988 bis 17007. Diese Starts legen je einen Anfangsgraphen und eine Aufteilung der Buchstabenpaare fest.

## Aufbau

Jeder der vier Läufe erhält je Start dieselben vollständigen Dialoge in jedem der 2.160 Batches mit je 24 Fragen. Die Anordnung der vier verwandten Verläufe bestimmt die Vergleichspaare. Der Vergleich wirkt ausschließlich auf den ersten Buchstaben jeder Antwort, zusätzlich zur normalen Fehlerfunktion. Punkt und Buchstabe werden immer frei generiert. Zur Prüfung dienen dieselben Aufgabentypen und Wortlaute wie im [Piloten](dialog-words-rule-axis-protocol.md). Die vier Anweisungen werden alle geübt. Zurückgehalten werden zwölf gerichtete Buchstabenpaare einschließlich ihrer jeweiligen Umkehrung.

| Plan | Paarung | Zusätzliche Gewichtseinheiten |
|---|---|---:|
| `verb-plain` | Verb | 0 |
| `verb-contrast` | Verb | 19.440 |
| `both-plain` | Verb und Position im Wechsel | 0 |
| `both-contrast` | Verb und Position im Wechsel | 19.440 |

## Kriterien

Wir vergleichen die Endstände je Start zwischen `verb-contrast` und `verb-plain`. Alle drei Bedingungen müssen zusammen erfüllt sein.

1. Mindestens 216 zusätzliche Korrekturgruppen von 1.440 möglichen und mindestens 14 strikte Gewinne über die Starts. Eine Gruppe erfordert alle 16 Anweisungskombinationen nach jeweils null, drei und 15 neutralen Zwischenfragen.
2. Mindestens 288 zusätzliche Achtergruppen von 2.880 möglichen und mindestens 14 strikte Gewinne. Jede der vier Anweisungen muss acht aufeinanderfolgende unbekannte Buchstabenpaare korrekt steuern.
3. Insgesamt höchstens zwölf verlorene Einzelgruppen von 240 möglichen. Alle vier Anweisungen müssen einzeln funktionieren.

Die Zusatzfrage zu `both-contrast` gegenüber `both-plain` verlangt mindestens 576 zusätzliche Achtergruppen und mindestens 14 strikte Gewinne. Sie ändert das Hauptergebnis nicht. Wir berichten außerdem die Anzahl der Starts mit mindestens 54 der 72 Korrekturgruppen pro Lauf, auch bei verfehlten Zielen. Die 20 Trainingsstarts sind die Einheiten der Wiederholung.

[Training und Auswertung](tools/dialog_word_rule_axis_check.py) · [Unveränderter Übungsplan](tools/dialog_word_rule_axis.py)
