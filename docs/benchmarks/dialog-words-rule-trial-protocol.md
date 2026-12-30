# Deutschsprachige Regeln im laufenden Netz prüfen

Im [ersten Versuch](dialog-words-rule-german.md) gelingen einzelne
deutsche Anweisungen. Eine über mehrere Runden wirksame Anweisung
bleibt eine Hürde. In der anschließenden Entwicklung an 16530, 16531
und 16532 löste ein Netz am ersten Start bereits alle Prüfungen. Die
Auswahl des Hauptverfahrens stützt sich auf dieses frühe Ergebnis.
Die übrigen Entwicklungsläufe gehen in keine der folgenden Wertungen ein.

## Vor dem Training der 20 neuen Starts

Wir verwenden 16968 bis 16987 einschließlich. Je Start gibt es
vier unabhängig trainierte Graphen mit denselben Anfangskontakten
und derselben Aufteilung der Buchstaben. Der Hauptlauf ist `fast-mixed`.
Zwei Takte pro Token, ein weiterer Takt vor der Antwort, vier
Rückverbindungen pro Eingang, initialer Gedächtnisfaktor 0,3 und
`--cell-gate -4 8 -0.5`. Entwicklung, Stabilisierung und Feinabstimmung
nutzen ein Viertel, ein Viertel und die Hälfte der Updates. Die
Gewichte bleiben während der Auswertung fest, die kurzfristige
Dynamik läuft weiter.

Jedes Update enthält 24 Aufträge. Pro Durchgang enthalten 1.080 Updates
jeweils unabhängige Fragen mit vollständiger Anweisung. Je 360 Updates
umfassen Gespräche von zwei, vier und zwölf Fragen. Jede Frage beginnt
mit einer Anweisung oder unterliegt der jeweils letzten. Bei einer
neuen Anweisung können sich Verb und Rang ändern. Die Übungspläne sind
in [rule_lessons](tools/dialog_word_rule_lessons.py) und
[rule_rehearsal](tools/dialog_word_rule_rehearsal.py) festgelegt.

| Lauf | Lernfolge |
|---|---|
| `fast-mixed` | Zwei verschieden gemischte Durchgänge |
| `fast-stages` | Dieselben 4.320 Batches stabil nach Gesprächslänge sortiert |
| `fast-once` | Nur der erste Durchgang, proportional kürzere Lernphasen |
| `back4-mixed` | Identisch gemischt, interner Gedächtnisfaktor 0,65 und rekurrenter Gate-Koeffizient −1 |

Alle vier nutzen den gewöhnlichen Verlust für die beiden Antworttokens.
Die zusätzliche paarweise Bewertung kommt in dieser Prüfung nicht vor.

## Unabhängige Messung

Pro Start werden zwölf gerichtete Buchstabenpaare von Anfang an in
beiden Richtungen vom Training ausgeschlossen. Es gibt je vier feste
deutsche Anweisungen. Die Aufgabe erfordert, entweder den ersten
oder zweiten Buchstaben auszugeben oder ihn wegzulassen und den
verbleibenden auszugeben. Alle bekannten und neuen Paare bestehen
aus bekannten Buchstaben. Die Anweisungsformulierungen sind eingeübt.

Eine Gruppe kombiniert ein zurückgehaltenes Paar mit einem von sechs
Anfängen der neutralen Vorgeschichte. Drei Fragen mit gleichen
Buchstaben führen zur zweiten Anweisung. Danach folgen null, drei
oder 15 weitere neutrale Fragen vor der entscheidenden Frage.
Dieselben 72 Gruppen müssen über alle drei Abstände und sämtliche
16 Kombinationen aus erster und zweiter Anweisung gelingen. Jeder
Fehler in den 48 Verläufen, auch ein falscher Punkt, kostet die Gruppe.

* **Hauptziel** sind mindestens 1.080 von 1.440 Gruppen im Hauptlauf
  sowie mindestens 14 Starts mit je mindestens 54 der 72 Gruppen.
* **Fortlaufende Anwendung** erfordert mindestens 2.304 von 2.880
  Gruppen aus acht wechselnden ungeübten Paaren. Es gibt nur eine
  Anweisung zu Beginn. Alle vier Anweisungen müssen jeweils die
  gesamte Antwortfolge richtig auslösen.
* **Übungsreihenfolge** erfordert mindestens 216 zusätzliche
  vollständige Gruppen gegenüber `fast-stages` und einen strikten
  Gewinn bei mindestens 14 Starts.
* **Wiederholung** erfordert mindestens 144 zusätzliche Gruppen
  gegenüber `fast-once` und einen strikten Gewinn bei mindestens
  14 Starts. Die zusätzliche Übung verschiebt auch die Phasengrenzen.

`back4-mixed` dient der Fehlersuche. Die beiden geänderten Parameter
lassen sich in diesem Vergleich nicht getrennt beurteilen.
Zwischenstände und andere Kandidaten können ein verfehltes Ziel nicht
ersetzen. Der Versuch prüft eine kleine, regelgeleitete Teilaufgabe
mit vorgegebener Antwortlänge. Die 20 Trainingsstarts sind die
Einheiten für die Beurteilung der Streuung.
