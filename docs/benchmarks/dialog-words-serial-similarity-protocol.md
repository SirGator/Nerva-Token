# Hilft der Vergleich fast gleicher Wörter am Anfang?

Eine [Studie zum kindlichen Verberwerb](https://pubmed.ncbi.nlm.nih.gov/36410279/)
untersucht, wie die Ähnlichkeit mehrerer zeitlich getrennter Ereignisse
den Transfer beeinflusst. Das motiviert hier eine begrenzte Frage
zur Reihenfolge. Der vorliegende Versuch verwendet eine künstliche
Zeichenauswahl und erlaubt keine Aussagen über ihre biologische Umsetzung.

## Gleiche Lernpakete

Wir verwenden die vier Startwerte 17035 bis 17038 und den
[Zeitplan mit Rückkopplung](dialog-words-serial-tempo.md). Die
erste Lernphase von 1.180 Updates enthält vier Präsentationen aller
1.770 Übungspaare mit jeweils zwei Reihenfolgen und zwei Ziffern.
Je sechs Paare bilden ein Paket mit 24 Fragen.

Wir zählen, wie viele Buchstaben der zwei Wörter an gleicher Stelle
stehen. Bei `ABC` und `ABD` sind es zwei. Je Durchgang gibt es
90 Paare mit zwei Übereinstimmungen, 630 mit einer und 1.050
ohne Übereinstimmung. Die drei Klassen werden pro Durchgang intern
neu gemischt und dann getrennt in sechs Paare pro Paket gruppiert.
Bei allen neuen Plänen sind sowohl die Pakete als auch die
Reihenfolge der Fragen innerhalb jedes Pakets identisch.

* `similar` beginnt mit allen 60 Paketen mit zwei Übereinstimmungen,
  danach kommen 420 mit einer und 700 ohne.
* `different` zeigt dieselben drei Blöcke in umgekehrter Reihenfolge.
  Innerhalb der Blöcke bleibt die Reihenfolge unverändert.
* `shuffled` mischt alle 1.180 Pakete.

Ab der Stabilisierung folgen dieselben 3.540 Pakete wie beim
bisherigen `feedback`-Versuch. Der bisherige Versuch hat schon in
der Entwicklung gemischte Schwierigkeitsgrade *innerhalb* der
Pakete. Er wird zusätzlich ausgewiesen. Am Ende stimmen bei allen
vier Plänen Fragen, Häufigkeiten, Netzgröße, Updatezahl, Zeit,
Zielzahl und Lernregeln überein. Alle Antworten sind frei.

## Vorab festgelegter Maßstab

Wir verlangen für `similar` bei 4.720 Updates mindestens 708
zusätzliche vollständig gelöste neue Vierergruppen und einen
Gewinn bei drei der vier Starts sowohl gegenüber `shuffled` als
auch gegenüber `different`. Die Zahl der gelösten bekannten Gruppen
darf jeweils um höchstens 354 sinken. Zudem prüfen wir die
[gemeinsame Grenze](dialog-words-serial-selection-protocol.md)
von 3.540 neuen, 5.664 bekannten und je 708 neuen Gruppen bei drei
Starts. Bei jeder Ähnlichkeitsklasse werden die gelösten neuen
Gruppen einzeln berichtet. Die vier bekannten Starts dienen der
Erkundung und die letzte Messung entscheidet.
