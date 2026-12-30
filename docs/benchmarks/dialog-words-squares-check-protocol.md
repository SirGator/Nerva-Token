# Unabhängige Prüfung zweier Lernfolgen für deutsche Namensfragen

Leitfrage ist, ob das Üben aller vier Kombinationen von Frage und
Definition auch bereits erlernte Unterscheidungen erhält. Die drei
Entwicklungsstarts 16530–16532 dienten zur Auswahl. Dort bestanden
mit der verschachtelten Wiederholung 50 von 144 Namen, mit gleichen
Übungen in zwei Blöcken 12 und mit durchgehend zufälliger Reihenfolge
keiner. Diese drei Starts zählen nicht zur Prüfung.

20 neue Starts 16828–16847 mit je 72 Trainingsnamen, 48 neuen Namen
und zwei Tieren. Pro Start bleiben Ein- und Ausgabeneuronen, Startgraph,
Aufgaben, alle 3.816 Batches zu je 24 Aufgaben und ihre Kosten gleich.
Die [Vorschrift für die Batches](tools/dialog_word_squares.py)
aus `8518b71` bestimmt die Folgen. A übt einzelne Veränderungen,
B die beiden Reihenfolgen nach gleicher Anfangssilbe.

* `late` übt erst 1.908 A und dann 1.908 B.
* `stagger` übt 1.272 A, 1.272 B und dann 636-mal A gefolgt von B.
* `shuffle` mischt alle Batches. Diese Kontrolle wird separat berichtet.

## Vor der Auswertung

Bewertet wird die freie Ausgabe inklusive Punkt am Ende der vierten
Epoche. Geprüft wird pro Definitionsname die richtige Antwort auf die
passende und alle 47 anderen Fragen für jedes der beiden Tiere.
Zusätzlich muss die Frage ohne Definition mit `?.` beantwortet werden.
Damit verlangt ein ganzer Name 97 richtige Antworten.
**Primär** mindestens 96 zusätzliche ganze Namen von 960 für
`stagger` gegenüber `late` und mehr ganze Namen in mindestens 12
der 20 gepaarten Starts. **Zuverlässigkeit** mindestens 24 ganze
Namen pro Start in wenigstens 16 Starts.

**Ergänzend** mindestens 192 zusätzliche Gruppen von 1.920 mit
Vorteil in mindestens 12 Starts gegenüber `late`. Eine Gruppe hält
Frage und Tier fest und variiert die Definition zwischen passend,
vertauscht und je einer ersetzten Silbe an jeder der drei Positionen.
Alle fünf Antworten müssen stimmen. Die früheren
[Kriterien zum reinen Tausch](dialog-words-suffix-protocol.md)
werden nicht nachträglich geändert.

Es gibt keine Wahl einer besseren Zwischenepoche und keine Gewichtung
der Starts nach Einzelfragen. Alle Zeitpunkte sind für die Diagnose
sichtbar. Die Ergebnisse beziehen sich auf dieselbe künstliche
Sprachwelt. Eine Robustheit gegenüber neuen Formulierungen oder einer
veränderten Eingabedauer wäre gesondert zu prüfen.
