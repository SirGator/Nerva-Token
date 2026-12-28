# Übertragen sich die lokal gebildeten Pfade auf neue Wortpaare?

Die [mittlere Zellantwort](direct-local-offset.md) ermöglichte die
Ausgabe trainierter Sätze. Jetzt wird für jedes Tier ein Modalverb
vollständig aus seinen Übungssätzen entfernt. Alle Wörter kommen im
Training vor. Die neue Wortkombination muss über die Aktivität der
Zellen wirken. Die Modellparameter bleiben bei der Auswertung fest.

## Aufgabe und Graphen

Wie zuvor acht Tiere und acht Verben. Die Modalverben sind „können“,
„sollen“, „wollen“ und „dürfen“. Für Tier i fehlt Modalverb
(i + Startwert) modulo 4. Jedes Modalverb steht also im Training bei
sechs und im Test bei zwei Tieren. 24 Übungssätze, acht neue Paare,
jeweils Tier, Modalverb, Verb und Satzpunkt. Die beiden Zuordnungen
mit Verschiebung 0 und 3 werden wieder unabhängig voneinander gelernt.
Mit der zweiten Benennung ist die gewohnte Wortbedeutung absichtlich
vertauscht. Wir prüfen die Verwendung einer invarianten Tier-Verb-Regel.
Ein explizites Wörterbuch könnte diese kleine Aufgabe ebenfalls lösen.

Alle Einstellungen werden aus der [vorigen Studie](direct-local-offset-protocol.md)
übernommen. Jetzt gibt es 21 Eingänge und 21 Ausgänge unter den
256 Zellen. Pro Empfänger höchstens 16 neue Kontakte aus 64 Kandidaten.
Alle 72 Übergänge eines Durchgangs bilden ein einziges lokales Fenster.
Nach 256 Durchgängen mit je drei physischen Schritten pro Token wird
jeder Satzanfang kalt gestartet. Ab dem gegebenen Modalverb wird die
freie Wahl an den direkten Eingang zurückgeführt. Zu jeder Ausgabe
konkurrieren alle 21 Ausgänge. Gleichstand zählt als Fehler.

## Eingriffe und Kriterien

20 neue Graphen 15651 bis 15670. Hauptmaß sind mindestens 128 der 160
unbekannten Anfänge mit Verb und Punkt korrekt in beiden Wörterbüchern
und mindestens 40 mehr als bei zufälliger Quellwahl mit gleicher
Empfänger-, Zeit- und Vorzeichenfolge. Wir messen ebenso die bekannten
Kombinationen und den mittleren Verbverlust. Die Modalverbwahl selbst
wird bei mehreren gültigen Wörtern nicht als Treffer verlangt.

Zusätzlich sperren wir die neuen E- und I-Kontakte jeweils separat,
den gelernten intrinsischen Grundstrom oder die Bildung neuer kurzer
Spuren. In einer weiteren Kontrolle vertauschen wir die Quellen aller
neuen hemmenden Kontakte mit einer zufälligen zyklischen Permutation
der inneren hemmenden Zellen. Kein Quellindex bleibt gleich. Die
Polarität, Empfänger, einzelnen Gewichtsbeträge, Anzahl und Verteilung
der Ausgangsgrade auf diese Zielmenge bleiben erhalten. Die ursprüngliche
Kandidatenliste ist für den Eingriff aufgehoben. Wir verwenden vier
Permutationen pro Graph, identisch in beiden Wörterbüchern. Für einen
spezifischen Vorteil der I-Quellwahl verlangen wir gegenüber deren
Mittel mindestens 16 zusätzliche Paare und mindestens 14 gewonnene
Graphen. Ein allgemeiner Vorteil gegenüber kompletter Sperre allein
kann eine spezifische Auswahl der hemmenden Quellen nicht belegen.
