# Lässt sich die Bindung eines Werts an einen Namen systematisch einüben?

**Vor der neuen Serie.** Drei Entwicklungsgraphen 16530 bis 16532
lösen 28 von 36 neuen Achtergruppen, wenn sie erst ausschließlich
unterschiedliche Werte und dann sämtliche Wertepaare üben. Bei
durchweg gleichverteilten Belegungen lösen sie keine vollständige
Gruppe. Dies kann sowohl an der Häufigkeit als auch am Zeitpunkt
der Konflikte liegen.

## Neuer Vergleich

20 neue Initialisierungen 16568 bis 16587. Die sechs Symbole A bis F
werden pro Start deterministisch umbenannt. Je neun ungeordnete
Paare in beiden Richtungen werden geübt, sechs andere in beiden
Richtungen geprüft. Jedes Symbol tritt an beiden Stellen mit beiden
Eigenschaften und mit drei verschiedenen Nachbarn im Training auf.
Die **Kombination** ist neu. Alle sechs Symbole werden in jeder
Bedingung als Namen eingeübt.

Im Format `A1B2?A` wechseln die beiden Werte unabhängig zwischen
1 und 2. Zu jeder Belegung werden beide Namen abgefragt. Je
gerichtetem Paar verlangen wir **acht von acht** freien Antworten
einschließlich Punkt. Der Graph sieht ausschließlich die sechs
Eingabezeichen und seine eigene erste Ausgabe. Jede Frage beginnt
mit einem frischen Zustand. Elf direkte Eingangs- und elf direkte
Ausgangszellen, 32 innere Zellen, 945 Synapsen, zwei Takte je
Zeichen und ein freier Takt vor der ersten Antwort. Die Topologie
bleibt für diesen Vergleich fest, alle Varianten lernen mit
derselben Optimierung und derselben anfänglichen Dynamik.

* **Früh** übt 1.080 Updates ausschließlich unterschiedliche Werte
  und dann 1.080 Updates alle Belegungen.
* **Gemischt** erhält dieselben 2.160 Batches in einer durch den
  Start festgelegten Permutation.
* **Spät** vertauscht die beiden Blöcke.
* **Gleichverteilt** übt 2.160 Updates alle Belegungen. Hier
  unterscheiden sich die Häufigkeiten, das Trainingsbudget bleibt
  gleich.

## Entscheidung

Primär zählt der letzte Stand nach 51.840 Beispielen. Früh soll
gegenüber Gemischt mindestens 48 von 240 zusätzlichen vollständigen
Gruppen lösen und sich bei mindestens 15 der 20 Starts verbessern.
Für die praktische Zuverlässigkeit verlangen wir separat bei
mindestens 16 Starts je acht von zwölf vollständige neue Gruppen
und mindestens 17 von 18 vollständige geübte Gruppen im selben
Graphen. Ein günstiger Richtungseffekt allein genügt dafür nicht.

Ergänzend zählen wir die vier Zwischenstände, beide abgefragten
Positionen bei unterschiedlichen Eigenschaften, gleiche Werte,
Paare mit allen 16 Antworten in beiden Reihenfolgen und den Aufwand.
Die unabhängige Einheit ist der Graphstart mit seiner Umbenennung.
Wir verwenden kein Zwischenmodell zur Auswahl. Die Prüfung umfasst
synthetische Bindung im gleichen Format. Aussagen über unbekannte
Wortbedeutungen oder längere Namen brauchen eigene Versuche.
