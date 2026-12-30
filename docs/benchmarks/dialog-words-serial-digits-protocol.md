# Vier Ziffern in der richtigen Reihenfolge

In den [deutschen Textfragen](dialog-assistant-year-order.md)
reagiert das Netz auf veränderte Ziffern. Vertauschungen erreichen
selten die nächste Ausgabe. Wir reduzieren die Aufgabe auf den
nötigen Schritt davor. Kann ein kleines Netz vier beliebige Ziffern
einschließlich Wiederholungen nach einer Pause richtig ausgeben?
Hilft ein Vergleich mit dem vertauschten Beispiel mehr als ein
Vergleich mit zwei anderen Ziffern?

## Reiz und Ziel

Die zwölf Symbole `0123456789?.` haben je ein eigenes Eingangs-
und Ausgangsneuron. Auf vier Ziffern folgt ein Fragezeichen.
Anschließend gibt es acht Leertakte vor der ersten Ausgabe und
nach jedem ausgegebenen Zeichen zwei weitere Leertakte. Jede
Eingabe dauert einen Takt. Das Netz läuft ohne Unterbrechung
und ohne getrennten Zugriff auf die Ziffern bis zum Ende.
Es muss die vier Ziffern und den Punkt frei erzeugen. Es gibt
weder eine Auswahlmaske noch eine Korrektur der Ausgabe.

Wir verwenden 32 Kernzellen, 24 Kontakte je Eingang zum Kern,
dieselben Lernregeln und dieselbe feste Struktur wie im
[Zeitvergleich](dialog-words-serial-tempo.md). Die vier neuen
Startwerte sind 17111 bis 17114. Wir verwenden alle 10.000
vierstelligen Folgen einschließlich führender Nullen.
Bei Startwert `s` bleiben genau die 2.000 Folgen mit Ziffernsumme
`s` modulo fünf ungeübt. Damit liegen alle Umordnungen einer Folge
auf derselben Seite. Für jede Wahl von drei Stellen gibt es bei
der übrigen Stelle acht Trainingsziffern und zwei Prüfziffern.
Die Teilung ist eine Regel für die Datenaufbereitung und kein
Eingang des Netzes.

## Identische Übungen, unterschiedliche Partner

Wir verwenden 24 vollständige Durchgänge über die 8.000
Übungsfolgen, jeweils 250 Updates mit je 32 Fragen. Die
verglichenen Stellen wandern in der Reihenfolge 1/2, 2/3, 3/4.
Das wiederholt sich viermal, wobei jede Folge pro Stellenpaar
zweimal im selben Durchgang aus 500 Updates vorkommt.
Die ersten 1.500 Updates dienen der Entwicklung, weitere 1.500
der Stabilisierung und die letzten 3.000 der Feinabstimmung.

Ein Beispiel für ein Paket aus vier Fragen mit den ersten beiden
Stellen ist `1234`, `2134`, `6734`, `7634`. Die letzten zwei
Zeilen verschieben beide gewählten Ziffern um fünf modulo zehn.

* `plain` übt die reguläre nächste Ausgabe.
* `swap` vergleicht zusätzlich die Zeilen 0/1 und 2/3. Dabei
  wechselt normalerweise die Reihenfolge.
* `value` vergleicht zusätzlich 0/2 und 1/3. Dabei wechseln
  die beiden Ziffern.

Sind die Ziffern gleich oder um genau fünf verschieden, gibt es
nur zwei verschiedene Folgen in dieser Vierergruppe. In diesem
Fünftel der Übungen verwenden beide Vergleiche dieselbe Paarung
und beide Ziffern wechseln um fünf. Die vier Fragen enthalten
jeweils alle nötigen Wiederholungen. Bei den übrigen Gruppen
verwenden wir zwei identische Kopien des Pakets. Jeder Plan
enthält dieselben Pakete in exakt gleicher Reihenfolge. Beide
Zusatzvergleiche verwenden die gemeinsame Zielfunktion mit
Gewicht und Temperatur eins. Je Paar gehen genau zwei verschiedene
Zielstellen ein, insgesamt 192.000 Vergleiche zu den 960.000
regulären Zielen. Die Kontrolle hat dieselben regulären Ziele.

## Entscheidung vor dem Training

Der primäre Vergleich ist `swap` gegen `value` nach 6.000
Updates. Wir verlangen mindestens 800 zusätzliche vollständige
neue Folgen unter 8.000, Gewinne bei drei der vier Starts und
gegenüber `plain` höchstens 400 verlorene Treffer. Für eine
brauchbare kurze Schreibfähigkeit soll ein Plan 7.200 neue Folgen,
30.400 von 32.000 geübten und bei mindestens drei Starts jeweils
1.600 neue treffen. Wir berichten außerdem die Ausgaben auf
Wiederholungen, vollständige Gruppen aller Reihenfolgen und den
Anteil der benachbarten Vertauschungen, bei denen beide vollständigen
Folgen gelingen. Ein Erfolg wäre ein Befund über ein kurzes Alphabet
mit kontrolliertem Abstand. Die Übertragung auf die Textfragen
ist ein weiterer Versuch.
