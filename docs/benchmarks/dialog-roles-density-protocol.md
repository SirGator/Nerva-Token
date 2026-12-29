# Überträgt sich die Rollenwahl bei hoher Kontaktabdeckung?

Bei der Entwicklung haben zwei Einstellungen mit 16 Kernzellen
alle 30 unbekannten Paare in allen vier Varianten gelöst.
Wir prüfen den kostengünstigeren Fall mit zwölf Kontakten je Rezeptor.
Die vollständige Auswertung der Entwicklung erscheint separat.
Die hier beschriebenen neuen Startgraphen wurden dafür nicht verwendet.

20 neue Graphen 16490 bis einschließlich 16509, für jeden nach
[derselben Regel](dialog-roles-timing-check-protocol.md) neu benannte
Paare. Je 2.040 Updates in Vierergruppen, vier Schritte je Reiz,
anfänglicher Gedächtniskoeffizient 0,3 an allen Zellen. Die
initialen Koeffizienten des gemeinsamen Zell-Gates sind −4, 8
und −0,5. Ausgangstemperatur, Schreibregel, Rückkopplung, Lernraten,
Phasengrenzen und direkte Portzuordnung bleiben erhalten.
In der Referenz gibt es keine getrennten Eingangsgruppen. Der
Graph hat außer den Kernzellen jeweils acht Rezeptoren und Ausgänge.

| Bedingung | Kern | Kontakte je Rezeptor | Kanten anfangs | Änderung |
|---|---:|---:|---:|---|
| A | 32 | 12 | 400 | bisherige Breite |
| B | 16 | 12 | 304 | gewählte Einstellung |
| C | 32 | 24 | 792 | derselbe erreichte Anteil je Rezeptor wie B |
| D | 16 | 8 | 200 | halber Kern je Rezeptor |
| E | 42 | 8 | 304 | Kantenbudget von B, andere Breite |
| F | 16 | 12 | 304 | B mit früherem Gate-Start −1, 4, −0,5 |
| G | 16 | 12 | 304 | B ohne Zell-Gate |
| H | 16 | 12 | 304 | B ohne schnelle Schreibvorgänge |
| I | 16 | 12 | 304 | B mit struktureller Entwicklung und Oja |

Vorab festgelegtes Hauptkriterium für B ist die späte Auswahl.
Wir verlangen mindestens vier von sechs vollständige unbekannte Paare
in mindestens 16 von 20 Netzen. Ein Vorteil gegenüber A verlangt
mindestens 24 zusätzliche vollständige Paare von 120 und einen
strikten Vorteil in mindestens 14 der 20 gepaarten Starts.
Alle anderen Bedingungen und Eingriffe sind diagnostisch.

Die Initialisierung skaliert die Gewichtsgrößen auch mit der
mittleren Kantenzahl je Zelle. Kontaktgrad, tatsächliche Überdeckung
und Anfangsgewichte sind so noch keine getrennten Ursachen. Wir
messen neben den vier Entscheidungen auch beide Zahlen je
Anordnung, Einzeltreffer, erste Aufgabe, Pausen und die akuten
Zustandseingriffe. Die Tests enthalten ausschließlich sechs
bekannte Buchstaben, keine neue Symbolart und keine natürliche Sprache.
