# Braucht ein Netz mit vorzeichenfester Übertragung seine hemmenden Ausgänge?

Beim [erneuten Lernen ohne hemmende Projektion](direct-local-retrain.md)
blieb die Änderung der NLL klein. Die erregenden Zellen konnten
durch negative Aktivität trotzdem negative Ströme erzeugen.
Wir untersuchen dieselben acht lokal entwickelten Graphen
16418 bis 16425 bei unterdrückter negativer Übertragung.

## Eingriff

Wir behalten die ersten 80 abgeschlossenen Fenster zur Bildung der
Ausgangskontakte unverändert bei. Die anfängliche Auswahl hat also
bipolare Zustände gesehen. Am Übergang zum gemeinsamen Lernen
starten die Gewichte dieser Kontakte wie zuvor bei null.
Ab diesem Zeitpunkt verwenden alle Quellen die vorhandene
Schwellenregel des Frameworks. Der Faktor σ = sigmoid(0,5 x)
überträgt x σ genau dann, wenn σ mindestens der nächste
FP32-Wert über 0,5 ist. Für x ≤ 0 entfällt die Übertragung.
Die Vorschrift gilt auch für Rückkopplung, Eingangsverbindungen
und interne Kontakte. Die Zellaktivität bleibt bipolar. Spuren
werden weiterhin aus den Zellzuständen geschrieben. Die
Schwelle unterscheidet keine Token- oder Zellidentität.

Vier Varianten pro Graph wie zuvor, jeweils 944 gemeinsame
Trainingsfenster, gleiche Reihenfolge, Daten und Phasen.
Vier identische Bücher für die Prüfung. Keine Auswahl nach dem
Prüfergebnis. Die bereits verwendeten Bücher und Graphen dienen
der Ursachenanalyse, nicht einer unabhängigen Bestätigung.

1. Alle lokal gebildeten Ausgangskontakte.
2. Alle lokalen I-Kontakte zu den Ausgängen entfernt.
3. I-Kontakte vor dem gemeinsamen Lernen durch E-Kontakte ersetzt.
4. Pro Empfänger gleich viele E-Kontakte entfernt wie I in Variante 2.

Ein Kontrolllauf ohne Schwelle auf 16418 muss das bisherige
unveränderte Modell reproduzieren. Wir vergleichen die Projektionen
einschließlich der Identitäten mit den archivierten Verläufen.
Bei der [Strommessung](direct-local-current.md) auf jedem vierten
Prüfblock müssen in allen vier Varianten der Betrag negativer
E-Ströme und der positiver I-Ströme null sein. In den Varianten
ohne hemmende Ausgangskontakte muss auch ihr nachträgliches Sperren
wirkungslos bleiben.

## Entscheidung

Gleiche Kriterien wie im [letzten Versuch](direct-local-retrain-protocol.md).
Ein Nachteil verlangt eine mittlere Erhöhung der NLL um mindestens
0,005 Nats pro Token, gleiche Richtung auf wenigstens sechs der acht
Graphen und drei der vier Bücher. Kompensation verlangt weniger als
0,005 Mehrverlust im Mittel und unter dieser Grenze auf wenigstens
sechs Graphen und drei Büchern sowie höchstens 0,25 Prozentpunkte
Verlust bei Top 1.

Ein **spezifischer Bedarf an der hemmenden Projektion** erfordert
einen Nachteil bei Entfernung und Ersatz gegenüber vollständiger
Projektion sowie bei Entfernung gegenüber der gleich großen
E-Entfernung. Zusätzlich muss der Nachteil der I-Entfernung gegenüber
vollständiger Projektion um mindestens 0,005 Nats mit gleicher
Richtung auf sechs Graphen und drei Büchern größer werden als
beim bisherigen bipolaren Verfahren.

Wir prüfen auch die Qualität der vollständigen Schaltung gegenüber
dem bipolaren Ausgangswert. Bei einem Mehrverlust von über 0,05
Nats werten wir veränderte Abhängigkeiten ausschließlich als
Diagnose in einem geschwächten Netz. Die lokale Entstehung der
Ausgangskontakte mit bereits aktiver Schwelle ist eine eigene Frage.
