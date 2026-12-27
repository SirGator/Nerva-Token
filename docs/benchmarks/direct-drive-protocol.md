# Kann die bestehende Dynamik benachbarte Eingaben stärker verknüpfen?

Die ersten gekreuzten Beobachtungen deuten auf beinahe additive
Ausgänge hin. Wir variieren zunächst ausschließlich bekannte
Einstellungen des direkten neuronalen Modells. Die Funktion der
Synapsen, die Zahl der Zellen und ihre Verbindungen bleiben dieselben.
Zu keinem Zeitpunkt werden externe Eingabematrizen oder ein
zusätzlicher Ausgabekopf trainiert.

## Auswahl auf den drei Validierungsbüchern

Wir kombinieren drei Veränderungen im vollständigen Raster.

* Drei oder vier physische Schritte je Eingabe. Bei drei Schritten
  kann der neue Reiz über eine innere Zelle gerade die Ausgabe erreichen.
* Temperatur 0,02, 0,08 oder 0,16 während Training und Bewertung. Für
  denselben Logitabstand benötigt die höhere Temperatur eine größere
  Differenz der neuronalen Aktivität.
* Anfangsgewicht vom Eingabeneuron zur inneren Zelle einfach oder
  vierfach. Stärkere Eingangsimpulse könnten die nichtlineare Dynamik
  stärker anregen. Das Framework bestimmt dabei auch die Obergrenze
  der eingehenden Gewichte aus dem Startgraphen. Wir messen diese
  Grenze für jede Einstellung. Beide Effekte können gemeinsam auftreten.

Der bisherige Vergleichsgraph verwendet vier Schritte, 0,02 und
einfaches Gewicht. Start 14821 ist für alle zwölf Läufe identisch.
Wir verwenden 526 Zellen, 32.000 Synapsen, das Profil loop, 135 feste
Ports je Richtung, lernbare Zellbiaswerte und einen gemeinsamen
trainierbaren Zustandsfaktor. Jeder Lauf erhält die 16.384 verschiedenen
Buchblöcke der [Bücherstudie](direct-library.md) genau einmal in ihrer
gemischten Reihenfolge. Die 4.096 Updates umfassen je vier Blöcke.
Das ergibt pro Graph 360.448 Ziele. Die Lernraten betragen 0,008,
0,004 und 0,0016. Die Wechsel erfolgen nach 1.024 und 2.048 Updates.
Graph und Lernregeln entsprechen dem festen Kontrollarm ohne
Strukturänderungen. Die Rechenarbeit unterscheidet sich um die Zahl
der internen Schritte.

Wir sortieren nach dem letzten mittleren Verlust auf pg12, pg45 und
pg36, dann nach mehr Treffern und weniger Schritten. Bei Gleichstand
entscheiden die kleinere Temperatur und danach der kleinere
Eingangsfaktor. Wir prüfen die beste Alternative und die Referenz
zusätzlich beim [Kreuzen der Kontexte](direct-interaction-protocol.md).
Ein Rückgang des Verlusts und ein größerer Beitrag der Wechselwirkung
sind getrennte Kriterien. Auch ein Erfolg auf der Validierung reicht
noch nicht für eine Aussage über neue Bücher aus.

## Wiederholung

Bei mindestens 0,02 Nats geringerem Validierungsverlust wiederholen wir
beide Modelle mit 14822, 14823 und 14824, vor dem Öffnen weiterer
Testbücher. Alle drei müssen besser als ihre jeweilige Referenz
abschneiden und die mittlere Verbesserung muss wieder mindestens
0,02 Nats betragen. Der gesonderte Vergleich der Rechengeräte bleibt
von der Qualitätsmessung getrennt.
