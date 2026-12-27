# Kann dieselbe Zuordnung kurze und längere Szenen überstehen?

Das [Training mit Ortsblöcken](direct-binding-blocks.md) ist an eine
kurze Satzform gebunden. Wir testen jetzt zwei zeitliche Abstände mit
einer unveränderten direkten Architektur und identischen Häufigkeiten.
Dazu verwenden wir kurze Geschichten und dieselben Geschichten mit
„Auf dem Weg raschelt Laub.“ vor der Frage. Der gleiche Graph muss
mit beiden Formen zurechtkommen.

## Budget und Reihenfolgen

Für jede Länge gibt es 336 verschiedene Trainingsszenen. Jedes Beispiel
wird in jedem Lauf 216-mal gezeigt. Auf 12.096 Updates zu zwölf Beispielen
entfallen insgesamt 4.064.256 Ziele. Die beiden Verben behalten das achtfache
Gewicht. Die 1.000 Zellen, 16.000 Synapsen, 109 Eingänge und Ausgänge,
drei physische Schritte, lokale Spurendynamik, Start 14701,
Phasenübergänge und Lernraten entsprechen der Ortsstudie.

Jedes Viertel umfasst 108 Durchgänge. S steht für kurze Beispiele,
L für die längere Form und M für abwechselnd kurze und lange Durchgänge.
M beginnt im ersten und dritten Viertel kurz, im zweiten und vierten
lang. Die folgende Auswahl ist auf der Validierung des ersten Starts
explorativ und unabhängig vom Ergebnis der zwei neuen Wiederholungen
der Ortsstudie.

| Arm | Ortsfolge in der Entwicklung | Entwicklung | Stabilisierung | Fine-Tuning |
|---|---|---|---|---|
| mixed | Durchgehend gemischt | MM | M | M |
| interleaved | gate27 | MM | M | M |
| short-first | gate27 | SS | L | L |
| long-first | gate27 | LL | S | S |
| short-then-mix | gate27 | SL | M | M |
| long-then-mix | gate27 | LS | M | M |

gate27 zeigt in der Entwicklung jeweils 27 Durchgänge am Stück die
gleiche Reihenfolge der beiden beschriebenen Orte, beginnend am Tor.
Der vorherige Zufallsstrom und die Reihenfolge der beiden Zielverben
bleiben für alle Bedingungen gleich. Die beiden eingestreuten M-Viertel
der Entwicklung beginnen unterschiedlich, damit jede Ortsreihenfolge
bei der ungeraden Blocklänge genau gleich oft auf beide Längen trifft.
Wir zählen die tatsächlichen Präsentationen jeder Zeile und brechen
bei Abweichungen ab. Eine Änderung der Satzlänge verschiebt auch den
Zeitpunkt der Zielverben.

## Auswertung

Nach jedem Viertel messen wir beide Längen auf bekannten Tierpaaren.
Nach dem Training kommen je 96 Validierungsszenen mit zurückgehaltenen
Tierpaaren hinzu. Zusätzlich prüfen wir den nicht gelernten Zwischensatz
„Über dem Tal liegt Nebel.“ und schalten auf beiden bekannten Satzformen
probeweise neue synaptische Schreibvorgänge aus. Es gibt keine
Nachoptimierung. Die zusätzliche Satzform verändert auch den Wortschatz
und geht nicht in die Auswahl ein.

Wir maximieren das Minimum der beiden Zahlen vollständig gelöster
Fragepaare auf der Validierung. Bei Gleichstand entscheiden die Summe
beider Werte, dann der geringere mittlere Verbverlust, schließlich
die Tabellenreihenfolge. Mindestens 34 von 48 pro Länge qualifizieren
für eine Wiederholung mit zwei weiteren Graphen. Unabhängige Tests
setzen voraus, dass alle drei Starts die Grenze bei beiden Längen
erreichen. Bei der Beurteilung einer Verbesserung gegenüber mixed
verlangen wir zudem auf jedem Start ein höheres Minimum und im Mittel
mindestens fünf zusätzliche vollständig richtige Paare im Minimum.
