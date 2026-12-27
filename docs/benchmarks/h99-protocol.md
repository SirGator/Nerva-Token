# H99 · Graphintegrierte Token-Ausgabe

Der Sprachkopf aus [H98](h98.md) reagiert empfindlich auf die
Veränderung seiner Eingänge. H99 prüft, wie sich die direkte
Ausgabe aus rekurrenten Zellen und eine verteilte Kodierung
auf gemeinsame Sprachoptimierung und Kontextentscheidungen
auswirken.

## Gleiche Fast-Dynamik

Wir starten alle Varianten eines Seeds mit demselben Fast-Graphen,
denselben Einbettungen und derselben Kalibrierung. Die Fast-Spuren
und vier Ticks je Eingabetoken entsprechen H97 und H98.
Alle Varianten trainieren auf 22 Zielpositionen über 135 Tokens
mit der ungewichteten Kreuzentropie. Die Modelle sehen in jedem
Viererbatch dieselben Geschichten. Wir übernehmen Schreibregeln,
Trainingsreihenfolge und Lernraten aus H98 Random.

| Arm | Beobachtete Zellen bei N=1.000 | Token-Scores | Rückkopplung der ausgewählten Zellen |
|---|---:|---|---|
| A | 250 | Bisheriger trainierbarer Kopf | Aktiv |
| A32 | 32 | Trainierbarer Kopf | Aktiv |
| B | 135 | Ein Score je Ausgabezelle | Aktiv |
| B0 | 135 | Wie B | Ausgabe → restliches Netz auf null |
| C | 32 | Feste verteilte Kodierung | Aktiv |
| C0 | 32 | Wie C | Ausgabe → restliches Netz auf null |

A nimmt die gesamte Ausleseschicht. Die anderen Varianten wählen
gleichmäßig verteilte Zellen aus dieser Schicht. B verwendet
die Identitätsmatrix auf den normalisierten Zellwerten. C
vergleicht das Ausgabemuster mit festen, verschiedenen und
ausgeglichenen Vorzeichenvektoren der Breite 32. Der Decoder
rechnet Skalarprodukte. B und C halten die Decodergewichte
samt Bias im gemeinsamen Training fest. Die Gradienten
erreichen weiterhin Einbettungen, Kanten und Zellparameter.
Die Ausgabezellen sind Teil des Graphen. Auch die Merkmalszellen
von A sind schon rekurrent. Die extern berechneten Scores
gehen in keinem Arm als separates Feedbacksignal ein.

B0 und C0 setzen die Kanten aus den gewählten Ausgabezellen
zu Zellen außerhalb der Ausgabegruppe auf null und frieren
deren Gewichte ein. Wir behalten dabei die Kanten und ihre
Positionen im Graphen. Alle Verbindungen innerhalb der
Ausgabegruppe bleiben bestehen. Die Auswertung wiederholt
denselben Eingriff zusätzlich nach dem Training an Kopien
von B und C. Damit messen wir die Folgen des Eingriffs ohne
erneutes Lernen und die Lernleistung bei dauerhaftem Eingriff.
Die vorhandene Hemmung wirkt weiterhin über den ursprünglichen
Graphen. Weitere Hemmungs- und Lernregeln sind eigene Versuche.

| Größe | Seeds | Arme | Updates | Ziele je Lauf |
|---:|---|---|---:|---:|
| 1.000 | 13501–13503 | A, A32, B, B0, C, C0 | 1.024 | 90.112 |
| 10.000 | 13501 | A, B, C | 256 | 22.528 |

Die drei 10.000er-Läufe sind eine explorative Größenprobe.
Wir berichten aktive und trainierbare Kanten, Decoderbreite,
trainierbare Werte, Walltime und Prozessspitze getrennt.
Die Kernberechnungen durchlaufen pro Ziel die gleiche Zahl
an Zellen, Kanten und Ticks. Die Decoderkosten unterscheiden
sich. B und C haben bei gleicher Rückkopplungsbedingung
gleich viele trainierbare Werte. A32 und C messen den
Unterschied zwischen trainierbarer und fester Projektion
bei denselben 32 Auslesezellen.

## Metriken und Kriterien

Wir verwenden die 256 H94-Trainingsgeschichten und je 64
Validierungs- und Testgeschichten aus H97 und H98.
Ausgewertet werden Gesamt-NLL, NLL am Tierverb, richtige
Verben und vollständige Paare bei vorgegebenem Präfix.
Ein Paar benötigt zwei korrekte Top-1-Entscheidungen über
das ganze Vokabular. Zusätzlich erzeugt jedes Modell am
festgelegten Endpunkt die Fortsetzung ab dem Tier frei.
Wir zählen richtige Verben an der erwarteten Position,
vollständig richtige Verbpaare und Folgen mit erstem
Endtoken an der Sollposition.

Als praktischen Fortschritt werten wir für B oder C nach
1.024 Updates mindestens vier zusätzliche vollständige
Testpaare je Seed gegenüber A und eine um höchstens 0,03
Nats je Ziel höhere Gesamt-NLL. Als Vorteil der Rückkopplung
im selben Modell werten wir je Seed mindestens drei
vollständige Testpaare mehr als nach Abschalten der
Rückkopplung. Der Vergleich zu B0 oder C0 prüft zusätzlich
die Empfindlichkeit gegenüber dem Eingriff bei regulärem
Training. Bei null gelösten Testpaaren bleibt die
Gesamt-NLL als unabhängige Messgröße erhalten.
