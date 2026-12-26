# H94 · Zahl der variablen Hinweise und Verzögerung

Vor der Auswertung legen wir 13201–13210 als Graphseeds fest. Fast aus H85
verwendet 256 Neuronen, vier Schichten, Grad 16, vier Ticks je Token sowie
einen Ridge-Kopf über das ganze Vokabular. Der Graph bleibt während der
gesamten Messung fest. Die synaptische Kurzzeitspur beginnt pro Fall leer.

| Platz | Standardwert → Antwort | Variante 1 → Antwort | Variante 2 → Antwort |
|---|---|---|---|
| 1 | Frosch → quakt | Hund → bellt | Hahn → kräht |
| 2 | Draußen → ist | Winter → schneit | Sommer → donnert |
| 3 | Kind → lacht | Licht → flackert | Tor → knarrt |
| 4 | Bach → rauscht | Ast → knackt | Rad → rollt |

Die vier Hinweise belegen mit je einem Punkt acht Tokens. Es folgen 16,
64 oder 128 Zwischentokens und „Jetzt“. Jede freie Fortsetzung umfasst
vier Antworten mit je einem Punkt dazwischen. Die zuvor generierte Ausgabe
fließt als nächste Eingabe zurück. Das Vokabular bleibt unbeschränkt.
Für jeden Platz sind Abstand bis zur jeweils richtigen Antwort und Ausgabelänge
bei einer gegebenen Verzögerung gleich. Die Platznummer fehlt im Eingabestrom.

Als Last zählen wir ein bis vier Plätze mit Variante 1 oder 2. Die restlichen
Plätze erhalten ihren Standardwert und verlangen ebenfalls eine korrekte
Antwort. Die Last zählt damit binäre Entscheidungen bei festgelegter
Platzmenge. Die Wahl der Platzmenge trägt selbst Information. Die nominelle
Last in diesem Test misst keine absolute Kapazität in Bits.

Der Hauptversuch Full enthält für Last 1, 2, 3 und 4 alle 8, 24, 32 und
16 möglichen Kombinationen. Jedes Beispiel hat je nach Last das Gewicht
12, 4, 3 oder 6. Jede Last erhält dadurch gleiches Gesamtgewicht. Ein
gemeinsamer Kopf wird auf den richtigen Fortsetzungen für alle Längen
und Lasten trainiert. Ein zweiter Kopf Transfer lässt bei Last 4 die
vier Fälle 1111, 1122, 2211, 2222 vollständig aus und gewichtet die
verbleibenden zwölf mit 8. Transfer wird ausschließlich an den vier
ausgelassenen Fällen gegen dieselben Full-Fälle verglichen.

Je sechs Trainings- und Testtexte sind schon anhand ihrer ersten 16 Tokens
eindeutig. Jeder 16er-Block enthält viermal „Zweig wippt“ und viermal
„Schild wackelt“ in permutierter Reihenfolge. Die Längen sind verschachtelte
Präfixe desselben Textes. Alle Zustände entstehen kausal im Fast-Strom.

Primär messen wir je Kombination von Last und Verzögerung die Trefferquote
der **variablen Antworten**. Zusätzlich zählen wir exakt richtige sieben
Tokens und paarweise korrekt beantwortete Varianten desselben Platzes,
wenn nur dieser eine Hinweis wechselt. Der Hauptvergleich ist Last 4 minus
1 je Verzögerung und 128 minus 16 Zwischentokens je Last. Wir berichten
über die zehn Seeds deskriptiv. Ein Rückgang der exakten Folgen allein
kann bereits aus der höheren Zahl variabler Antworten entstehen. Auch
die Treffer je Platz unterliegen der Fehlerrückführung bei der Generierung.

## Explorative Positionskontrolle nach dem Hauptlauf

Alle Fehler bei vier variablen Hinweisen in Full betrafen das Tier am
ersten Ausgabeplatz. Deshalb rotieren wir die **Antworten** um zwei Plätze
auf die Reihenfolge 3, 4, 1, 2. Der Eingabestrom bis „Jetzt“ bleibt gleich.
Das Tier steht jetzt am dritten Ausgabeplatz. Wir trainieren beide Köpfe
mit der geänderten Antwortfolge erneut und wiederholen alle Testfälle.
Graphen, Gewichte der Beispiele und Geschichten bleiben unverändert. Wir
vergleichen Fehler nach Ausgabeposition und Antwortfeld. Die Rotation ändert
zugleich die Zeit bis zur betreffenden Antwort und die vorausgehenden
generierten Wörter. Wir zählen zusätzlich, wie oft variable Felder mit
der jeweiligen Standardantwort verwechselt werden.
