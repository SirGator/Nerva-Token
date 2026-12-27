# H95 · Mehr Gewicht für ein kontextabhängiges Ziel

[H94](h94.md) trainierte alle 22 Zielpositionen einer Geschichte
gleich stark. H95 verwendet denselben Korpus mit getrennten
Vorlagenkombinationen. Das Tierverb an Position 19 erhält ein anderes
Verlustgewicht. Daten, Anzahl verarbeiteter Ziele und Vorwärtspfad der
jeweils gepaarten Läufe bleiben gleich. Die [Datendichtestudie](h95-density.md)
ändert die Texte in einem eigenen Versuchsaufbau.

## Bedingungen

Wir multiplizieren die Kreuzentropie des Tierverbs mit $w$ und teilen
den Batchverlust und seine Gradienten durch die Summe der Gewichte.
Die 21 anderen Ziele wiegen je eins. Alle Positionen werden wie bisher
vorgelegt. Damit bekommt das Verb einen größeren Anteil an der
Zielfunktion, während seine Häufigkeit im Eingabestrom gleich bleibt.

| Gewicht | Anteil des Verbs an der Verlustgewichtung |
|---:|---:|
| 1 | 4,55 % |
| 8 | 27,59 % |
| 32 | 60,38 % |

Die 1.000er-Stufe verwendet alle drei Gewichte mit und ohne lokale
Schreibung. Die 10.000er-Stufe verwendet Fast mit Gewichten 1 und 32
sowie Gewicht 32 ohne Schreiben. Die Initialisierungsseeds sind
13501, 13502 und 13503 pro Bedingung. Die 256 Trainingsgeschichten und
ihre Reihenfolge sind dieselben wie in H94. Wir werten je 64 getrennte
Validierungs- und Testgeschichten aus. Sie enthalten balancierte
Tierpaare mit ansonsten gleichem Präfix.

| Neuronen | Updates | Geschichten pro Batch | Zielübergänge je Lauf |
|---:|---:|---:|---:|
| 1.000 | 1.024 | 4 | 90.112 |
| 10.000 | 256 | 4 | 22.528 |

Die native Projektion, die Lernratenregel und die Fast-Parameter
folgen H94. Der Nullarm setzt die Schreibstärke auf null. Die
abschließende Auswertung des Fast-Modells mit ausgeschaltetem
Schreiben prüft die unmittelbare Spurenwirkung bei festen Gewichten.

## Messung und Entscheidung

Im Hauptvergleich erwarten wir bei Gewicht 32 und Fast mit 1.000
Neuronen mindestens zehn Prozentpunkte mehr Verbtreffer als mit
Gewicht 1 bei allen drei Initialisierungen. Diese Schwelle ist eine
praktische Entscheidungsregel für diesen Pilot. Testposition und
Gewicht werden vor dem Lauf festgelegt. Die übrigen Vergleiche
zeigen mögliche Wirkungen auf den gesamten Tokenverlust und auf
die Schreibung. Die Testdauer bei 10.000 Neuronen ist kürzer.

Wir berichten die häufigste Ausgabe über 135 Tokens sowie die
Auswahl unter den acht bekannten Tierverben. Zusätzlich zählen wir
Präfixpaare, bei denen beide korrekten Verben gewählt werden. Eine
weitere Paarmetrik verlangt in beiden Fällen eine höhere Bewertung
des korrekten Verbs als des Verbs der Gegenprobe. Die Paarbeobachtungen
teilen sich Modelle und Testtexte. Der Gesamtverlust im Test bleibt
ungewichtet und misst die Vorhersagequalität über alle Ziele.
Die Bigrammreferenz nutzt dieselben gesehenen Folgen mit Einheitsgewicht.

## Gezielte Auslese auf exakt derselben Aufgabe

Als Diagnose passen wir je Seed eine lineare Ridge-Auslese
ausschließlich an Position 19 der 256 Trainingsgeschichten an.
Der 1.000er-Graph und die Einbettungen bleiben auf ihrem Startwert.
Die Auslese verwendet entweder dieselben 250 Neuronen wie der
native Kopf oder alle 1.000 Ausgänge. Wir testen beide Breiten
mit Fast und ohne Schreibung auf denselben 64 Geschichten und
zählen Einzel- und Paartreffer unter den acht Tierverben. Die
Bedingungen prüfen, welche Information eine gezielte Auslese
aus diesem Zustand gewinnen kann. Die Grammatikleistung des
gesamten 135-Token-Kopfes wird damit nicht bewertet.

Die Anschlussmessung wiederholt die drei 1.000er-Fast-Läufe
mit Gewicht 1 und 32. Nach 1.024 Updates friert sie die trainierten
Netze ein und passt je eine neue Ridge-Auslese auf denselben Stellen
wie im Startzustand an. Damit lässt sich prüfen, welche Information
nach dem Sprachtraining in den Zuständen weiterhin auslesbar ist.
Die Werte der wiederholten nativen Trainingsläufe werden gegen das
Hauptarchiv geprüft.

Der native Kopf zentriert und skaliert seine 250 Eingänge. Eine
Kontrolle am Startzustand passt Ridge zusätzlich auf genau diese
bereits transformierten Eingänge an. Damit lässt sich prüfen, ob
der Unterschied schon durch das Zentrieren der Zustände entsteht.
Die drei 1.000er-Fast-Läufe mit Gewicht 1 werden auch für die
zentrierte Auslese nach dem Training wiederholt. Dadurch können
beide Köpfe am trainierten Zustand dieselben transformierten
Eingänge sehen. Die Ridge-Auslese verwendet zusätzlich eine aus
ihren Trainingsdaten angepasste Standardisierung je Merkmal.
