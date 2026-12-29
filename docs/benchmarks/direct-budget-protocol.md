# Zellbias bei gleichem Parameter- und Kantenlimit

Der [Signalversuch](direct-signal.md) verglich gemeinsamen und
individuellen Bias auf gleich großen Graphen. Dadurch bekam die
Variante mit individuellem Bias 999 zusätzliche trainierbare Werte.
Hier gilt für beide Varianten dieselbe Obergrenze von 16.002
trainierbaren Parametern und 64.000 Kantenbesuchen pro Token.
Die Frage ist, ob sich die Verteilung dieses Budgets auf mehr
Synapsen oder individuelle Zellbiases auf die Aufgaben auswirkt.

## Vorab festgelegte Bedingungen

Alle Modelle verwenden den Startgraphen mit 135 Tokens, 16 ausgehenden
Synapsen je Zelle und vier Ticks. Die Graphform bleibt im Training fest.
Die Wahl der Größe erfolgt mit `NeuralTokenSize::fit_neuron_budget`.

| Variante | Obergrenze N | Bias | N | Parameter | Besuche pro Token |
|---|---:|---|---:|---:|---:|
| shared | 1.000 | gemeinsam | 1.000 | 16.002 | 64.000 |
| cell | 1.000 | individuell | 941 | 15.998 | 60.224 |
| narrow | 941 | gemeinsam | 941 | 15.058 | 60.224 |

Der Hauptvergleich ist `cell` gegen `shared`. Die Kontrolle `narrow`
verwendet exakt denselben initialen Graphen wie `cell` und lässt das
übrige Budget frei. Sie trennt den Einfluss der trainierbaren Biases
von dem einer anderen Graphgröße. Die Grenzen sind Maximalwerte.
Die tatsächlich besuchten Kanten und die Laufzeiten können abweichen.

Wir verwenden die unveränderten `fresh`-Splits des
[Volumenversuchs](direct-data.md) mit 256 Trainingsfolgen und 64
Validierungsfolgen je Korpus. Die deutschen Geschichten prüfen 64
gepaarte Tierwechsel mit bisher im Training ungesehenen Präfixen.
Die englischen Bücher liefern 256 Testfenster. Der Tokenizer wurde
ausschließlich am Trainingsbuch angepasst. Die Testaufgaben sind aus
früheren Versuchen bekannt. Die Initialisierungen 16701 bis 16705
dienen der Messung der Streuung bei unveränderten Daten.

Jeder Lauf verwendet Startfaktor 1, Temperatur 0,125, Lernrate 0,004,
die übliche Fast-Regel und 1.024 Updates mit vier Folgen zu 22 Zielen.
Die Phasenwechsel liegen nach 256 und 512 Updates. Reihenfolge und
Paarbildung stimmen über die drei Varianten überein. Ausgewertet wird
immer das letzte Modell. Die Validierung dient der Verlaufskontrolle.
Es gibt keine Auswahl anhand der Testergebnisse.

## Auswertung

Für die Geschichten zählen vollständige Verbpaare mit vorgegebenem
Präfix. Ein Paar zählt nur, wenn beide korrekten Verben gegen das
gesamte Vokabular gewinnen. Einen stabilen Vorteil werten wir bei
mindestens acht zusätzlichen Paaren von 64 in mindestens vier der
fünf Starts. Für Prosa gilt ein Vorteil bei mindestens 0,02 Nats
weniger Verlust pro Ziel in mindestens vier von fünf Starts.
Beide Kriterien gelten symmetrisch. Jedes Korpus wird getrennt
beurteilt. Wir veröffentlichen die Einzelergebnisse und die gepaarten
Differenzen über Starts. Sekundär berichten wir Geschichtenverlust
und freie Verbpaare. Die Messung ohne Kurzzeitschreibung ist eine
Diagnose für dasselbe trainierte Modell.
