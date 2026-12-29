# Welche Entwicklungsmechanismen tragen zur Bindung bei?

Die Voruntersuchung zu [einstelligen Namen](dialog-words-binding.md)
ergab nach gemeinsamer Entwicklung 209/240 vollständige neue
Achtergruppen, bei festem Graphen 180/240. Die Entwicklungsvariante
veränderte gleichzeitig die Zellenzahl, Kanten, lokale Gewichte
und Pruning. Vor dem folgenden Vergleich legen wir die Auswertung
an neuen Initialisierungen fest.

## 16 Kombinationen

20 neue Starts, 16588 bis 16607. Wir kreuzen vier schon vorhandene
Verfahren, jeweils an oder aus. O steht für Ojas Lernregel, G für
neue Relaiszellen, F für lokale Bildung von Synapsen zwischen
bestehenden Zellen und P für Pruning. Die Definitionen und der
[Aufruf](../neural-dialog.md) gelten für die CPU und die GPU.
Die Messung verwendet die CPU. Die Auswahl der Verfahren schränkt
die normalen Phasen ein. Das neuronale Update-Gate, die kurzfristigen
synaptischen Spuren, gemeinsame Gradienten und die übrige Optimierung
bleiben aktiv. Es gibt keine zusätzliche Zellfunktion.

Alle Varianten eines Starts beginnen mit denselben 54 Zellen und
945 Verbindungen. 2.160 Updates zu je 24 Folgen mit den identischen
Batches der frühen Konfliktübung. 1.080 Updates nur unterschiedliche
Eigenschaften, danach 1.080 alle Belegungen. Gleiches Datenbudget.
Die Zahl der Neuronen und Synapsen darf sich während der Entwicklung
ändern. Ein Vorteil unter diesen Bedingungen kann daher auch durch
zusätzliche Ressourcen vermittelt sein.

## Primäre und ergänzende Entscheidung

* Primär vergleichen wir die vollständige Entwicklung mit der festen
  Variante nach dem letzten Update. Für eine Bestätigung verlangen
  wir mindestens 24 zusätzliche erfolgreiche Achtergruppen von 240
  sowie mehr vollständige Gruppen in mindestens 12 von 20 Starts.
* Für jedes Verfahren berichten wir pro Start den mittleren
  gepaarten Unterschied über alle acht Kombinationen der drei anderen
  Verfahren. Für jede Zweierkombination messen wir entsprechend
  die Differenz der beiden Effekte. Diese Vergleiche und die
  Zwischenstände dienen der Suche nach Ursachen.
* Wir verwenden zusätzlich die [bisherige Zuverlässigkeitsgrenze](dialog-words-binding-protocol.md)
  von mindestens 17/18 geübten und 8/12 neuen Gruppen beim selben
  Start. Diese Grenze sollen mindestens 16 Starts erreichen.

Der Startgraph mit seiner Symbolpermutation ist die Einheit der
Wiederholung. Wir leiten aus der Rangfolge der 16 Varianten keine
allgemeine Wirksamkeit für Sprache ab.
