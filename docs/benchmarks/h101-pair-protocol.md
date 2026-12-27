# H101 · Paarverlust bei direkter neuronaler Ausgabe

Wir prüfen, ob der [Paarverlust aus H97](h97-paired-protocol.md) die
Wahl des passenden Verbs bei direkten Ein- und Ausgabezellen verbessert.
Die Versuchsanordnung hält die Topologie und die Lernrate fest.
Die [Studie mit drei Phasen](h101-training-protocol.md) untersucht
separat Strukturänderungen und lokale Lernregeln.

## Bedingungen

Beide Varianten starten für jeden Seed 13501–13503 aus demselben
`NeuralTokenModel::from_size(1000, 135, 16, ...)`. Das Netz hat 16.000
anfänglich gerichtete Verbindungen. Die Topologie bleibt fest. Ein
Token reizt genau eine Zelle mit Amplitude 0,9 für vier Ticks. Jeder
Ausgabewert geht direkt mit Temperatur 0,125 in die Softmax-Funktion
über 135 Tokens ein. Die Fast-Schreibstärke beträgt 0,65. Graph und
gemeinsame Zellparameter lernen mit 0,001. Pro Geschichte werden
Aktivität und temporäre Spuren zurückgesetzt.

Die [H94-Geschichten](h94-corpus.md) teilen sich in 256 Trainingsfolgen
und je 64 Validierungs- und Testfolgen auf. Die Tierposition 10 und
das Verb an Position 19 sind die einzigen Unterschiede innerhalb eines
Paares. Für 16 Epochen gilt die [H97-Paarreihenfolge](h97-pair-order.md)
mit Mischseed 94100. Jeder Viererbatch enthält zwei Paare.

| Gewicht | Verlust | Normierung je Batch | Eingaben je Update |
|---:|---|---:|---:|
| 0 | Kreuzentropie an 22 Zielen pro Folge | 88 | 88 |
| 16 | Kreuzentropie plus 16-facher Paarverlust je Paar | 120 | 164 |

Der Paarverlust bewertet die richtige gegen die vertauschte Zuordnung
der beiden Verben bei Paartemperatur 0,1. Der zweite Lauf verarbeitet
für diese Zusatzaufgabe vier Präfixe von je 19 Tokens erneut. Nach
1.024 Updates haben beide Varianten 90.112 reguläre Trainingsziele
gesehen. Mit Paarverlust kommen 77.824 Eingaben hinzu. Wir zählen
die Vorwärtsschritte für das Training getrennt von der Auswertung.

## Endpunkt

Das primäre Ziel folgt der H97-Schwelle. Mit Gewicht 16 sollen bei
**jedem Seed mindestens sieben zusätzliche Testpaare von 32** gelingen.
Dafür muss das richtige Verb in beiden vorgegebenen Kontexten unter allen
135 Tokens an erster Stelle stehen. Ein Gleichstand geht an den höheren
Tokenindex. Wir berichten ferner die Treffer über alle 22 Positionen,
die Gesamt- und Verb-NLL und wie oft die richtige Zuordnung der
beiden Verben eine strikt höhere Logitsumme als die vertauschte hat.

Wir beobachten die Validierung vor dem Training und nach 256, 512 und
1.024 Updates. Der separate Test erfolgt nur am festgelegten Ende,
zusätzlich mit Schreibstärke null im gleichen trainierten Modell.
Alle Initialisierungen verwenden dieselben Geschichten.
