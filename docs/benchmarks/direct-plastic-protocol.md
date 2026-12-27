# Dreiphasiges Training mit Veränderung des Graphen auf CPU und CUDA

Der [bisherige Vergleich](direct-cuda.md) behielt die Synapsen des
Startgraphen. Wir wiederholen den vollständigen Entwicklungsarm aus
[H108](h108-protocol.md) auf beiden Rechenwegen. Es geht um die
Übereinstimmung der Lernverfahren und die Auswirkungen der numerischen
Unterschiede. Der Lauf ist eine technische Wiederholung. Für die
Qualitätsbewertung bleiben die [Vergleiche mit festem Graphen](h108.md)
und mit [zufällig gebildeten Kontakten](h108-selection.md) relevant.

## Ablauf

Beide Varianten verwenden die Starts 14101 bis 14103, dieselben
2.048 Sequenzen je Aufgabe und dieselbe Reihenfolge. Eine Serie pro
Backend läuft parallel zu anderen Messungen. Die Laufzeiten erlauben
keinen isolierten Geschwindigkeitsvergleich.

Die Methode `NeuralTokenModel::train_activity_language_batch` übernimmt
eine `NeuralBatchConfig` mit optionalen Zielgewichten, Wachstumsregeln,
Oja-Lernen und einem Beobachtungsfenster. Ohne zusätzliche Optionen
bleibt das gewöhnliche Training auf der CPU aktiv. Die Versuche hier
verwenden gleich gewichtete Übergänge. Auf der GPU berechnet das
[Framework](https://github.com/SirGator/NERVA/blob/main/docs/research/cuda-activity.md)
Zelldynamik, Schreibereignisse, synaptische Spuren, Oja-Summen und
Rückwärtslauf aus derselben Aufzeichnung. In 32 ausgewählten Batches
wertet der CPU-Beobachter die aufgezeichneten Zellzustände aus. Der
Optimierer und alle Strukturentscheidungen laufen auf der CPU.
Die nächste Aufzeichnung nutzt den veränderten Graphen.

Jede Ausführung muss die vorgesehenen Strukturgrenzen einhalten.
Wir prüfen den Zuwachs der Zellen und Kanten, die Zahl der lokalen
Beobachtungen und die Fixierung der Topologie zwischen Update 512
und 1.024. Wir stellen Verlust, Treffer und vollständige freie
Satzpaare separat gegenüber. Gleiche Endgrößen garantieren keine
gleichen Pfade.

## Regressionstests

In einem Kontrollgraphen vergleichen wir die tatsächlichen Änderungen
über alle drei Phasen, einschließlich ungleich gewichteter Ziele,
eines abgelehnten Prunings und der Fortsetzung aus einem Checkpoint.
Das erste Ergebnis zeigte unterschiedliche Zeitstempel bei identischer
Wahl der neuen Verbindungen. Zwei Effekte kamen zusammen. Der GPU-Lauf
führte den logischen Zeitbedarf der unabhängig aufgenommenen Beispiele
beim Wachstum nicht mit. Die Messung beim Aufbau eines CPU-Modells
hatte acht Schritte zur Anfangszeit beigetragen. Der neue Pfad berechnet
den Zeitpunkt nach allen aufgezeichneten Übergängen einschließlich
der Ziele mit Gewicht null. Die Initialmessung läuft in einem separaten
Zustand. Im Test sind die Strukturpläne einschließlich der Zeitstempel
jetzt gleich. Die höchste Differenz der Kantengewichte beträgt
0,000000387.

```sh
cargo test --locked --release --features cuda,checkpoint --lib resident_cuda -- --ignored --nocapture
python3 -B docs/benchmarks/tools/direct_plastic.py
```

[Ergebnisse der zwölf Durchläufe](direct-plastic.md)
