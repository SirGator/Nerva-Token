# H102 · Trainierbare Signalwege und die Matrixreferenz

Wir vergleichen die direkte Ausgabe mit der optimalen linearen
Ausgabe für eine bekannte Acht-Token-Aufgabe. In beiden neuronalen
Bedingungen leiten ausschließlich die Synapsen des Fast-Graphen
die Signale weiter. Der Graph mit vorgegebenen kurzen Relaiswegen
hat die gleiche Zahl an Zellen und Kanten wie der Zufallsgraph.
Die Sollhäufigkeiten werden im normalen gewichteten Sprachverlust
verwendet. [Versuchsprotokoll](h102-matrix-protocol.md)

Nach 512 Updates liegt der Graph mit kurzen Relaiswegen bei
isolierten Eingaben in allen drei Seeds vor dem Zufallsgraphen.
Die mittlere KL-Divergenz beträgt 0,18275 gegenüber 0,25187 Nats.
Bei der Tokenwahl sind 20 von 24 gegenüber 14 von 24 korrekt.
Die vorab festgelegte Toleranz für die gesamte Ausgabeverteilung
wird in beiden Bedingungen verfehlt.

## Explorative Folgeversuche mit 8.192 Updates

| Graph | Training | Isoliert KL | Isoliert Top-1 | Präfix KL | Präfix Top-1 |
|---|---|---:|---:|---:|---:|
| Random | Ohne Präfix | 0,23020 | 14/24 | 0,97934 | 25/192 |
| Routed | Ohne Präfix | 0,08250 | 23/24 | 4,30024 | 26/192 |
| Random | Mit Präfix | 0,21896 | 18/24 | 0,28605 | 72/192 |
| Routed | Mit Präfix | 0,06667 | 24/24 | 0,09872 | 191/192 |

Die Tabelle fasst drei Seeds zusammen. Bei `Ohne Präfix`
sind alle Präfixkombinationen untrainiert. Bei `Mit Präfix`
enthält die Auswertung genau zur Hälfte untrainierte
Kombinationen. Auf diesen getrennten Fällen erreicht
Routed 95 von 96 korrekten Tokenentscheidungen bei
0,14858 Nats mittlerer KL. Random erreicht 19 von 96 bei
0,41343 Nats. Die größte Total-Variation-Distanz ist in
diesem getrennten Test 0,33596 beziehungsweise 0,48452.
Die Grenzwerte aus dem Protokoll betragen 0,01 für die
mittlere KL und 0,05 für die größte Total Variation.

Das längere isolierte Training verbessert die isolierten
Antworten und verschlechtert die Antworten nach einem Präfix.
Die Eingriffe mit kurzer Verdrahtung und wechselndem Präfix
verbessern zusammen die Klassifikation dieser kleinen Aufgabe.
Mit Präfix werden pro bewerteter Entscheidung acht Ticks
ausgeführt. Ohne Präfix sind es vier. Der Versuch hält damit
die Zahl der Ziele konstant und variiert zugleich die
Rechenmenge. Längere oder freie Sequenzen wurden hier nicht
gemessen. Die fachliche Referenz ist die bedingte Verteilung
auf acht festen Eingaben.

## Ressourcen und Reproduktion

Pro Lauf wurden 524.288 Ziele mit positiven Verlustgewichten
verarbeitet. Das sind 2.097.152 Ticks ohne Präfix und
4.194.304 Ticks mit Präfix im Vorwärtslauf des Trainings.
Auf dem Ryzen 9 7900X lagen die Laufzeiten der sechs
gleichzeitig gestarteten Prozesse bei 19,7–20,4 Sekunden
ohne Präfix und 39,9–41,8 Sekunden mit Präfix. Das höchste
Prozess-RSS lag unter 12,5 MiB. Bei Wiederholung waren alle
archivierten Felder außer Laufzeit und RSS identisch.
Die Zwischenergebnisse des ersten 512-Update-Experiments
stimmen mit denen der verlängerten Läufe überein.
[Rohdaten](h102-matrix.tsv)

~~~bash
bash docs/benchmarks/tools/h102_matrix_reproduce.sh > target/h102-matrix.tsv
diff -u <(cut -f1-9 docs/benchmarks/h102-matrix.tsv) <(cut -f1-9 target/h102-matrix.tsv)
~~~
