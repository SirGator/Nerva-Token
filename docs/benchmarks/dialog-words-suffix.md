# Die sichere Unterscheidung braucht mehr als schwierige Beispiele

Nach zwei Epochen mit leichteren Unterschieden und zwei weiteren
mit vertauschten Endsilben gelingen in drei Entwicklungsstarts
**145 von 288 neuen Fragepaaren**. Die gleichen Batches zufällig
gemischt ergeben 1/288. Übt der Graph zuerst nur die Vertauschung,
erreicht er 0/288. Der Vorteil der späten Übung schwankt stark.
Im [Vergleich an 20 neuen Starts](dialog-words-suffix-check.md)
helfen die späten Übungen 8 Netzen. Die Zuverlässigkeitsgrenze
wird verfehlt.

## Gleicher Anfang, anderer Ausgang

Für jede der 48 neuen Namensformen und beide Tierarten stellen wir die
gleiche Frage einmal nach einer passenden und einmal nach einer
unpassenden Definition. Im zweiten Fall sind die letzten zwei Silben
in der Definition vertauscht. Ein gelöstes Paar erfordert **beide**
Antworten einschließlich Punkt. Für einen vollständigen Namen müssen
alle 96 Fragen zu den beiden Definitionen mit diesem Namen stimmen.
Dabei prüfen wir auch jede andere Namensform. Die Frage ohne Definition
wird in allen Varianten bei allen Namen mit `?.` beantwortet.

A entspricht der [Übung mit Austausch](dialog-words-syllables.md).
B behält dieselben 72 Trainingsnamen und stellt bei unpassender
Definition ausschließlich die Vertauschung hinten. Bei jeder anderen
Aufgabe bleibt das Netz auf die erlernte Angabe `4.` nach Wolf, `2.`
nach Rabe oder `?.` ohne passenden Bezug angewiesen. Die geänderten
Partner werden so gewählt, dass jeder Trainingsname gleich häufig
als Partner auftritt. Unter den 91.584 Zeilen von B+B sind 26.712
unpassende Definitionen und 3.816 Fragen ohne Hinweis.

| Phase oder Variante | Paare vertraut /432 | Paare neu /288 | Passende Antworten /288 | Andere korrekt /13.536 | Vollständig /144 |
|---|---:|---:|---:|---:|---:|
| B + B | 0 | 0 | 288 | 0 | 0 |
| Vertauschungen nur bei 45 von 106 Partnerwahlen | 0 | 0 | 288 | 9.232 | 0 |
| B vor A | 0 | 0 | 288 | 0 | 0 |
| A vor B | 241 | 145 | 280 | 11.434 | 24 |
| A und B abwechselnd | 47 | 28 | 287 | 8.261 | 6 |
| A und B zufällig gemischt | 0 | 1 | 277 | 7.372 | 0 |
| B + B mit Gate-Startwert −1 | 0 | 0 | 288 | 0 | 0 |
| B + B mit zwei Takten je Reiz | 0 | 0 | 288 | 0 | 0 |

Die vier Vergleiche mit genau je einer Hälfte A und B ordnen dieselben
Batches unterschiedlich. Die Variante mit 45 besonderen Partnern
übernimmt die 61 übrigen aus der früheren Übung mit verschiedenen
Umstellungen. Die letzten beiden Zeilen greifen in die Zelldynamik
bzw. in die Zeit ein. In der letzten Zeile kommt ein stiller Takt
nach der Frage hinzu, sonst zwei. Alle Varianten behalten die
Portzuordnung und die Zahl der Reize je Port bei.

## Welche Vorstufe bleibt erhalten?

Jeweils 96 Paare mit identischer Frage bei A vor B. Beim Austausch
der letzten Silbe ändert sich nur diese, bei der Vertauschung bleibt
die Silbenmenge erhalten.

| Start | Vertauschung nach A → nach B | Austausch hinten nach A → nach B | Vollständige Namen am Ende /48 |
|---|---:|---:|---:|
| 16530 | 1 → 49 | 86 → 83 | 24 |
| 16531 | 0 → 96 | 93 → 15 | 0 |
| 16532 | 0 → 0 | 0 → 0 | 0 |

Der zweite Start löst alle neuen Vertauschungspaare und löst
zugleich 78 Paare weniger beim Austausch hinten.
Der niedrigste letzte Trainingsverlust dieser drei Graphen (0,00264
bei 16531) steht damit neben null vollständig gelösten Namen.
Beim dritten Start wird schon die einfachere Prüfung verfehlt.
[Zustandstransfers an vier Zeitpunkten](dialog-words-transfer-cells.md)
prüfen die veränderte Rolle der Zellgruppen nach jeder Lernstufe.

## Messdaten und Kosten

[Antworten](dialog-words/suffix.json.gz) ·
[Zustände und Eingriffe](dialog-words/suffix-paths.json.gz).
Drei Starts, acht Bedingungen, 166 Neuronen, 3.801 Synapsen.
Je 3.816 Updates à 24, 2.514.744 Übergänge, 183.168 Ziele.
Training 5.928,46 CPU-s, freie Antworten 554,77 CPU-s,
Einfrieren 0,67 CPU-s, Eingriffe und bekannte Namen 93,40 CPU-s.
Höchster erfasster RSS eines Einzelprozesses 247.064 KiB.

~~~sh
p=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$p/dialog_word_suffix.py" "$d/suffix.json.gz"
python3 -B "$p/dialog_word_order_paths.py" "$d/suffix.json.gz" "$d/suffix-paths.json.gz"

cargo build --locked --release --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$p/dialog_word_suffix.py" "$root/suffix.json.gz" --train "$root/suffix" --binary "$bin" --jobs 5
python3 -B "$p/dialog_word_order_paths.py" "$root/suffix.json.gz" "$root/suffix-paths.json.gz" --root "$root/suffix" --binary "$bin"
~~~
