# Können angepasste Startgewichte die Rückkopplung nutzbar halten?

In der [Intervention](direct-response.md) reagieren drei Startgraphen
schwach auf ein anderes Token und zeigen Sättigung. Wir behalten alle
Verbindungen einschließlich der Rückkopplung. Der folgende Vergleich
ändert ausschließlich die Initialisierung. Jede Synapse bleibt
trainierbar. Die Grenzen der eingehenden Gewichtssummen werden wie
bisher aus dem Startgraphen bestimmt. Auch diese Grenzen können
sich dadurch unterscheiden.

Wir übernehmen die Kontaktzahlen aus dem [Dichteversuch](direct-density-protocol.md)
mit den betroffenen Größen 526 Zellen bei 16.000 und 32.000 Synapsen
und 1.000 Zellen bei 32.000 Synapsen. H ist die Zahl der Zellen im
Kern, k das Vielfache von 16.000 Synapsen und r = H / (730 k).
Die Basisgewichte und die Kontaktauswahl sind in jeder Vierergruppe
identisch. Die Tabelle gibt die zusätzlichen Gewichtsfaktoren an.

| Variante | Eingabe in Kern | Kern in Kern | Kern in Ausgabe | Ausgabe in Kern |
|---|---:|---:|---:|---:|
| Unverändert | 1 | 1 | 1 | 1 |
| Gleichmäßig | √(r/k) | √(r/k) | √(r/k) | √(r/k) |
| Nach Zielregion | r | r | 1/k | r |
| Nur rekurrente Wege | 1 | r | 1 | r/k |

Im Mittel wächst die Zahl der Rückverbindungen pro Kernzelle um den
Faktor 1/r und die Zahl der eingehenden Kontakte je Ausgabe um k.
Alle drei Anpassungen gleichen daher das Produkt der mittleren
Kontaktstärken auf dem Weg vom Kern zur Ausgabe und zurück aus.
Die letzten beiden erhalten zusätzlich die mittlere Stärke
innerhalb des Kerns. Dies ist eine Modellrechnung mit Mittelwerten.
Individuelle Verbindungen, Vorzeichen, trainierte Eigenrekurrenz und
Kurzzeitspuren beeinflussen die tatsächliche Dynamik.

## Auswertung

Die CPU trainiert die 12 Varianten und als Referenz den unveränderten
Graphen mit 1.000 Zellen und 16.000 Synapsen unter den neuen Starts
14611, 14612 und 14613. Wir verwenden die gleichen 2.048 Blöcke von
pg11, 256 Validierungsblöcke von pg12 und den gleichen 4.096-Update-Plan
wie im Dichteversuch. Wir messen die Antwort auf den Austausch des
elften Tokens vor dem Training, nach 1.024 und nach 4.096 Updates.
Diese zusätzlichen Messungen haben keinen Einfluss auf das Training.

Für eine erfolgreiche Korrektur sollen bei der Initialisierung weniger
als 10 % der Ausgabezellen im Mittel gesättigt sein und die mittlere
abschließende Validierungs-NLL um mindestens 0,1 Nats gegenüber der
jeweils unveränderten Variante sinken. Die stärkste korrigierte
Konfiguration nach mittlerer NLL vergleichen wir getrennt mit der
Referenz. Bei Gleichstand entscheiden weniger Kontakte, weniger
Zellen und dann die Reihenfolge der Tabelle. Für eine Bestätigung
muss der ausgewählte Graph die Referenz auf der Validierung um
mindestens 0,02 Nats schlagen. Bleibt dies aus, reservieren wir die
nächsten unberührten Testpassagen für einen weiteren Ansatz.
