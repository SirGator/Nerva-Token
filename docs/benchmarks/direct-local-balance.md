# Geänderte Zellgrundströme beheben die Startfehler nicht

Die [Auswahl](direct-local-balance-protocol.md) unter 40 Bedingungen
auf sechs Entwicklungsgraphen bevorzugt erneut die bisherigen Werte
c = 1 und a = 0,5 bei rotierender Mischung mit zwei Einzelgruppenepochen
je acht. Wie im [regionalen Test](direct-local-flow.md) fallen primäre
Referenz und Kandidat zusammen. Ein Vorteil durch diesen Eingriff
ist damit nicht belegt.

## Zwei verschiedene Anpassungen

Die Eingangsaktivität beim nächsten Wort heißt z. Die freie Antwort
der zugehörigen Ausgabezelle heißt f. Für die Quellenwahl und
Gewichtsentwicklung zählt die zentrierte Kovarianz mit c · z − f.
Die Anpassung des Zellgrundstroms verwendet den Mittelwert von
a · z − f. Auch a = 0 ändert den Zellstrom. Der Test
`the_current_setpoint_does_not_change_the_first_contact_evidence`
prüft vor und nach der ersten Aktualisierung, welche Größen sich
jeweils ändern dürfen.

| Gruppierung | c | a | Start ab Tier / 320 | Start mit Modalverb / 320 | Strom ab Tier / 10.240 | Strom mit Modalverb / 10.240 |
|---|---:|---:|---:|---:|---:|---:|
| Mischung | 1 | 0,5 | 132 | 293 | 7.537 | 10.029 |
| Mischung | 1 | 0 | 18 | 109 | 3.354 | 6.878 |
| Mischung | 1 | 0,25 | 60 | 255 | 7.862 | 10.215 |
| Mischung | 1 | 1 | 72 | 96 | 19 | 745 |
| Mischung | 0,5 | 0,25 | 108 | 302 | 4.144 | 10.237 |
| Mischung | 0,5 | 0,5 | 144 | 278 | 1.818 | 8.676 |
| 4 Sätze | 1 | 0,5 | 118 | 317 | 3.753 | 8.613 |
| 8 Sätze | 1 | 0,5 | 20 | 301 | 7.633 | 9.674 |
| 24 Sätze | 1 | 0,5 | 0 | 231 | 9.271 | 9.987 |

Auszug aus 13 Prüfbedingungen auf 20 neuen Grundgraphen mit je zwei
Wörterbüchern. Keine erfüllt das 95-%-Ziel. Beim gewählten Profil
betreffen 2.666 der 2.703 Fehler im freien Strom die Modalverbwahl,
darunter 1.330 zu frühe Punkte. Das Verändern einer für alle Zellen
gleichen Sollstärke reicht hier nicht aus.

In den getrennten Strömen zusammen gelingen 17.566 von 20.480
Fortsetzungen. Die Zufallswahl bei gleichem Vorzeichen, Ziel und
Zeitpunkt erreicht null, die E-Blockade eins, die I-Blockade 1.156.
Gegen den Mittelwert der I-Quellentausche beträgt der Gewinn 7.883,5
Folgen mit positiven Unterschieden auf allen 20 Graphen. Unterbinden
neuer schneller Spuren im Betrieb ergibt 17.581 Treffer.

## Reproduktion

[Wortfolgen, Kontakte und Prozessdaten](direct-local-balance).
480 Auswahlprozesse mit 1.334,182 CPU-Sekunden und maximal 21.460 KiB
RSS, 520 Prüfprozesse mit 1.616,081 CPU-Sekunden und maximal
23.028 KiB RSS je Prozess. Die vollständige Tabelle folgt dem
Profilnamen Gruppenplan/c/a.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_balance.py
python3 -B docs/benchmarks/tools/direct_local_balance.py --collect /tmp/new-balance --jobs 6
~~~
