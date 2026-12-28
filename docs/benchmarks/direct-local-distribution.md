# Das richtige Tierverb erscheint einen Schritt zu früh

Mit vorgegebenem Tier und zurückgehaltenem Modalverb beträgt die
Wahrscheinlichkeit für das richtige Verb und einen Punkt **97,25 %**.
Geben wir nur das Tier vor, erreicht das gleiche Netz **55,34 %**
für die gesamte gewünschte Fortsetzung. Bei Wahl des jeweils stärksten
Neurons entstehen nur 78 von 320 vollständigen Sätzen. In den übrigen
242 Fällen steht an Stelle des Modalverbs bereits das richtige Tierverb.
Beispielsweise erzeugt der erste gespeicherte Graph „Katzen miauen miauen.“

## Aufbau

Die [bisherige Lernregel](direct-local-pool.md) bildet Kontakte zu
21 direkten Ausgängen. Je Tier und Zuordnung trainieren wir drei mögliche
Modalverben, jeweils gefolgt vom gleichen Verb und einem Punkt. Das
vierte Modalverb erscheint nur bei anderen Tieren. Pro Beginntoken
gelten alle vier Fortsetzungen als richtig. Wir berechnen ihre
gemeinsame Wahrscheinlichkeit durch Summieren der vier Produkte der
bedingten Wahrscheinlichkeiten. Jede Auswahl umfasst alle 21 Ausgänge.
Dafür werden die drei Verteilungen der jeweiligen Folge auf derselben
Trajektorie aufgezeichnet. Das Ziehen zur Gegenprüfung arbeitet frei
ohne Kenntnis der gültigen Verben.

Bei nativer Ausgabe des langen Laufs mit c = 0,5 liegen die
Wahrscheinlichkeiten nur bei 0,43 % ab Tier und 1,50 % ab neuem
Anfang. Wir verwenden anschließend einen auf fünf separaten
Entwicklungsgraphen je Trainingsbedingung bestimmten gemeinsamen
Temperaturfaktor. Die Auswahl sieht die 24 geübten Sätze und
minimiert den mittleren Verlust ihrer drei Übergänge. Kein Graph
der Bestätigung geht in diese Wahl ein. Kein zusätzlicher Kontakt,
keine Wortmaske und keine Änderung der Rangfolge. Der Faktor
multipliziert die native Temperatur 0,125.

## Bestätigung

20 neue Starts, jeweils zwei Zuordnungen. Die vorletzte Spalte
verlangt eine vollständige Fortsetzung ab dem Tier bei jeweils
stärkstem Ausgang. Die letzte verlangt ab dem **vorgegebenen** neuen
Anfang das richtige Ende in beiden Zuordnungen.

| Kontakteinstellung c / Durchgänge | Faktor | P ab Tier | P ab neuem Anfang | P Modalverb nach Tier | Ab Tier / 320 | Paare / 160 |
|---|---:|---:|---:|---:|---:|---:|
| 0,5 / 64 | 0,09375 | 44,35 % | 93,41 % | 47,31 % | 13 | 160 |
| 0,5 / 256 | 0,09375 | 55,34 % | 97,25 % | 57,06 % | 78 | 160 |
| 1 / 64 | 0,125 | 40,45 % | 90,48 % | 45,28 % | 13 | 160 |
| 1 / 256 | 0,09375 | 59,39 % | 91,76 % | 66,99 % | 153 | 152 |

Alle vier Bedingungen verfehlen die [festgelegten 70 %](direct-local-distribution-protocol.md)
ab Tier. Der Temperaturfaktor verbessert die lange Referenz auf
allen 20 Graphen um durchschnittlich 54,92 Prozentpunkte. Kurzes
Training genügt hier für die erste Wahl nach vorgegebenem Modalverb.
Es genügt noch nicht für die freie Generierung ab dem Tier.

## Was leistet die Hemmung?

Wir verwenden für die folgenden Eingriffe am langen Lauf mit
c = 0,5 überall Faktor 0,09375.

| Bedingung | P ab Tier | P ab neuem Anfang | Ab Tier / 320 |
|---|---:|---:|---:|
| Gelernte Verbindungen | 55,34 % | 97,25 % | 78 |
| Zufällige Quellwahl beim Lernen | 15,82 % | 15,39 % | 106 |
| Neue E gesperrt | 0,0025 % | 0,0021 % | 0 |
| Neue I gesperrt | 56,74 % | 91,20 % | 94 |
| Grundstrom im Test auf null | 0,09 % | 98,19 % | 0 |
| Keine neuen Kurzzeitspuren | 55,34 % | 97,25 % | 78 |
| I vertauscht, Lauf 1 | 47,15 % | 96,23 % | 57 |
| I vertauscht, Lauf 2 | 49,19 % | 95,93 % | 60 |
| I vertauscht, Lauf 3 | 47,63 % | 96,32 % | 56 |
| I vertauscht, Lauf 4 | 47,67 % | 96,55 % | 52 |

Gelernte hemmende Quellen übertreffen das Mittel der vier
Vertauschungen um 7,44 Prozentpunkte bei 19 gewonnenen Graphen.
Der Test behält alle Beträge und Eingangsgrade bei. Die vollständige
Sperre erhöht allerdings die Chance auf ein Modalverb von 57,06 %
auf 62,68 %. Das kompensiert den Verlust beim nächsten Schritt.
Damit hängt die Rolle der Hemmung vom Zeitpunkt ab. Die Rückkehr
zur Zufallsauswahl verbessert eine einzelne Kennzahl und verschlechtert
beide Wahrscheinlichkeiten deutlich. Ohne den gelernten Grundstrom ist
schon der erste Schritt sehr unwahrscheinlich. Diese kurze Aufgabe
zeigt kaum einen Effekt der Kurzzeitspuren.

## Gegenprobe mit gespeicherten Graphen

40 separat gespeicherte Graphen, 128 freie Ziehungen je Startwort,
kein Abschneiden der Verteilung. Von 40.960 Sätzen beginnen 23.219
mit einem passenden Modalverb, 23.209 setzen auch das richtige Verb
und **22.568 (55,10 %)** zusätzlich den Punkt. Die Abweichung zur
berechneten Wahrscheinlichkeit beträgt −0,25 Prozentpunkte.

[Logits, tatsächliche Ziehungen, Prüfsummen und Prozessmessungen](direct-local-distribution).
Die zehn Entwicklungsprozesse benötigen 49,60 CPU-Sekunden bei
maximal 19.332 KiB RSS je Prozess. Bestätigung 302,19 CPU-Sekunden
und 22.112 KiB. Erneutes Training mit Speicherung 98,23 CPU-Sekunden
und 27.860 KiB. Ziehungen 13,26 CPU-Sekunden und 28.052 KiB.
Pro Inferenzdatei einschließlich Wortliste 272.287 bis 275.586 Bytes.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_distribution.py
python3 -B docs/benchmarks/tools/direct_local_draws.py
cargo build --release --locked --example neural_signal --features checkpoint
exe=target/release/examples/neural_signal
"$exe" --local-pairing transfer save 15701 0 0.5 256 /tmp/animals.nvt
"$exe" --vocabulary /tmp/animals.nvt
"$exe" --complete /tmp/animals.nvt 'Katzen' 3
"$exe" --complete /tmp/animals.nvt 'Katzen dürfen' 2
"$exe" --complete /tmp/animals.nvt 'Hunde' 3 0.09375 1 16002
python3 -B docs/benchmarks/tools/direct_local_distribution.py --collect /tmp/new-distribution
python3 -B docs/benchmarks/tools/direct_local_draws.py --root /tmp/new-distribution --save
~~~
