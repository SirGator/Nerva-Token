# Welche zeitliche Auflösung reicht zum Umschalten?

[Entwicklungsplan](dialog-roles-timing-protocol.md). Bei zwei
Schritten sind die acht Ausgangswerte nach dem letzten Update für
beide Selektoren **numerisch identisch** bei allen 1.350
Anordnungen verschiedener Buchstaben (45 Modelle × 30 Folgen).
Ein Signal braucht in diesem synchronen Graphen zuerst die
Aktualisierung des Rezeptors, dann eine Kernzelle, dann eine
Ausgabezelle. Es gibt keine direkte Kante vom Rezeptor zum Ausgang.
Auch die bekannten Fälle bleiben bei 90 von 180 richtigen Antworten
über jeweils fünf Graphen. Ab drei Schritten können die beiden
Ausgaben verschieden sein. Das ist keine Garantie für die richtige
Wahl.

Die höchste Zahl vollständiger neuer Paare erreicht hier ein
Startwert von 0,3 mit **vier Schritten und positivem Eingangsterm**
des Zell-Gates. 98 von 120 Einzelantworten, 15 von 30 vollständigen
Paaren statt 79 und 7 bei der Ausgangseinstellung. Die fünf
Einzelzahlen 1, 4, 4, 1, 5 verfehlen das Ziel von vier erfolgreichen
Graphen. Alle 60 ersten Antworten ohne Zahl bleiben erhalten.
Nach sechs zusätzlichen Schritten ohne Reiz bleiben 55 von 120
Einzelantworten, nach 24 Schritten 24. Ohne schnelle Schreibvorgänge
oder nach Löschen der Spur jeweils 98, nach Löschen der Zellen 20.

## Vollständiger Vergleich

Je Einstellung fünf Starts, 24.480 Ziele in 72.000 Eingaben je
Graph. Pro Lauf fallen je nach Dauer 144.000, 216.000, 288.000 oder
432.000 neuronale Schritte an. Die Lernraten und das Verfahren
bleiben gleich. Der Startwert M an den Kernzellen ist trainierbar.
Das Vorzeichen bezeichnet den anfänglichen Eingangsterm (+4 oder
−4), „aus“ überspringt das Zell-Gate. Alle Varianten behalten
die schnelle Schreibregel. Erste und letzte Messung ohne Zahl
nach 120 bzw. 2.040 Updates.

| Schritte | M | Gate | bekannt /180 | neu /120 | vier /30 | erste /60 | erhalten /60 | CPU s gesamt |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 0,3 | aus | 90 | 60 | 0 | 60 | 60 | 4,64 |
| 2 | 0,3 | + | 90 | 60 | 0 | 60 | 60 | 5,61 |
| 2 | 0,3 | − | 90 | 60 | 0 | 16 | 20 | 5,11 |
| 2 | 0,65 | aus | 90 | 60 | 0 | 60 | 60 | 4,60 |
| 2 | 0,65 | + | 90 | 58 | 0 | 60 | 60 | 5,52 |
| 2 | 0,65 | − | 90 | 60 | 0 | 14 | 22 | 4,98 |
| 2 | 0,9 | aus | 90 | 60 | 0 | 60 | 60 | 4,50 |
| 2 | 0,9 | + | 90 | 57 | 0 | 60 | 60 | 5,48 |
| 2 | 0,9 | − | 90 | 60 | 0 | 14 | 22 | 4,91 |
| 3 | 0,3 | aus | 180 | 73 | 2 | 60 | 54 | 7,32 |
| 3 | 0,3 | + | 180 | 84 | 6 | 60 | 60 | 8,91 |
| 3 | 0,3 | − | 91 | 60 | 0 | 50 | 52 | 7,92 |
| 3 | 0,65 | aus | 180 | 75 | 3 | 60 | 55 | 7,11 |
| 3 | 0,65 | + | 180 | 79 | 7 | 60 | 59 | 8,72 |
| 3 | 0,65 | − | 90 | 60 | 0 | 52 | 48 | 7,77 |
| 3 | 0,9 | aus | 180 | 77 | 4 | 60 | 59 | 7,11 |
| 3 | 0,9 | + | 180 | 80 | 3 | 60 | 59 | 8,62 |
| 3 | 0,9 | − | 90 | 60 | 0 | 50 | 37 | 7,78 |
| 4 | 0,3 | aus | 180 | 73 | 0 | 48 | 24 | 9,76 |
| 4 | 0,3 | + | 180 | 98 | 15 | 60 | 60 | 11,79 |
| 4 | 0,3 | − | 90 | 60 | 0 | 60 | 50 | 10,60 |
| 4 | 0,65 | aus | 180 | 82 | 2 | 59 | 50 | 9,51 |
| 4 | 0,65 | + | 180 | 77 | 5 | 60 | 60 | 11,88 |
| 4 | 0,65 | − | 98 | 59 | 0 | 60 | 50 | 10,32 |
| 4 | 0,9 | aus | 180 | 81 | 3 | 59 | 58 | 9,24 |
| 4 | 0,9 | + | 180 | 75 | 2 | 60 | 57 | 11,36 |
| 4 | 0,9 | − | 94 | 60 | 0 | 60 | 33 | 10,01 |
| 6 | 0,3 | aus | 180 | 48 | 0 | 3 | 4 | 14,56 |
| 6 | 0,3 | + | 180 | 92 | 11 | 59 | 59 | 16,88 |
| 6 | 0,3 | − | 165 | 80 | 2 | 60 | 60 | 16,01 |
| 6 | 0,65 | aus | 180 | 68 | 0 | 25 | 27 | 13,93 |
| 6 | 0,65 | + | 180 | 88 | 7 | 60 | 59 | 16,80 |
| 6 | 0,65 | − | 140 | 71 | 1 | 60 | 58 | 15,30 |
| 6 | 0,9 | aus | 180 | 85 | 6 | 47 | 52 | 13,70 |
| 6 | 0,9 | + | 180 | 86 | 8 | 60 | 60 | 16,66 |
| 6 | 0,9 | − | 101 | 63 | 0 | 60 | 52 | 14,74 |

## Kontrolle und Aufwand

180 Läufe mit zusammen 349,65 CPU-Sekunden, höchstens 101.472 KiB
RSS je Prozess. 720 separate Exporte mit 77.760 frei generierten
Antworten, 4,52 CPU-Sekunden, höchstens 103.968 KiB. Alle Antworten
trafen ein Logitmaximum. Der unveränderte Referenzfall stimmt in
allen Zuständen und Exporten mit dem [vorigen Lauf](dialog-roles-regions.md)
überein. Das [kompakte Archiv](dialog-roles/timing.json.gz) speichert
alle strikten Sieger mit Gleichstandskennzeichen, vier Einzelabstände
pro Prüfpaar, Ressourcen, Exporte als Prüfsummen und Lernkurven.
Die vollständigen Logits werden beim Neulauf als TSV geschrieben.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_timing.py docs/benchmarks/dialog-roles/timing.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_timing.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

[Protokoll der unabhängigen Prüfung](dialog-roles-timing-check-protocol.md)
