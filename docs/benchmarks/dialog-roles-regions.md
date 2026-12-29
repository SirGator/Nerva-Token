# Eingänge nach Inhalt und Auswahlreiz gruppieren

Die [vorab geplante](dialog-roles-regions-protocol.md) Verdrahtung
bringt hier keinen erkennbaren Vorteil. Alle vier Varianten lösen
alle 180 bekannten Einzelentscheidungen und alle 45 zugehörigen
Vierergruppen. Bei neuen Paaren punktet die ursprüngliche
Verdrahtung am häufigsten. Kein einziger Start erreicht vier von
sechs neuen Paaren.

| Eingang | erste ohne Zahl am Anfang /60 | mit Zahl neu /120 | beide /60 | alle vier /30 | alle vier pro Graph | erste am Ende /60 |
|---|---:|---:|---:|---:|---|---:|
| ursprünglich | 60 | 79 | 21 | 7 | 0 2 0 3 2 | 59 |
| gleichmäßig | 60 | 72 | 15 | 3 | 2 0 0 0 1 | 60 |
| Inhalt, Auswahl, gemeinsam | 60 | 76 | 18 | 3 | 0 1 1 0 1 | 59 |
| zwei Buchstaben in der Auswahlgruppe | 60 | 76 | 17 | 2 | 1 0 0 0 1 | 59 |

Die gruppierten Netze haben 16 Kernzellen mit je drei
Buchstabeneingängen, acht mit beiden Zahlen und acht mit drei
Buchstaben und einer Zahl. Bei der vertauschten Kontrolle wechseln
lediglich die Ziele der Rezeptorsynapsen von zwei Buchstaben mit
denen der Zahlen. Der [gemeinsame Kontaktgenerator](https://github.com/SirGator/NERVA/blob/5a0e4be/src/framework/contacts.rs)
balanciert ein- und ausgehende Kontakte ohne dichte Matrix.
Wir testen Eingangsprojektionen. Welche Spezialisierung im Kern
von selbst entsteht, folgt daraus noch nicht.

| Eingriff, neue Entscheidungen /120 | ursprünglich | gleichmäßig | gruppiert | vertauscht |
|---|---:|---:|---:|---:|
| Spur gelöscht | 79 | 72 | 76 | 76 |
| Zellen gelöscht | 20 | 20 | 20 | 20 |
| beide gelöscht | 20 | 20 | 20 | 20 |
| ohne Schreiben | 79 | 72 | 76 | 76 |
| sechs Schritte Pause | 28 | 29 | 25 | 23 |
| 24 Schritte Pause | 19 | 19 | 14 | 19 |

## Kann eine konstante Ausgangsvorliebe die Fehler erklären?

[Der Satz in Lean](https://github.com/SirGator/NERVA_Math/blob/0c767d8/docs/role-cycle.md)
liefert für die vier Entscheidungen pro Paar das exakte offene
Intervall aller rechnerisch zulässigen konstanten Verschiebungen der
Logitdifferenz. Der Diagnoseabstand ist null, Gleichstände scheitern.
Zur Auswertung werden die archivierten Dezimalzahlen auf ihre
ursprünglichen `f32` zurückgeführt und als rationale Zahlen verglichen.
Die Ausgaben und die Erfolgszahlen bleiben unverändert.

| Eingang | Paare mit nichtleerem Intervall /30 | davon je Graph | alle sechs gemeinsam lösbar /5 |
|---|---:|---|---:|
| ursprünglich | 15 | 3 3 3 3 3 | 0 |
| gleichmäßig | 10 | 3 2 1 1 3 | 0 |
| gruppiert | 9 | 1 2 3 2 1 | 0 |
| vertauscht | 11 | 2 1 4 1 3 | 0 |

Sogar für eine **je Paar** frei gewählte konstante Verschiebung
scheitern 15 der 30 neuen Paare des ursprünglichen Graphen an der
Anordnung der vier Logitunterschiede. Für eine gemeinsame Verschiebung
je Port müsste zusätzlich der Kreis A–F–C–B–E–D–A schließen. Die
übrigen sechs konkurrierenden Ports können die Auswahl weiter
erschweren. Eine Veränderung erlernter Zellparameter kann dagegen
die ganze zeitliche Dynamik verändern. Sie ist von dieser Grenze
nicht erfasst.

## Reproduktion

20 Graphen mit 48 Zellen und 400 Synapsen. Pro Lauf 2.040 Updates,
24.480 Ziele, 72.000 Übergänge. 34,44 CPU-Sekunden zusammen und
bis zu 32.476 KiB RSS je Prozess. 80 Exporte, alle 8.640
Generierungen mit den gemessenen Maxima konsistent, zusätzlich
0,43 CPU-Sekunden und bis zu 34.204 KiB. Die ursprüngliche Bedingung
reproduziert die vorherigen Exporte, alle Kontrollzweige und
Lernverläufe bis auf die Zeiten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_regions.py docs/benchmarks/dialog-roles/regions.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_regions.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

[Unabhängige Wiederholung mit anderen Paaren](dialog-roles-replication-protocol.md)
