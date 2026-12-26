# H87 · Ressourcenbedarf bis zu einer Million Neuronen

**Der bestehende Fast-Pfad verarbeitet 79 Tokens auf einem Graphen
mit einer Million Neuronen und 16 Millionen Synapsen.** Der
Vorwärtslauf dauert 39,67 Sekunden einschließlich 316 Ticks und
der Auslese nach jedem Token. Der Modellaufbau samt Kalibrierung
dauert 128,77 Sekunden. Die Prozessspitze liegt bei 20,55 GiB RAM.
[Versuchsplan](h87-93-protocol.md) · [Rohdaten](h87-resources.tsv)

Der Ryzen 9 7900X führt jeden Lauf auf einem CPU-Kern aus. Ausgehend
von 10.000 Neuronen wächst die Prozessspitze bis zur Million
auf das 99-Fache und die Vorwärtszeit auf das 119-Fache. Die
Initialisierungszeit wächst auf das 499-Fache. Das sind beobachtete
Verhältnisse aus je einem Lauf pro Stufe auf einem parallel genutzten
Rechner. Die Million erreicht rund 1,99 Tokens pro Sekunde.
Die 316 Ticks umfassen 5,056 Milliarden Kantenbesuche beim
Vorwärtstransport und zusätzlich rund 592,3 Millionen lokale
Kantenaktualisierungen durch lokale Schreibereignisse.

In allen acht Vorwärtstests bleibt die maximale Aktivität an
Tokengrenzen unter 0,85. Bei der Million sind am Ende rund 0,38 %
der Spuren am betragsmäßigen Limit 0,9. Diese Beobachtung gilt
für die feste kurze Folge und die verwendete Initialisierung.

## Messwerte auf der CPU

Der technische Trainingsschritt über 16 Tokens gelingt auf allen
acht Stufen. Bei der Million dauert der Schritt **22,79 Sekunden**
und der Prozess erreicht **22,73 GiB RAM**. Die RMS-Endaktivität
derselben Folge verändert sich nach dem Schritt von 0,276391 auf
0,276058. Dieser Schritt trainiert auf die Aktivität am Ende der
Folge. Die Zeit enthält die Aufzeichnung des Zustandsverlaufs,
Backward und Optimierer. Modellaufbau und Diagnose liegen außerhalb
dieser Zeit, gehen aber in die Prozessspitze ein.

| Neuronen | Synapsen | Aufbau (s) | Vorwärts 79 Tokens (s) | Update 16 Tokens (s) | Vorwärts (GiB) | Training (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4.096 | 0,005 | 0,008 | 0,004 | 0,011 | 0,012 |
| 1.000 | 16.000 | 0,020 | 0,031 | 0,018 | 0,024 | 0,026 |
| 10.000 | 160.000 | 0,258 | 0,334 | 0,197 | 0,207 | 0,231 |
| 50.000 | 800.000 | 1,488 | 1,639 | 1,066 | 1,030 | 1,148 |
| 100.000 | 1.600.000 | 3,392 | 3,431 | 2,168 | 2,056 | 2,285 |
| 250.000 | 4.000.000 | 12,152 | 9,260 | 5,548 | 5,139 | 5,709 |
| 500.000 | 8.000.000 | 38,265 | 19,127 | 11,705 | 10,275 | 11,420 |
| 1.000.000 | 16.000.000 | 128,768 | 39,674 | 22,793 | 20,548 | 22,732 |

![Logarithmische Diagramme für Laufzeiten und Prozessspitzen der acht Größenstufen](h87-resources.png)

## Was im Speicher liegt

Die Prozessspitze enthält die während Aufbau und Kalibrierung benötigten
Graphkopien, die ausführbaren Puffersätze und temporäre Daten. Beim
Vorwärtslauf kommen der Rasterzustand, die Eingabepulse, der lokale
Schreibzustand und die Auslese hinzu. Die Rechnung mit 32 Byte je
Synapse und 64 Byte je Neuron ergibt zwar 576 MB für diese angenommenen
Bauteile. Der gemessene Prozess enthält wesentlich mehr Speicher als
diese beiden Summanden. Die RTX 3060 war an diesen Läufen unbeteiligt.
RAM und VRAM bleiben getrennte Budgets.

Der jetzige Fast-Backward legt nach jedem Tick die vollständige Spur,
die neuronale Aktivität und den Index der letzten Freigabe ab. Bei
`E` Kanten, `N` Neuronen und `T` Ticks belegen diese drei Felder auf
diesem 64-Bit-System zusammen `(T + 1) × (4E + 12N)` Byte. Der Index
braucht acht Byte. Die Rechnung umfasst den Startzustand und lässt
Vektor-Metadaten, Gradienten, Graph und Optimierer aus.

| Folgenlänge bei 1.000.000 Neuronen | Ticks | Nur die drei gespeicherten Zustandsfelder |
|---|---:|---:|
| 16 Tokens | 64 | 4,60 GiB |
| 79 Tokens | 316 | 22,44 GiB |
| 1.040 Tokens | 4.160 | 294,52 GiB |

Die letzten beiden Zeilen sind Speicherrechnungen. Der gemessene
Optimiererschritt verwendet 16 Tokens. Für lange Folgen ist die
Speicherung dieser Zustände ein eigener Kostenpunkt neben den
Graphstrukturen. Die Leistungswerte der Million beziehen sich auf die
feste Eingabefolge und den technischen Trainingsschritt mit
Aktivitätsverlust. Die freie Fortsetzung auf Testgeschichten wird
gesondert gemessen.

## Reproduktion

Mit dem Framework `../NERVA` auf Stand `e12bd0c` aus dem
Stammverzeichnis des Token-Repositories ausführen. Die Messung
verwendet Rust 1.101.0, Python 3.14 und Linux. Der Plot benötigt Matplotlib.

```bash
cargo build --locked --release --example neuron_scale
mkdir -p target/h87
python3 -B docs/benchmarks/tools/h87_resources.py forward >target/h87/forward.tsv
python3 -B docs/benchmarks/tools/h87_resources.py train >target/h87/train.tsv
```

Die Dateien enthalten je eine Zeile pro Größe. Die zweite TSV hat
dieselbe Kopfzeile. Die archivierten Laufzeiten und Speicherwerte
variieren mit Belegung und Rechner. Für die Abbildung aus den archivierten
Daten ausführen.

```bash
python3 -B docs/benchmarks/tools/h87_plot_resources.py
```
