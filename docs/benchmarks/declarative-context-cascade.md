# Kontextkaskaden bei gleichem Zustandsspeicher

Zwei kleinere Speicher werden in beiden Reihenfolgen auf einem
eingefrorenen NERVA-Token-Backbone verglichen. Jede Kaskade hält
insgesamt 32 FP32-Kontextwerte. Ihre beiden Stufen belegen
je 16 Werte und laufen zusätzlich als Einzelkontrollen.
Die Referenzen aus der vorherigen Ablation bleiben im Experiment.

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-cascade
```

Der kleine State-Space-Speicher verwendet die Retentionen 0,75
und 0,99. Der kleine assoziative Speicher verwendet
Delta-Schreibweise, Retention 0,9 und zwei Schlüsselkomponenten
aus Viererblöcken für acht Wertkomponenten. Jede Stufe mischt
ihre Ausgabe mit Faktor 0,35 ein. Der zweite Mechanismus
verarbeitet das Ergebnis der ersten Stufe. Die Reihenfolge
ist die einzige Konfigurationsänderung zwischen den Kaskaden.

Je Seed und Verzögerung erhält der Backbone dieselben 20
Trainingsupdates aus 54 Trainingssequenzen. Die 12 Validierungs-
und 15 Testsequenzen sind disjunkt zum Training und zueinander.
Alle acht Varianten verwenden dieselben 202 gezählten
Modellparameter. Alle Auswertungen starten je Sequenz eine frische
Session. Fünf Seeds, drei Verzögerungen und zwei Splits ergeben
240 Ergebniszeilen. Die Kriterien der vier Referenzvarianten
stimmten mit der vorherigen Ablation überein.

| Verzögerung | Kontext | Testverlust | Testtreffer | CPU ms pro Testsplit |
| ---: | :--- | ---: | ---: | ---: |
| 0 | State-Space, 32 Werte | 1,123572 | 26,33 % | 0,554 |
| 0 | State-Space → assoziativ | 1,129461 | 27,00 % | 0,595 |
| 0 | Assoziativ → State-Space | 1,130666 | 27,33 % | 0,591 |
| 16 | State-Space, 32 Werte | 1,125505 | 26,33 % | 1,635 |
| 16 | State-Space → assoziativ | 1,129172 | 26,67 % | 1,761 |
| 16 | Assoziativ → State-Space | 1,129447 | 26,67 % | 1,751 |
| 64 | State-Space, 32 Werte | 1,124986 | 26,33 % | 4,881 |
| 64 | State-Space → assoziativ | 1,127101 | 26,67 % | 5,248 |
| 64 | Assoziativ → State-Space | 1,127396 | 26,00 % | 5,232 |

Verlust und Trefferquote sind Mittelwerte über Seeds. Die Zeiten
sind Mediane der pro Seed erhobenen Mediane aus fünf Auswertungen
nach Aufwärmlauf, im Release-Build auf einem Ryzen 9 7900X.
Die Rohdaten enthalten auch die Referenzen und Halbgrößenkontrollen.

Die Reihenfolge State-Space → assoziativ erzielte bei allen
Verzögerungen einen niedrigeren mittleren Verlust als die
umgekehrte Reihenfolge. Der einzelne State-Space-Speicher
erzielte durchgehend einen niedrigeren Verlust als beide
Kaskaden und war schneller. Einzelne Kaskaden erreichten
eine etwas höhere Trefferquote. Alle Kontexte waren fest
konfiguriert und wurden erst zur Inferenz zugeschaltet.

[Rohdaten](declarative-context-cascade.csv)

## Parallele Mischung

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-parallel
```

Der zusätzliche Parallelplan verwendet dieselben beiden
16-Werte-Speicher wie die Kaskaden. Beide Zweige lesen je
Token denselben Feature-Vektor. Ihre Ausgaben werden
mit gleichen Gewichten gemischt. Das Gesamtbudget bleibt
bei 32 persistenten FP32-Kontextwerten. Die übrigen acht
Konfigurationen wurden im selben Lauf erneut gemessen.
Ihre Qualitätswerte stimmten mit der Kaskadenablation
überein. Das Protokoll enthält 270 Ergebniszeilen.

| Verzögerung | Kontext | Testverlust | Testtreffer | CPU ms pro Testsplit |
| ---: | :--- | ---: | ---: | ---: |
| 0 | State-Space, 32 Werte | 1,123572 | 26,33 % | 0,555 |
| 0 | State-Space → assoziativ | 1,129461 | 27,00 % | 0,593 |
| 0 | Assoziativ → State-Space | 1,130666 | 27,33 % | 0,593 |
| 0 | Parallel | 1,127864 | 26,00 % | 0,596 |
| 16 | State-Space, 32 Werte | 1,125505 | 26,33 % | 1,643 |
| 16 | State-Space → assoziativ | 1,129172 | 26,67 % | 1,771 |
| 16 | Assoziativ → State-Space | 1,129447 | 26,67 % | 1,771 |
| 16 | Parallel | 1,128246 | 25,67 % | 1,776 |
| 64 | State-Space, 32 Werte | 1,124986 | 26,33 % | 4,923 |
| 64 | State-Space → assoziativ | 1,127101 | 26,67 % | 5,260 |
| 64 | Assoziativ → State-Space | 1,127396 | 26,00 % | 5,266 |
| 64 | Parallel | 1,127484 | 26,00 % | 5,287 |

Die parallele Mischung hatte bei Verzögerung 0 und 16 den
niedrigsten Testverlust der zusammengesetzten Varianten,
bei Verzögerung 64 den höchsten. In allen drei Fällen
erzielte State-Space allein einen kleineren Testverlust
und kürzere Laufzeit. Der CPU-Interpreter führt die
Fork-Arme logisch getrennt und seriell aus. Die Messung
erfasst daher den Aufwand der Komposition auf der CPU.

[Rohdaten des Parallelvergleichs](declarative-context-parallel.csv)
