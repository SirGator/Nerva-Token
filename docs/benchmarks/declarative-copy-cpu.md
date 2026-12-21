# CPU-Vergleich für deklarative Token-Pläne

Der Kopierbenchmark misst denselben trainierten Token-Backbone
einmal über die native und einmal über die deklarative Auswertung.
Beide Pfade bewerten dieselben Zielpositionen und verwenden pro
Paar dieselben Gewichte und Retentionen. Der Lauf bricht bei
abweichendem Verlust, abweichender Trefferquote oder abweichender
Zielanzahl ab.

```bash
cargo run --release --locked --example memory_copy -- --declarative-profile 20
```

Der vorhandene Kopierdatensatz umfasst 81 Sequenzen mit je vier
Nutzsymbolen aus einem Alphabet der Größe drei. Je Verzögerung bleiben 54 Sequenzen
für das Training, 12 für Validierung und 15 für Test disjunkt.
Fünf Modell-Seeds und drei Verzögerungen wurden geprüft.
Pro Variante wurden 20 Batch-Updates auf dem Trainingssplit
durchgeführt. Der Startgraph stammt pro Seed aus demselben
Checkpoint. Der Mehrskalenspeicher ergänzt zwei trainierbare
Retentionen und 16 laufende Zustandswerte zu den 202
gezählten Parametern der Basisvariante.

Die CPU-Messung lief unter Linux im Release-Build auf einem
Ryzen 9 7900X. Pro Split wurde jeder Pfad einmal aufgewärmt
und danach fünfmal in wechselnder Reihenfolge gemessen.
Die Zeit umfasst die Auswertung des vollständigen Splits
einschließlich Präfix und Aufbau einer Session pro Sequenz.

| Verzögerung | Variante | Testverlust | Testtreffer | Native ms | Deklarative ms | Zeitfaktor |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | Basis | 1,128374 | 26,33 % | 0,462 | 0,553 | 1,192 |
| 0 | Mehrskalenspeicher | 1,133858 | 26,00 % | 0,473 | 0,584 | 1,235 |
| 16 | Basis | 1,129201 | 25,67 % | 1,371 | 1,624 | 1,190 |
| 16 | Mehrskalenspeicher | 1,129690 | 27,67 % | 1,400 | 1,690 | 1,207 |
| 64 | Basis | 1,129201 | 25,67 % | 4,079 | 4,807 | 1,178 |
| 64 | Mehrskalenspeicher | 1,128848 | 27,67 % | 4,177 | 5,007 | 1,191 |

Verlust und Trefferquote sind Mittelwerte über Seeds. Die Zeiten
sind Mediane der pro Seed gemessenen Mediane. Der Zeitfaktor ist
der Median der gepaarten Zeitverhältnisse. Alle 60 Zeilen mit
Auswertungsmetriken stimmten paarweise überein. Im Test erhöhte
der deklarative Pfad die CPU-Laufzeit um rund 18 bis 24 Prozent.
Der Mehrskalenspeicher zeigte bei 20 Updates keinen konsistenten
Vorteil beim Testverlust. Der Versuch erfasst einen kleinen
synthetischen Kopiertest. GPU-Laufzeiten und Sprachmodellqualität
liegen außerhalb dieser Messung.

[Rohdaten](declarative-copy-cpu.csv)

## Wiederverwendung des Plans im Batch

Derselbe Befehl misst jetzt zusätzlich
`evaluate_declarative_batch`. Diese Variante baut den Plan
einmal pro Split auf und öffnet für jede Sequenz eine frische
Session. Die Sequenzen laufen nacheinander. Alle drei Pfade
wurden pro Split einmal aufgewärmt und fünfmal mit rotierender
Reihenfolge gemessen. In allen 60 Gruppen stimmten Verlust,
Trefferquote und Zielanzahl über die drei Pfade überein.

| Verzögerung | Variante | Native ms | Plan pro Sequenz ms | Plan pro Batch ms | Zeitänderung zum Einzelplan |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | Basis | 0,465 | 0,552 | 0,550 | −0,36 % |
| 0 | Mehrskalenspeicher | 0,478 | 0,580 | 0,571 | −1,72 % |
| 16 | Basis | 1,385 | 1,627 | 1,648 | +1,05 % |
| 16 | Mehrskalenspeicher | 1,407 | 1,689 | 1,703 | +0,59 % |
| 64 | Basis | 4,127 | 4,825 | 4,908 | +1,43 % |
| 64 | Mehrskalenspeicher | 4,216 | 5,031 | 5,078 | +1,24 % |

Die Testzeiten sind Mediane über die fünf Seed-Mediane.
Für die Zeitänderung wurde das gepaarte Verhältnis pro Seed
gebildet und anschließend der Median genommen. Die
Wiederverwendung ergab in diesem CPU-Profil keinen
konsistenten Laufzeitgewinn. Die gemessenen Unterschiede zur
deklarativen Einzelverarbeitung blieben unter zwei Prozent.

[Rohdaten des Batch-Vergleichs](declarative-batch-copy-cpu.csv)

## Direkter Start am Replay-Punkt

Der Benchmark wurde mit NERVA `e4a48ea` und Token `d57854c`
erneut ausgeführt. Alle 60 Qualitätszeilen stimmen mit der
vorherigen Batch-Messung überein. Je Testgruppe lag die
deklarative Batch-Auswertung gegenüber dem früheren Lauf
im Median der Seed-Verhältnisse zwischen 1,76 und 5,04 Prozent
niedriger. Auch der native Pfad war um 0,62 bis 2,75 Prozent
schneller. Da die Framework-Versionen in getrennten Release-Läufen
gemessen wurden, lässt sich der Anteil des direkten Wiederanlaufs
an diesen Unterschieden daraus nicht isolieren.

[Rohdaten des Replay-Vergleichs](declarative-direct-replay-copy-cpu.csv)
