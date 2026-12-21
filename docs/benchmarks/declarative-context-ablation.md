# Deklarative Kontextablationsstudie

Ein kontinuierlicher NERVA-Token-Backbone wurde pro Seed und
Verzögerung einmal für die Kopieraufgabe trainiert. Danach
wurden Backbone allein, diagonaler State-Space-Speicher,
assoziativer Speicher und Fenster-Attention über denselben
deklarativen Batch-Pfad auf dem eingefrorenen Modell bewertet.
Die Kontextmechanismen wurden für diese Ablation erst zur
Inferenz zugeschaltet. Ihre Einstellungen sind vorab festgelegt.

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-ablation
```

Der Versuch nutzt fünf Modell-Seeds, Verzögerungen von 0, 16
und 64 Tokens, dieselben 20 Trainingsupdates je Backbone und
disjunkte Splits mit 54 Trainings-, 12 Validierungs- und 15
Testsequenzen. Alle Pfade verwenden dieselben 202 gezählten
Modellparameter. Die drei Zusatzspeicher halten jeweils 32
FP32-Kontextwerte. Das Budget zählt nur gespeicherte numerische
Kontextwerte, während Zustand des Backbones, temporäre
Arbeitsdaten und Verwaltungsfelder außerhalb dieses Budgets
liegen.

| Kontext | Konfiguration |
| --- | --- |
| State-Space | Vier Retentionen 0,5, 0,75, 0,9 und 0,99 mit je acht Werten |
| Assoziativ | Delta-Schreibregel, Retention 0,9 und gemittelte Schlüssel aus Zweierblöcken |
| Attention | Zwei KV-Zeilen, dichte Auswahl, ohne RoPE |

Die Zusatzspeicher verwenden alle einen Mischfaktor von 0,35.
Es gab keine Auswahl nach Validierungs- oder Testverlust.
Die Messung lief im Release-Build auf einem Ryzen 9 7900X.
Die Reihenfolge der Varianten rotiert pro Seed. Die CPU-Zeit
umfasst den Planaufbau und den kompletten Split. Pro Zeile
folgten auf einen Aufwärmlauf fünf wiederholte Messungen.
Der Lauf prüfte dabei die Wiederholbarkeit von Verlust und
Trefferzahl.

| Verzögerung | Kontext | Testverlust | Testtreffer | CPU ms pro Testsplit |
| ---: | :--- | ---: | ---: | ---: |
| 0 | Backbone | 1,128374 | 26,33 % | 0,532 |
| 0 | State-Space | 1,123572 | 26,33 % | 0,557 |
| 0 | Assoziativ | 1,127373 | 26,00 % | 0,581 |
| 0 | Attention | 1,126153 | 25,67 % | 0,584 |
| 16 | Backbone | 1,129201 | 25,67 % | 1,583 |
| 16 | State-Space | 1,125505 | 26,33 % | 1,653 |
| 16 | Assoziativ | 1,129473 | 25,67 % | 1,726 |
| 16 | Attention | 1,127854 | 25,67 % | 1,728 |
| 64 | Backbone | 1,129201 | 25,67 % | 4,732 |
| 64 | State-Space | 1,124986 | 26,33 % | 4,925 |
| 64 | Assoziativ | 1,129663 | 26,00 % | 5,131 |
| 64 | Attention | 1,127854 | 25,67 % | 5,152 |

Verlust und Trefferquote sind Mittelwerte über Seeds. Die
Laufzeit ist der Median der fünf Seed-Mediane. Die getestete
State-Space-Konfiguration erzielte einen kleineren mittleren
Testverlust bei allen drei Verzögerungen. Die Trefferquoten
aller Varianten blieben zwischen 25,67 und 26,33 Prozent.
Das Ergebnis beschreibt das Zuschalten dieser konkreten
Kontexte auf einem gemeinsam trainierten Backbone.
Gemeinsam mit dem Backbone trainierte Kontextarchitekturen
und GPU-Ausführung waren außerhalb dieses Versuchs.

[Rohdaten](declarative-context-ablation.csv)
