# RMS-Routing für mehrskaligen Token-Kontext

Der Benchmark vergleicht denselben eingefrorenen Backbone ohne
Zusatzspeicher, mit ständig aktivem State-Space-Speicher und mit
RMS-geroutetem State-Space-Speicher. In der gerouteten Variante
aktualisiert jeder Token mit Feature-RMS mindestens auf Höhe der
Schwelle den Speicher. Bei einem niedrigeren RMS wird das
Backbone-Feature durchgereicht und die Speicherbank bleibt stehen.

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-routed
```

Die RMS-Schwelle ist der Median der Backbone-Feature-RMS über
alle Eingabetokens der Trainingssequenzen nach dem Training,
einschließlich Präfix. Sie wird pro Seed und Verzögerung bestimmt.
Validierungs- und Testdaten gehen in die Kalibrierung nicht ein.
Alle Varianten verwenden denselben Backbone nach 20 Batch-Updates.
Die beiden Speichervarianten halten je 32 FP32-Kontextwerte.
Die fünf Seeds und disjunkten Splits mit 54 Trainings-, 12
Validierungs- und 15 Testsequenzen stammen aus der
[Kontextablation](declarative-context-ablation.md).

| Verzögerung | Kontext | Testverlust | Testtreffer | Speicherroute | Callbacks pro Token | CPU ms pro Testsplit |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | Backbone | 1,128374 | 26,33 % | — | 2,000 | 0,533 |
| 0 | State-Space | 1,123572 | 26,33 % | immer | 4,000 | 0,554 |
| 0 | Geroutet | 1,127295 | 26,33 % | 50,33 % | 4,007 | 0,548 |
| 16 | Backbone | 1,129201 | 25,67 % | — | 2,000 | 1,578 |
| 16 | State-Space | 1,125505 | 26,33 % | immer | 4,000 | 1,652 |
| 16 | Geroutet | 1,129430 | 25,67 % | 29,72 % | 3,594 | 1,611 |
| 64 | Backbone | 1,129201 | 25,67 % | — | 2,000 | 4,717 |
| 64 | State-Space | 1,124986 | 26,33 % | immer | 4,000 | 4,909 |
| 64 | Geroutet | 1,129489 | 25,67 % | 21,46 % | 3,429 | 4,756 |

Verlust und Trefferquote sind Mittelwerte über Seeds. Die
Routenanteile und Callback-Mittelwerte zählen auch Tokens im
unbewerteten Präfix. Die Zeiten sind Mediane der pro Seed
gemessenen Mediane aus fünf Auswertungen im Release-Build auf
einem Ryzen 9 7900X. Die Laufzeitmessung verwendet den
unprofilierten Batch-Pfad. Ein separater Durchlauf erhebt
Callback- und Knotenzähler und prüft auf identische Scores.

Die geroutete Variante spart in diesem Versuch bei Verzögerung
16 und 64 rund 10 und 14 Prozent der Plan-Callbacks gegenüber
dem ständig aktiven Speicher. Bei Verzögerung 0 gleicht die
zusätzliche Entscheidung die gesparten Speicheraufrufe ungefähr
aus. Der ständig aktive Speicher erzielt bei allen Verzögerungen
einen geringeren Testverlust. Callback-Zahlen erfassen keine
Rechenarbeit innerhalb registrierter Funktionen.

[Rohdaten](declarative-context-routed.csv)
