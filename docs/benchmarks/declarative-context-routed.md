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

## Weiches Gate und feste Mischung

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-gates
```

Der Folgeversuch ergänzt die drei Referenzpfade um zwei
Mischungen mit ständig aktualisiertem State-Space-Speicher.
Beim weichen Gate ist das Zentrum derselbe Trainingsmedian
wie für die harte Schwelle. Die Sigmoid-Breite entspricht
dem halben Interquartilsabstand der Trainings-RMS-Werte
mit `f32::EPSILON` als Untergrenze. Die feste Mischung
verwendet ein Gewicht von 0,5. Beide Varianten interpolieren
zwischen Backbone-Ausgabe und der bestehenden
State-Space-Ausgabe mit Mischfaktor 0,35. Die Parameter-
und Zustandsspeicherbudgets sind für alle Varianten mit
Speicher gleich.

| Verzögerung | Variante | Testverlust | Testtreffer | Callbacks pro Token | CPU ms pro Testsplit |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | Immer aktiv | 1,123572 | 26,33 % | 4,000 | 0,555 |
| 0 | Hart | 1,127295 | 26,33 % | 4,007 | 0,546 |
| 0 | Weich | 1,125954 | 26,33 % | 6,000 | 0,572 |
| 0 | Fest | 1,125681 | 26,33 % | 5,000 | 0,558 |
| 16 | Immer aktiv | 1,125505 | 26,33 % | 4,000 | 1,634 |
| 16 | Hart | 1,129430 | 25,67 % | 3,594 | 1,592 |
| 16 | Weich | 1,128621 | 26,00 % | 6,000 | 1,683 |
| 16 | Fest | 1,127149 | 25,67 % | 5,000 | 1,654 |
| 64 | Immer aktiv | 1,124986 | 26,33 % | 4,000 | 4,912 |
| 64 | Hart | 1,129489 | 25,67 % | 3,429 | 4,742 |
| 64 | Weich | 1,128720 | 26,00 % | 6,000 | 5,049 |
| 64 | Fest | 1,126895 | 26,00 % | 5,000 | 4,944 |

Die 90 Qualitätszeilen der bisherigen Referenzen wurden
reproduziert. Das weiche Gate erzielte in allen drei
Verzögerungsgruppen einen kleineren mittleren Verlust als
die harte Route. Seine Trefferquote lag gleichauf oder leicht
darüber. Die feste Mischung erzielte durchgehend einen kleineren
Verlust und geringere CPU-Zeiten als das weiche Gate. Der
ständig aktive Speicher blieb beim Testverlust vorn. Die
Aussage betrifft die gewählten, nachträglich eingesetzten
Gate-Konfigurationen. Gate-Parameter wurden nicht trainiert.

[Rohdaten des Gate-Vergleichs](declarative-context-gates.csv)

## Trainiertes weiches Gate

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-fitted-gate
```

Der Folgeversuch startet das trainierbare Gate bei denselben
kalibrierten Werten wie das feste weiche Gate. Danach erfolgen
20 zusätzliche SGD-Updates mit Schrittweite 0,1. Die
Segmentgröße für die Rekonstruktion beträgt 16. Der zulässige
Zentrumsbereich reicht von null bis zum Trainingsmedian plus vier
initiale Breiten. Die Breite bleibt zwischen einem Viertel und
dem Vierfachen ihres Startwerts. Backbone, Vokabularkopf und
Speicherretentionen bleiben unverändert. Zwei zusätzliche
skalare Parameter werden für das trainierte Gate gezählt.
Validierung und Test werden erst nach dem Fit ausgewertet.

| Verzögerung | Weich, kalibriert | Weich, trainiert | Feste Mischung | Immer aktiv | Test-Seeds mit Verbesserung |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,125954 | 1,126048 | 1,125681 | 1,123572 | 1 von 5 |
| 16 | 1,128621 | 1,128668 | 1,127149 | 1,125505 | 3 von 5 |
| 64 | 1,128720 | 1,128687 | 1,126895 | 1,124986 | 3 von 5 |

Die Tabelle zeigt den mittleren Testverlust. Die letzte Spalte
vergleicht trainiertes und kalibriertes weiches Gate beim
gleichen Seed. Der Trainingsverlust sank in allen 15 Läufen.
Im Mittel sank er je Verzögerung um rund 0,00011 bis 0,00014.
Der mittlere Testverlust verbesserte sich nur bei Verzögerung
64, um rund 0,00003. Die mittlere Testtrefferquote änderte
sich durch den Fit bei keiner Verzögerung. Feste Mischung und
ständig aktiver Speicher erzielten weiterhin den niedrigeren
mittleren Testverlust. Der zusätzliche Fit benötigte im
Median je Verzögerung rund 46, 134 und 394 ms auf der CPU.
Die Qualitätswerte der 180 Ergebniszeilen stimmten über zwei
vollständige Läufe überein.

[Rohdaten des zweiten Laufs](declarative-context-fitted.csv)
