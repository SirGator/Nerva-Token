# Mehrskaliger Kontext im Token-Readout

`TokenModel::memory_session` ergänzt die Ausgabe des gemeinsamen
NERVA-Backbones um den diagonalen State-Space-Speicher aus dem Framework.
Nach jedem Token mischt die Sitzung den Mittelwert der aktualisierten
Skalen mit den aktuellen Readout-Features. Der vorhandene
Vokabular-Kopf erzeugt daraus die Logits. Der Zustand hält pro
Skala und Feature einen `f32`-Wert. Reset setzt Speicher und
Backbone zurück. `greedy_with_memory` und `evaluate_with_memory`
verwenden dieselbe sitzungsgebundene Verarbeitung.

## Vergleich auf getrennten Satzgruppen

```sh
cargo run --locked --release --example memory_readout
```

Der Versuch trainiert pro Seed exakt einen Backbone mit dem
Standard-Readout für 40 Updates. Beide Auswertungen verwenden
denselben danach eingefrorenen Backbone und Vokabular-Kopf. Das
Vokabular stammt aus den Trainingssätzen. Vier Trainingssätze,
zwei Validierungssätze und zwei Testsätze teilen Wörter, ihre
vollständigen Sätze sind disjunkt. Jeder Auswertungssatz beginnt
mit zurückgesetztem Zustand. Der mehrskalige Readout verwendet die
vorab festgelegten Retentionen 0,25 und 0,75 sowie einen Mischanteil
von 0,35. Die beiden Auswertungen haben gleich viele trainierte
Parameter. Die Speicherlösung hat zusätzlichen Zustands- und
Rechenaufwand bei der Inferenz.

Gemessen mit NERVA `273e3c6` und NERVA Token `9c34c1e` auf CPU.
Die [Einzelwerte](multiscale-readout.csv) enthalten fünf gepaarte
Seeds und jeweils 26 Vorhersagen pro Validierungs- und Testsplit.

| Split | Standard-Readout | Mehrskaliger Readout |
| --- | ---: | ---: |
| Validierung | 1,9688 | 2,0362 |
| Test | 2,0321 | 2,0766 |

Der mittlere Verlust stieg auf dem Testsplit um 0,0445 und auf dem
Validierungssplit um 0,0674. Die Änderung hatte bei allen fünf Seeds
in beiden Splits dasselbe Vorzeichen. Dieser Versuch misst einen
festen Zusatz zur Inferenz auf einem kleinen Korpus. Ein gemeinsam
mit dem Speicher trainierter Kopf und Aufgaben mit längeren
Abhängigkeiten sind offene Vergleiche.

## Anpassung des Vokabular-Kopfs und der Retentionen

```sh
cargo run --locked --release --example memory_readout -- --fit
```

Der zweite Versuch verwendet dieselben fünf Seeds, Datensplits und
40 Backbone-Updates. Von diesem gemeinsamen Stand aus erhält jede
Variante 20 weitere Head-Updates mit AdamW auf den Trainingssätzen.
Die Speicher-Variante trainiert zusätzlich die zwei Retentionen per
SGD mit Lernrate 0,1. Das Framework-Tape propagiert die Signale
innerhalb jedes Satzes durch den Speicher. Die Einbettungen und der
Backbone sind für beide Varianten in diesem Abschnitt eingefroren.
Der Mischanteil bleibt 0,35 und die Retentionen starten bei 0,25
und 0,75. Der Auswertungsplan wählt keine Konfiguration anhand
des Testverlusts.

Gemessen mit NERVA `d07c42c` und NERVA Token `3b2a623` auf CPU.
Die [Einzelwerte](multiscale-readout-fitted.csv) dokumentieren auch
die gelernten Retentionen.

| Split | Standard-Readout angepasst | Mehrskaliger Readout angepasst |
| --- | ---: | ---: |
| Validierung | 1,7407 | 1,7850 |
| Test | 1,7818 | 1,8339 |

Beide Varianten verbesserten sich gegenüber ihrer jeweiligen
Ausgangskonfiguration. Der mehrskalige Readout blieb bei jedem Seed
in beiden Splits hinter dem gleich lange nachtrainierten
Standard-Readout. Auf dem Testsplit betrug der mittlere Abstand
0,0520. Das Experiment identifiziert damit auf diesem kleinen Korpus
keinen Vorteil für die Speicher-Variante. Gemeinsames Training mit
dem Backbone und Aufgaben mit längeren Abhängigkeiten bleiben offen.
