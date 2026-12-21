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
