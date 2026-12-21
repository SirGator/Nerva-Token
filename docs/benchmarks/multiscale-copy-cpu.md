# CPU-Profil der trainierten Delayed-Copy-Readouts

```sh
cargo run --locked --release --example memory_copy -- --profile
```

Der Profilmodus verwendet die sechs Kandidaten aus der
[Readout-Suche](multiscale-copy-search.md) mit denselben fünf Seeds,
Datensplits und 20 Trainingsupdates. Die Trainingszeit erfasst die
20 Updates ohne Modellaufbau, Laden des initialen Zustands und
Auswertung. Für die Inferenz dient ausschließlich der Validierungssplit.
Auf einen Aufwärmdurchlauf folgen drei gemessene Durchläufe. Vor
jeder Folge wird die Sitzung neu initialisiert. Die Zeitmessung
umfasst vollständige Token-Forward-Aufrufe einschließlich
Backbone, Speicher und Vokabular-Kopf. Sitzungserzeugung und
Reset liegen außerhalb der Token-Zeitmessung. Der Durchsatz
ergibt sich aus der Summe der gemessenen Token-Zeiten.

Gemessen im Release-Build auf einem AMD Ryzen 9 7900X mit NERVA
`3ffbd42` und NERVA Token `8daad95`. Die Zeitmessung ist ein
Lauf auf einem Host mit der festen Reihenfolge des Suchraums.
Sie bleibt außerhalb der bestehenden Pareto-Auswahl.
Die [Einzelwerte](multiscale-copy-cpu.csv) enthalten fünf Messreihen
pro Kandidat mit je 2.592 gemessenen Token-Aufrufen.

| Variante | Training pro Seed, ms | Tokens/s | p50, ns | p95, ns |
| --- | ---: | ---: | ---: | ---: |
| Standard-Readout | 1018,4 | 261842 | 3800 | 3850 |
| Eine kurze Retention | 955,3 | 258078 | 3860 | 3900 |
| Eine lange Retention | 961,4 | 257949 | 3860 | 3900 |
| Zwei Retentionen | 958,3 | 255461 | 3870 | 3930 |
| Zwei Retentionen, niedriger Mischanteil | 956,8 | 256626 | 3879 | 3930 |
| Zwei Retentionen, hoher Mischanteil | 955,6 | 257506 | 3870 | 3910 |

Die Tabelle zeigt je Spalte den Median der fünf Seed-Messwerte.
Die aktive Speicherintegration erreichte in diesem Lauf einen um
etwa 1,4 bis 2,4 Prozent niedrigeren Inferenzdurchsatz. Aus der
Trainingszeit in fester Reihenfolge lässt sich kein belastbarer
Geschwindigkeitsvorteil ableiten. Wiederholungen mit randomisierter
Messreihenfolge und der gesamte Speicherbedarf
bleiben offen.

Das [gepaarte CPU- und CUDA-Profil](multiscale-copy-cuda.md) vergleicht dieselben trainierten Replikate.
