# CPU und CUDA im gepaarten Token-Readout-Profil

```sh
cargo run --locked --release --features cuda --example memory_copy -- --profile-cuda
```

Der Profilmodus trainiert jeden der sechs Delayed-Copy-Kandidaten für
jeden der fünf Seeds einmal auf der CPU. Danach führt dasselbe Modell
mit denselben Retentionen den Validierungssplit auf der CPU und mit
dem kompakten CUDA-Synapsenkern aus. Die Reihenfolge der beiden
Backends wechselt zwischen Seeds. Je Backend folgt auf einen
Aufwärmdurchlauf die Messung von 2.592 einzelnen Token-Aufrufen.
Sitzungsaufbau und Reset liegen außerhalb der Token-Zeitmessung.
Der mehrskalige Speicher und der Vokabular-Kopf laufen in beiden
Fällen auf dem Host.

Der Benchmark prüft zusätzlich die maximale absolute Abweichung
aller Logits der ersten Validierungsfolge des jeweiligen Seeds.
Die gepaarte CPU-Messung dient als Referenz für diesen Lauf.

Gemessen im Release-Build mit NERVA `6d74e2c` und NERVA Token
`7e43188` auf AMD Ryzen 9 7900X und GeForce RTX 3060.
Die [Einzelwerte](multiscale-copy-cuda.csv) dokumentieren
Durchsatz, p50, p95 und Logit-Abweichung.

| Variante | CPU Tokens/s | CUDA Tokens/s | CPU p50, µs | CUDA p50, µs |
| --- | ---: | ---: | ---: | ---: |
| Standard-Readout | 261209 | 25125 | 3,77 | 37,87 |
| Eine kurze Retention | 257062 | 24957 | 3,83 | 38,18 |
| Eine lange Retention | 260117 | 25019 | 3,81 | 37,99 |
| Zwei Retentionen | 255061 | 25077 | 3,86 | 38,06 |
| Zwei Retentionen, niedriger Mischanteil | 256722 | 25114 | 3,86 | 37,90 |
| Zwei Retentionen, hoher Mischanteil | 256191 | 24997 | 3,87 | 38,18 |

Die Tabelle zeigt je Spalte den Median der fünf Seed-Messwerte.
Die größte beobachtete absolute Logit-Abweichung betrug
0,000000715. Für diesen 32-Neuronen-Backbone im seriellen
Einzel-Token-Pfad war der CPU-Durchsatz ungefähr zehnmal so hoch.
Das Profil erfasst weder gepackte CUDA-Batches noch einen
gerätebasierten mehrskaligen Speicher.
