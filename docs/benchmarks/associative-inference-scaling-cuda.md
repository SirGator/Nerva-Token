# Skalierung assoziativer Token-Inferenz auf CPU und CUDA

```sh
cargo run --locked --release --features cuda --example memory_copy -- --associative-scaling-cuda
```

Der Versuch misst vier Backbone-Größen bei vier Schichten, vier
ausgehenden Kanten pro Neuron und vier internen Schritten pro Token.
Für jede Größe und jeden der fünf Seeds verwenden alle Varianten
denselben initialisierten Checkpoint. Der Lauf findet ohne Training
statt. Der diagonale und beide assoziativen Readouts verwenden
Retention 0,90 und Kontextanteil 0,35. Die Basisvariante hat keinen
Kontextspeicher.

CPU und CUDA führen dieselben zwölf Validierungssequenzen aus der
Kopieraufgabe mit Verzögerung 64 aus. Gemessen wird jeweils eine
aktive Sequenz. Nach einem Aufwärmdurchlauf misst der Benchmark
drei Wiederholungen und sammelt pro Backend 2.592 Token-Laufzeiten.
Erfasst wird die gesamte `forward`-Ausführung. Sitzungsstart und
Backend-Wechsel liegen außerhalb der Zeitmessung. CUDA verwendet
die kompakte Synapsenaggregation auf einer GeForce RTX 3060.
Der Kontextspeicher bleibt auf dem Ryzen 9 7900X. Die
Benchmark-Reihenfolge der Backends variiert mit dem Seed.

Die [Rohdaten](associative-inference-scaling-cuda.csv) enthalten
Durchsatz, p50 und p95 pro Seed, Backend und Readout. Ein
separater Durchlauf vergleicht alle Logits der zwölf Sequenzen.
Die Tabelle zeigt Durchsatzmediane über die fünf Seeds.

| Neuronen | Readout | Kontextskalare | CPU Token/s | CUDA Token/s | CPU p95 (µs) | CUDA p95 (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | baseline | 0 | 255.911 | 25.197 | 4,0 | 51,8 |
| 32 | diagonal | 8 | 250.458 | 24.971 | 4,1 | 52,1 |
| 32 | additive | 64 | 237.391 | 24.851 | 4,4 | 52,2 |
| 32 | delta | 64 | 237.373 | 24.815 | 4,3 | 52,2 |
| 128 | baseline | 0 | 69.494 | 19.367 | 14,4 | 59,5 |
| 128 | diagonal | 32 | 68.241 | 19.349 | 14,8 | 59,6 |
| 128 | additive | 1.024 | 58.582 | 18.313 | 17,1 | 62,4 |
| 128 | delta | 1.024 | 57.923 | 18.250 | 17,4 | 62,4 |
| 512 | baseline | 0 | 17.358 | 10.174 | 60,6 | 106,9 |
| 512 | diagonal | 128 | 17.240 | 10.017 | 61,0 | 108,7 |
| 512 | additive | 16.384 | 10.448 | 7.379 | 99,2 | 144,2 |
| 512 | delta | 16.384 | 9.674 | 6.980 | 106,4 | 152,0 |
| 1024 | baseline | 0 | 8.664 | 5.860 | 118,8 | 176,4 |
| 1024 | diagonal | 256 | 8.581 | 5.799 | 119,9 | 178,1 |
| 1024 | additive | 65.536 | 3.705 | 3.094 | 273,2 | 332,0 |
| 1024 | delta | 65.536 | 3.309 | 2.806 | 305,8 | 363,5 |

In allen 16 gepaarten Durchsatzmedianen liegt die CPU vorn.
Die maximale absolute Logit-Abweichung liegt bei
4,768 × 10⁻⁶. Der Durchsatz fällt beim assoziativen
Speicher mit wachsender Readout-Breite stärker als bei der
Basisvariante. Bei 1.024 Neuronen enthält der assoziative
Speicher 65.536 Skalare. Die Messung schließt auch den
Backbone und die Transfers ein. Die Readout-Kosten wurden
nicht separat gemessen.
