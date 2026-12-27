# H97 · Gradienten früherer Freigaben mit konstantem Zusatzspeicher

Die [Fast-Rückwärtsrechnung](../../src/model/fast_training.rs) hält jetzt
zwei Zeilen für die Aktivitätsgradienten vor. Je Quelle speichert sie
zusätzlich einen früheren Zeitpunkt und den dazugehörigen Gradienten.
Bei 512 Tokens sinkt die gesamte erfasste Puffernutzlast dadurch um
**26,8 %**.

## Warum ein früherer Zeitpunkt genügt

Jede Freigabe einer Quelle liest deren Zustand bei der unmittelbar
vorhergehenden Freigabe. Bei den Freigaben 4, 12 und 16 laufen die
Beiträge beim Rückwärtsrechnen zuerst von 16 zu 12. Erst nachdem der
Beitrag für 12 übernommen wurde, entsteht der Beitrag für 4. Damit
bleibt pro Quelle höchstens ein Verweis offen. Die gleichzeitig
betroffenen Nachbarzellen können je eigene offene Verweise halten.

Fällt der frühere Zeitpunkt auf eine überwachte Tokengrenze, beginnt
die Summe mit dem dortigen Zielgradienten. Danach folgen die Beiträge
der ausgehenden Kanten in derselben Reihenfolge wie bisher. Die Reihenfolge
ist für Rundungsfälle in FP32 relevant. Die vereinfachte Speicherung
setzt voraus, dass jede Freigabe genau auf ihren direkten Vorgänger
verweist.

## Speicherprofil

Das [H95-Profil](h95-memory.md) lief vor und nach der Umstellung auf
128 Zellen, 2.048 Kanten und 2.048 Ticks. Die Zahlen erfassen die
Nutzlast der Aufzeichnung und der Rückwärtsrechnung. Modell, Batch,
Eingaben, Auslesegradienten und Verwaltungsdaten bleiben ausgeklammert.

| Puffer | Bisher in Bytes | Jetzt in Bytes |
|---|---:|---:|
| Aktivitätsgradienten einschließlich offener Verweise | 1.049.088 | 2.048 |
| Alle Puffer mit blockweiser Spurrekonstruktion | 3.901.440 | 2.854.400 |
| Alle Puffer mit vollständiger Spur | 19.941.376 | 18.894.336 |

Bei N Zellen und T Ticks benötigen die Aktivitätsgradienten jetzt
`16 × N` Bytes. Zuvor waren es `4 × N × (T + 1)` Bytes. Bei einer Million
Zellen und 88 Ticks ergibt sich **rechnerisch eine Ersparnis von 340 MB**
in diesem Teil der Rückwärtsrechnung. Die Ausgaben, Freigabeindizes
und Zielgradienten bleiben längenabhängig. Der maximale Speicherbedarf
des Gesamtprozesses wurde hier nicht gemessen.

Die Laufzeit für Aufnahme und Rückwärtsrechnung mit blockweiser Spur
betrug im Median der fünf Wiederholungen nach dem Aufwärmlauf 52,73 ms
vorher und 54,82 ms danach. Die Serien wurden nacheinander ausgeführt
und andere Prozesse liefen parallel.

## Prüfungen

Ein direkter CPU-Vergleich mit dem bisherigen Code lieferte in
36 Durchläufen 854.856 bitgleiche FP32-Werte. Er erfasste an jedem Tick
die Gradienten von Spur und Aktivität sowie am Ende die Gradienten
für Gewichte, Bias und Gedächtnis. Getestet wurden 1, 9, 47 und 127
Eingabetokens mit den Schreibstärken 0, 0,65 und 1 und je drei
überwachten Suffixlängen (ein Token, halbe Folge abgerundet plus eins,
ganze Folge). Bei nur einem Token fallen die drei Fälle zusammen.

Der dauerhafte Regressionstest vergleicht die offenen Verweise mit
einer vollständig initialisierten Matrix, auch bei mehreren Freigaben
im selben Tick, benachbarten Freigaben, einer stummen Quelle, mehreren
Zielgradienten und exakt mittigen FP32-Rundungsfällen. Die
[CUDA-Vergleiche](h96-cuda.md) prüfen den hybriden Trainingspfad separat.

```bash
cargo test --locked --release --lib fast_training
cargo test --locked --release --lib profile_fast_tape -- --ignored --nocapture
cargo test --locked --release --features cuda --lib fast_cuda -- --ignored --nocapture --test-threads=1
```
