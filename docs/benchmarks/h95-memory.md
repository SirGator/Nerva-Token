# H95 · Kleinere Zeitindizes für Fast

Bei jeder lokalen Freigabe liest die [Fast-Rückwärtsrechnung](../../src/model/fast_training.rs)
den Zeitpunkt der letzten Freigabe derselben Quelle. Der Index belegt
jetzt vier Bytes. Tick 0 bezeichnet den Anfangszustand, `u32::MAX` einen
Schritt ohne Freigabe. Vor dem Zurücksetzen prüft die Aufzeichnung die
Schrittzahl einschließlich möglichem Multiplikationsüberlauf. Vier Ticks
je Eingabe erlauben dabei höchstens 1.073.741.823 Eingabetokens pro Folge.

## Profil auf einem 64-Bit-Rechner

Der [H94-Versuch](h94.md) mit 512 synthetischen Eingabetokens,
128 Zellen, 2.048 Kanten und 2.048 Ticks lief jeweils vor und nach der
Umstellung. Die Größen geben die numerische Nutzlast von Aufzeichnung
und Rechenpuffern während der Rückwärtsrechnung an. Modell, Batch,
Eingaben, Auslesegradienten und Verwaltungsdaten sind ausgenommen.

| Aufzeichnung | Bisher in Bytes | Jetzt in Bytes |
|---|---:|---:|
| Nur Zeitindizes | 2.098.176 | 1.049.088 |
| Alle Puffer mit vollständiger Spur | 20.990.464 | 19.941.376 |
| Alle Puffer mit blockweiser Spurrekonstruktion | 4.950.528 | 3.901.440 |

Die blockweise Variante spart weitere 21,2 % der Nutzlast. Auf 64-Bit-
Systemen beträgt die Ersparnis für N Zellen und T Ticks genau
`4 × N × (T + 1)` Bytes. Bei einer Million Zellen und 88 Ticks ergibt
das rechnerisch 356.000.000 Bytes. Die Prozessgröße wurde dafür nicht
gemessen. Die archivierten Zeitmessungen der [CUDA-Diagnose](h95-cuda.md)
verwenden die frühere Indexbreite. Der Paritätstest auf der RTX 3060
bestand auch nach der Umstellung.

Der Test vergleicht die rekonstruierten Spuren und Gradienten bitgenau
mit der vollständigen Aufzeichnung. Ein weiterer Test prüft die Grenze
des Indexbereichs ohne eine entsprechend große Folge anzulegen.

```bash
cargo test --locked --release --lib fast_training
cargo test --locked --release --lib profile_fast_tape -- --ignored --nocapture
```
