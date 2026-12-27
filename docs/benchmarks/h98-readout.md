# H98 · Merkmale und Auslesegradienten im Fast-Training

**Beim paarweisen Training reicht am Ende des zusätzlichen Präfixlaufs
ein Merkmalsvektor.** [H97](h97.md) bewertet die Zuordnung mit zwei
Zeilen der Kopfmatrix und der Differenz zweier Merkmalsvektoren.
[`observe_features()`](../../src/model/event_stream.rs) liefert diese
normalisierten Merkmale direkt. Die vollständige Wortvorhersage für
die regulären Trainingsziele bleibt erhalten.

## Isolierte Auslesezeit

[Einzelmessungen](h98-readout.tsv) auf einem Ryzen 9 7900X, Seed 13501,
vier Schichten und 135 Wörtern. Die erste H94-Trainingsgeschichte läuft
bis unmittelbar vor das Tierverb. Anschließend wird der unveränderte
Zustand je Variante 500-mal pro Messrunde ausgelesen. Die Reihenfolge
wechselt je Runde. Angegeben ist der Median der sechs Runden nach der
ersten Aufwärmrunde, jeweils pro Auslese.

| Zellen | Merkmale | Mit allen Logits | Nur Merkmale |
|---:|---:|---:|---:|
| 1.000 | 250 | 19,85 µs | 0,45 µs |
| 10.000 | 2.500 | 218,32 µs | 4,32 µs |

Die 76 Zellschritte pro Präfix und die anschließende Rückwärtsrechnung
liegen außerhalb dieser Messung. Beim [Paarverlust](../../src/model/fast_training/language/paired.rs)
entfallen zwei Projektionen pro Paar. Das spart bei 1.000 Zellen und
vier Geschichten rechnerisch rund 78 µs pro Batch für die Auslese.
Der Zeitgewinn für den gesamten Trainingslauf wurde hier nicht gemessen.

## Weniger Nullen im Speicher

Das [native Sprachtraining](../../src/model/fast_training/language.rs)
speichert pro Ziel die Ableitungen der Auslesezellen. Bei zusammenhängenden
Zeilen ergänzt die [Rückwärtsrechnung](../../src/model/fast_training.rs)
die übrigen Nullen beim Zugriff. Verstreute Auslesezellen verwenden
weiterhin die vollständige Zeile. Die kalibrierte Zentrierung benötigt
beim Ableiten keine zweite Kopie der Ausgangswerte.

Der Puffer für die FP32-Zielgradienten einer Folge mit L Zielen
beansprucht im zusammenhängenden Fall `4 × L × W` Bytes für W
Auslesezellen. Vorher waren es `4 × L × N` Bytes für N Zellen.
Bei 22 Zielen, einer Million Zellen und 250.000 Auslesezellen
ergibt das **rechnerisch 22 statt 88 MB** in diesem Puffer. Die
Gesamtbelegung des Prozesses wurde dafür nicht erhoben.

## Prüfungen

- Bei kalibrierter Zentrierung, LayerNorm und RMSNorm waren die Merkmale
  bitgleich mit der vollständigen Auslese. Die Gradienten für Graph,
  Einbettung, Bias und Gedächtnis stimmten bitgenau mit der dichten
  Referenz überein. Der Test umfasst drei Positionen der Ausleseschicht
  und drei Suffixlängen.
- Bei Paargewicht 0 und 64, je vier Updates, waren alle 24 Ergebniszeilen
  in den ersten 17 Spalten vor und nach der Änderung identisch. Die
  zwölf entsprechenden Zeilen aus dem [H97-Archiv](h97-paired.tsv)
  stimmten ebenfalls überein. Die übrigen Messzeitpunkte des Kurzversuchs
  kommen im langen Archivlauf nicht vor.
- Alle 16 archivierten Ergebniszeilen der [CUDA-Vergleiche](h96-cuda.md)
  blieben gleich. Das umfasst auch die bekannte Überschreitung der
  numerischen Toleranz beim kleinen Kontrollmodell.

```bash
cargo test --locked --release --lib fast_training
cargo test --locked --release --lib profile_fast_readout -- --ignored --nocapture
cargo test --locked --release --features cuda --lib fast_cuda -- --ignored --nocapture --test-threads=1
for weight in 0 64; do
    cargo run --locked --release --example fast_paired -- 1000 13501 fast "$weight" 4 | cut -f1-17
done
```
