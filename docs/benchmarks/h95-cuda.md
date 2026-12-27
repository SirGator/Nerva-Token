# H95 · Fast mit CUDA-Zellübergängen

**In sechs Vergleichen auf der ersten H94-Trainingsgeschichte stimmten
alle 336.685 Freigaben und ihre Referenzzeitpunkte überein.** Die
Zellzustände, Spuren und Gradienten wichen im Bereich kleiner
Gleitkommafehler voneinander ab. Der größte relative L2-Fehler des
Gradienten betrug 6,11 × 10⁻⁷.

Der [Test](../../src/model/fast_training/cuda_probe.rs) startet beide
Pfade mit denselben Gewichten. Je Größe verwenden wir drei Graphen mit
den Seeds 13401–13403 und der [H94-Konfiguration](h94-training-protocol.md).
Die 22 Zielwörter einschließlich Satzzeichen und Ende ergeben 88 Ticks.
Wir differenzieren die Summe der Kreuzentropien vor dem ersten Update.
Das öffentliche Fast-Training bleibt auf die CPU beschränkt.

## Vergleich der Rechenwege

Bei der hybriden Ausführung berechnet die RTX 3060 die kontinuierlichen
Zellübergänge. Pro Tick überträgt das Backend die Eingaben, startet einen
Kernel, liest dessen Ergebnisse zurück und synchronisiert. Die CPU summiert
die Kantenbeiträge und berechnet die lokalen Freigaben, Schreibvorgänge,
Auslese sowie die gesamte Rückwärtsrechnung. Beide Wege verwenden dieselbe
[blockweise Rekonstruktion](../../src/model/fast_training.rs).
Die kompakte CUDA-Aggregation ist bei aktiver Spurlesung mit belegtem
Spurfeld im Framework gesperrt.

| Zellen | Freigaben | max. Δ Aktivität | max. Δ Spur | max. Δ Logit | max. rel. L2-Fehler |
|---:|---:|---:|---:|---:|---:|
| 1.000 | 31.029 | 1,20 × 10⁻⁷ | 2,59 × 10⁻⁶ | 5,97 × 10⁻⁷ | 4,92 × 10⁻⁷ |
| 10.000 | 305.656 | 1,79 × 10⁻⁷ | 5,63 × 10⁻⁶ | 1,08 × 10⁻⁶ | 6,11 × 10⁻⁷ |

Die Tabelle zählt jeden Graphen einmal. Die Fehlergrenzen sind aufgerundet.
Aktivität wird bei jedem Tick geprüft, die Spur an den gespeicherten
Blockgrenzen und die Logits an jeder Auslese. Der mittlere Verlust war in
FP32 gleich. Der relative Fehler vergleicht den gemeinsamen Vektor aus
Graph-, Einbettungs-, Kopf-, Bias- und Gedächtnisgradienten mit der
CPU-Norm. Der Test verlangt gleiche Freigaben und Referenzen. Die
numerische Toleranz von 2 × 10⁻⁵ wurde nach einem Probelauf gewählt.
Andere Texte oder längere Verläufe können andere harte Entscheidungen
nahe der Schwellen auslösen.

## Zeitmessung

[Alle Einzelwerte](h95-cuda.tsv) stammen von einem Ryzen 9 7900X mit
gebundenem CPU-Thread und einer GeForce RTX 3060. Nach einem Aufwärmlauf
je Pfad folgen vier Paare je Graph mit wechselnder Reihenfolge. Die
Tabelle enthält Median und Spannweite über zwölf Läufe je Pfad und Größe.
Gemessen wird eine Geschichte einschließlich Vorwärts- und
Rückwärtsrechnung ohne Modellaufbau, Optimierung und Ergebnisvergleich.

| Zellen | CPU in ms | Hybrid in ms | Hybrid schneller |
|---:|---:|---:|---:|
| 1.000 | 23,0 (21,0–25,3) | 24,1 (22,3–28,0) | 2 von 12 |
| 10.000 | 475,1 (404,2–826,5) | 421,6 (379,3–1.039,6) | 8 von 12 |

Weitere Versuche liefen gleichzeitig auf demselben Rechner. Die Streuung
schränkt den Zeitvergleich stark ein. Für einen Durchsatzvergleich sollten
mehrere unabhängige Folgen gebündelt und ihre Kanten, Spuren und
Detektorzustände über mehrere Ticks auf dem Gerät gehalten werden.

## Wiederholung

Der Test benötigt NVIDIA-Hardware und NVRTC. Die Prozessoraffinität lässt
sich an den jeweiligen Rechner anpassen.

```bash
set -o pipefail
taskset -c 11 cargo test --locked --release --features cuda --lib fast_cuda_probe -- --ignored --nocapture |
  sed -nE 's/^.*(neurons\tseed\trep\t.*)$/\1/p; /^10000?\t/p'
```
