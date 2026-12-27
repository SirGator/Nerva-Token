# H96 · Experimentelles Fast-Training mit CUDA-Zellübergängen

**Bei 1.000 und 10.000 Zellen blieben die Abweichungen zur CPU nach
zwei Updates unter 0,00002. Bei 128 Zellen überschritten Kopfgewichte
und Validierungslogits diese Toleranz.** Die Untersuchung umfasst wenige
kurze Folgen. Für lange Trainingsläufe ist die Übereinstimmung offen.

## Verwendung

Das Modell nutzt standardmäßig die CPU. Bei aktiviertem Cargo-Feature
`cuda` wählt `use_cuda` die GPU für die kontinuierlichen Zellübergänge.
Der [Hybridpfad](../../src/model/fast_training.rs) hält Aggregation,
lokale Spuränderungen, Auslese, Rückwärtsrechnung und Optimierung auf der
CPU. Die Auswahl bleibt bei einem Update und beim Wiederherstellen eines
Trainingsstands in dasselbe Modell erhalten.

```rust
model.use_cuda(0)?;
let report = model.train_activity_language(rule, &sequences)?;
model.use_cpu();
```

Der experimentelle Pfad verlangt einen festen Graphen. Kompakte
CUDA-Aggregation, wirksames Wachstum, Pruning und lokale Änderungen
der dauerhaften Gewichte werden im Fast-Training abgewiesen.
Für diese Trainingsschritte ist `use_cpu()` vorgesehen.
Ein Phasenwechsel ohne solche Änderungen ist bei nativer Sprachaufsicht
möglich. Extern übergebene Suffixgradienten erlauben keine Phasensteuerung.

## Messung auf einer GeForce RTX 3060

Die [H95-Diagnose](h95-cuda.md) endete vor dem Optimiererschritt. Hier
erhalten beide Geräte dieselben Startparameter, die je ersten vier
[H94-Trainingsgeschichten](h94-training-protocol.md) in zwei Batches
und die erste Validierungsgeschichte als Folgeprobe nach jedem Update.
Jedes Modell trainiert auf seinen eigenen Zwischenständen weiter.
Die Graphseeds sind 13401–13403. Die vier Trainingsgeschichten ergeben
88 Zielübergänge je Modell. Wir behalten die Toleranz von 0,00002 aus H95.

[Maximale absolute Abweichungen über beide Updates und alle drei Seeds](h96-cuda.tsv)

| Zellen | Trainingsverlust | Parameter | Optimierermomente | Validierungslogits |
|---:|---:|---:|---:|---:|
| 1.000 | 4,77 × 10⁻⁷ | 2,43 × 10⁻⁶ | 4,75 × 10⁻⁸ | 4,05 × 10⁻⁶ |
| 10.000 | 4,77 × 10⁻⁷ | 7,63 × 10⁻⁶ | 1,83 × 10⁻⁷ | 2,26 × 10⁻⁶ |

Der [Test](../../src/model/fast_training/cuda_probe.rs) zeichnet jede
Trainingsfolge vor ihrem Batch separat auf. Die Freigaben und ihre
Referenzzeitpunkte stimmten dabei exakt überein. Nach jedem Update
stimmten Kanten-IDs, Quellen, Ziele und die Updatezähler je Parameter
überein. Auf derselben GPU lieferte das Wiederholen jedes Updates nach
dem Laden des vorherigen Trainingsstands bitgleiche Verluste,
Parameter, Optimierermomente und Validierungslogits.

## Wo die Toleranz überschritten wurde

Die [Kontrolle](h96-cuda-controls.tsv) wiederholt Seed 13401 mit und
ohne Wechsel von Entwicklung zu Konsolidierung nach dem ersten Update.
Ein festes Budget löst den Übergang aus. In beiden Varianten wird der
Zwischenstand vor dem zweiten Update neu geladen. Die Spalte
`within_tolerance` bewertet die Übereinstimmung der Trainingsläufe
getrennt vom technischen Erfolg des Diagnosetests.

Bei 128 Zellen betrug die maximale Logitabweichung mit und ohne
Phasensteuerung jeweils 4,51 × 10⁻⁵. Der größte Parameterunterschied
lag in der Kopfmatrix mit rund 2,71 × 10⁻⁵. Wenn beide Geräte dieselben
auf dem Hybridpfad trainierten Gewichte zur Auslese benutzten, sank die
Logitabweichung auf höchstens 4,77 × 10⁻⁷. Die Abweichung hängt somit
mit auseinanderlaufenden Gewichten zusammen. Die genaue Ursache
innerhalb der Optimierung bleibt offen.

Bei 1.000 Zellen erfüllten beide Kontrollläufe die Toleranz. Für den
Gradientenvergleich lief nach den Updates die erste Trainingsgeschichte
erneut durch die beiden Modelle. Über alle vier Kontrollen war der
relative L2-Fehler des Gesamtgradienten höchstens 2,28 × 10⁻⁶ und die
Zahl abweichender Referenzen null. Diese Vergleiche prüfen numerisches
Verhalten. Sie messen weder einen Durchsatzvorteil noch die Sprachqualität.

```bash
cargo test --locked --release --features cuda --lib fast_cuda -- --ignored --nocapture --test-threads=1
```
