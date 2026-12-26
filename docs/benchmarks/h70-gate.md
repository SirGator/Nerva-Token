# H70-A2 · Den Schreibzugriff lernen

Nach 1.024 ablenkenden Schlüsseln löste das geschärfte, auf Rollen
trainierte Gate 2.524 von 2.560 Schreibpaaren. Mit ablenkenden
Werttokens waren es 64 von 2.560. Diese Unterscheidung ist wesentlich
für den Einsatz bei Text. Schon die Änderung des Füllvokabulars
beseitigt einen großen Teil der Wirkung.

[Plan vor der Auswertung](h70-gate-protocol.md) ·
[Messdaten](h70-gate.tsv) · [Prüfung](tools/h70_gate_report.py) ·
[Rust-Versuch](../../examples/key_value_recall/h70_gate.rs)

## Ergebnisse am 26. Dezember 2026

Zehn neue Modellinitialisierungen, zwei Füllfolgen pro langer Aufgabe,
16 neue Schreibreihenfolgen, 15 zurückgehaltene Belegungen. Das
vorherige Token liefert ab Position zwei stets die Schreibadresse.
Nach dem Präfix wird die gesamte rekurrente Aktivität gelöscht.
Die letzte Anfrage liest den Matrixzustand vor ihrem eigenen Write.
Der Test gibt keine Schreibpositionen vor. Die neun Gate-Parameter
in den beiden neuen Armen erhalten zusätzliche Rollenlabels aus dem
Training. Die drei Werte und vier Schlüssel bilden disjunkte
Tokenmengen. Der gemeinsame Grundlauf nutzt wie A vorgegebene
Positionen für den Schlüsselversatz.

| Arm | Einzelabrufe / 19.200 | Abfragepaare / 19.840 | Schreibpaare / 2.560 |
|---|---:|---:|---:|
| Original, Schlüssel als Ablenkung | 11.456 | 9.136 | 1.024 |
| Rolle, Schlüssel | 17.778 | 17.386 | 2.314 |
| Scharf, Schlüssel | 19.052 | 19.484 | 2.524 |
| Original, Werte als Ablenkung | 6.368 | 2.176 | 32 |
| Rolle, Werte | 6.448 | 2.208 | 64 |
| Scharf, Werte | 6.540 | 2.253 | 64 |

**Der primäre Vergleich verfehlt das Kriterium.** Bei 6/10 Seeds
verbessert sich Scharf gegenüber Original auf beiden Paarmaßen um
mindestens 20 Prozentpunkte. Gefordert waren 7/10. Die vier übrigen
Seeds lagen bereits mit Original bei 100 % auf beiden Maßen. Die
vorab festgelegte absolute Marke von 90 % auf beiden Paarmaßen
erreichen 9/10 mit Scharf. Seed 409 erreicht 82,06 % und 85,94 %.
Die 99,23 % Einzelgenauigkeit bei ablenkenden Schlüsseln entsprechen
dem Mittel ohne Füllung (9.526/9.600). Die Fälle je Seed sind abhängig.

### Späte Änderung eines Werts

Nach derselben langen Schlüsselfolge erhielt Schlüssel 0 den zyklisch
nächsten Wert. Jedes Modell musste zusätzlich die drei unberührten
Werte wiedergeben. Die Aktualisierung wird im Eingabestrom gezeigt.
Die feste Wahl von Schlüssel 0 und die zyklische Änderung begrenzen
die Aussage über beliebige Aktualisierungen.

| Arm | Aktualisiert / 4.800 | Unberührt / 14.400 |
|---|---:|---:|
| Original | 4.800 | 8.114 |
| Rolle | 4.800 | 13.365 |
| Scharf | 4.800 | 14.210 |

Mit Scharf erreichen alle zehn Seeds auf beiden Teilgruppen mindestens
90 %. Die Hauptverbesserung liegt beim Schutz der älteren Zuordnungen.
Der Versuch zeigt eine erreichbare Leistung mit Zusatzaufsicht auf
dieser Grammatik. Bei mehrdeutigen Eingaben bleibt die selektive
Schreibentscheidung offen.

## Reproduktion

Token `b799f33`, NERVA `ff9e408`, CPU, Rust 1.101.0.

```bash
cargo build --locked --release --features checkpoint --example key_value_recall
mkdir -p target/h70
for seed in 401 409 419 421 431 433 439 443 449 457
do
  target/release/examples/key_value_recall --h70-gate "$seed" > "target/h70/gate-$seed.tsv" || exit 1
done
python3 docs/benchmarks/tools/h70_gate_report.py --combine target/h70/gate-*.tsv > target/h70/gates.tsv
cmp target/h70/gates.tsv docs/benchmarks/h70-gate.tsv
python3 docs/benchmarks/tools/h70_gate_report.py target/h70/gates.tsv
```
