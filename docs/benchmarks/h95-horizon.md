# H95 · Wie weit reicht ein einzelner Vorhersagefehler?

Beim ursprünglichen H94-Abstand von acht Tokens bleibt die Ableitung des
Verbfehlers nach der Einbettung des Tiers mit Fast messbar. Bei deaktivierter
Schreibung liegt sie nahe null. **Bei langen Folgen hängt die Stärke dieser
Ableitung stark vom Zwischentext ab.** 16 Wiederholungen eines Satzes
liefern viel größere Werte als 16 verschiedene Sätze gleicher Länge.

[Protokoll](h95-horizon-protocol.md) · [Rohdaten](h95-horizon.tsv) ·
[Auswertung](tools/h95_horizon.py) · [Beobachter](../../src/model/fast_training/horizon.rs)

## Vergleich bei festen Gewichten

Die Zielgröße ist der einzelne Kreuzentropiefehler vor Ausgabe des Tierverbs.
Wir teilen die L2-Norm des Gradienten nach der einmal verwendeten
Tiereinbettung durch die L2-Norm des Aktivitätsgradienten am letzten
Eingabetoken. Je Zelle steht der Median der 24 Einzelverhältnisse aus
acht Geschichten und drei Seeds. Beide Spalten je Trainingsstand verwenden
dieselben Gewichte. NoWrite setzt die Schreibstärke für den gesamten
Messlauf auf null. Trainiert wurde jeweils mit Fast.

| Tokens zwischen Tier und Verb | Fast initial | NoWrite initial | Fast nach 128 Updates | NoWrite nach 128 Updates |
|---|---:|---:|---:|---:|
| 2 | 0,000163 | 0,0000761 | 0,000442 | 0,000257 |
| 8 (Original) | 0,000202 | 9,03 × 10⁻¹⁵ | 0,000689 | 3,94 × 10⁻¹² |
| 26 | 0,000798 | 3,09 × 10⁻⁴⁴ | 0,00376 | 1,47 × 10⁻³⁷ |
| 98, wiederholt | 4,08 | 0 | 45,42 | 0 |
| 98, gemischt | 0,00550 | 0 | 0,114 | 0 |

Bei der langen Wiederholung liegt das Verhältnis nach Training in 21 von
24 Fällen über eins und erreicht höchstens 441.000 (gerundet). Die drei
Seed-Mediane sind 45,22, 173,70 und 13,88. Bei gemischten Zwischensätzen
liegen vier Fälle über eins, mit Maximum 4,33 und Seed-Medianen von
0,060, 0,138 und 0,156. Bei NoWrite sind die Nullen Rechenergebnisse in
`f32`. Unterlauf ist hier möglich.

Der mediane Verbverlust in Nats beträgt bei 98 Tokens mit Fast 2,811
für Wiederholungen und 2,705 für gemischte Sätze. Ohne Schreibung beträgt
er jeweils 2,749. Größere Gradienten allein belegen keinen besseren Abruf.
Die Zusatzkontrolle ändert neben der Wiederholung auch Inhalt und Reihenfolge.

## Wo die Ableitungen gemessen werden

`lag=0` bezeichnet den letzten Eingabetoken vor dem Verb, `lag=gap`
das Tier. An jeder Tokengrenze misst der Beobachter die Ableitung nach der
Spur direkt nach dem Schreibvorgang. Bei der neuronalen Aktivität zählt
er die Wirkung auf den Schreibvorgang desselben Ticks und alle späteren
Rückgriffe mit. Am Ende ist die Spurableitung null, da der Kopf direkt aus
der Aktivität liest. Eine frühere Spuränderung könnte auch bei NoWrite
die Übertragung verändern. Der dort gemessene Spurgradient allein sagt
folglich nichts darüber aus, ob Information geschrieben wurde.

| Fast nach 128 Updates | Aktivitätsgradient am Tier / Endnorm | Spurgradient am Tier / Endnorm |
|---|---:|---:|
| 8 Tokens | 0,00126 | 0,113 |
| 98, wiederholt | 40,76 | 10.788 |
| 98, gemischt | 0,0979 | 20,29 |

Die Werte gelten lokal für den ausgeführten Rechenzweig. Die diskreten
Freigabezeitpunkte bleiben während der Ableitung fest. Am Begrenzungswert
der Spur setzt der Rückwärtslauf die Ableitung auf null. Ein Austausch des
Tierworts kann die Freigabezeitpunkte selbst verändern. Die Normen erfassen
solche Sprünge nicht. Aktivität, Spur und Einbettung haben unterschiedliche
Dimensionen. Im Training werden außerdem alle Zielgradienten zusammengeführt
und gemittelt. Die globale Norm der Graphgradienten wird vor dem
Optimiererschritt begrenzt. Aus den hier beobachteten Einzelwerten lässt
sich deshalb keine Größe eines Gewichtsupdates ablesen.

## Prüfung und Reproduktion

Die 384 protokollierten Trainingsverluste stimmen auf die neun
ausgegebenen Nachkommastellen mit H94 überein. Alle 13.248 Zeilen aus
dem ersten Messlauf blieben bei der Ergänzung der gemischten Kontrolle
bytegleich. Die vollständige TSV enthält 22.752 Messzeilen. Die Rust-Tests
vergleichen die Gradienten mit und ohne Beobachter bitweise, prüfen die
native Kreuzentropie und enthalten einen Differenzenvergleich bei
unveränderten Freigaben.

```bash
cargo test --locked --release --lib fast_training
cargo test --locked --release --example fast_horizon
cargo build --locked --release --example fast_horizon
d=target/h95-horizon
mkdir -p "$d"
for seed in 13401 13402 13403; do
  target/release/examples/fast_horizon "$seed" >"$d/$seed.tsv" 2>"$d/$seed.log"
done
awk 'FNR > 1 || NR == 1' "$d"/1340*.tsv >"$d/all.tsv"
python3 -B docs/benchmarks/tools/h95_horizon.py "$d/all.tsv" --verify-training "$d" --by-seed
cmp "$d/all.tsv" docs/benchmarks/h95-horizon.tsv
```
