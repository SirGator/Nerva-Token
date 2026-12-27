# H102 · Wie weit kommt ein Tokenimpuls?

Bei der üblichen Ausgabe nach vier Ticks verändert ein einzelnes Token aus
Ruhe **98,10 % der strukturell möglichen Eingabe-Ausgabe-Paare** auf den
drei untrainierten H101-Graphen. Die stärkste gemessene Aktivität beträgt
nur 0,002661 oder weniger. Damit bleibt die Wahrscheinlichkeit jedes
Ausgabetokens unter **0,773 %**. Gleichverteilung ergibt 0,741 %.

## Messung

Der [Versuch](../../examples/neural_path_probe.rs) verwendet wie
[H101](h101-training-protocol.md) die [direkten Tokenzellen](../../src/model/neural_token.rs)
mit 1.000 Zellen, 16.000 gerichteten Kanten, je 135 Ein- und Ausgängen
sowie den Seeds 13501, 13502 und 13503. Die 54.675 Paare umfassen alle
Zuordnungen der drei Graphen. Sie teilen sich Verbindungen und sind
keine unabhängigen Stichproben.

1. Eine Breitensuche ab jedem Eingang zählt die Kanten der kürzesten
   gerichteten Wege sowie die Wege nach Vorzeichen. Jede hemmende
   Quellzelle kehrt das Vorzeichen um. Eine zweite Suche über die
   eingehenden Kanten ab jeder Ausgabe bestätigt alle Abstände.
2. Wir starten den [Fast-Strom](../../src/model/event_stream.rs) mit
   zurückgesetzter Aktivität, leeren Spuren und neuem lokalem Detektor.
   Ein Ereignis bei Tick 1 reizt eine Eingabezelle vier Ticks lang
   mit 0,9. Danach folgt Ruhe bis Tick 32. Die Kontrolle erhält zur
   gleichen Zeit keinen Reiz. Ein zweiter Kontrolllauf nach allen 135
   Eingaben reproduziert die unbeeinflusste Trajektorie exakt.
3. Pro Paar messen wir die Differenz der **Ausgabeaktivität** mit und
   ohne dieses Ereignis. Die Differenz entsteht in FP64 aus den zwei
   FP32-Aktivitäten. Softmax würde die Ausgaben über den gemeinsamen
   Nenner auch ohne Pfad koppeln. Die Schwellen für den Betrag dienen
   als Sensitivitätsanalyse, ohne Annahme einer Lernschwelle.

## Pfadlänge und erste Antwort

Der Eingangsreiz wird in Tick 1 wirksam. Pro weiterem synchronen Tick
kann ein Signal eine zusätzliche Kante passieren. Bei Abstand $d$ ist
eine erste Antwort ab $d+1$ möglich. In allen vier Bedingungen fällt
die erste von null verschiedene Differenz für jedes Paar auf genau
diesen Tick. 27.087 Paare haben kürzeste Wege beider Vorzeichen.
Ein separater Test mit einem erregenden und einem hemmenden Relais
zeigt, dass gleich starke Beiträge einander vollständig aufheben können.

| Kürzester Weg | Paare | Erste Antwort | Median bei erster Antwort | Median bei Tick 4 | Betrag ≥ 0,0001 bei Tick 4 | Mindestens einmal ≥ 0,0001 bis Tick 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 Kanten | 14.906 | 3 | 2,94 × 10⁻⁴ | 5,21 × 10⁻⁴ | 14.749 | 14.794 |
| 3 Kanten | 38.728 | 4 | 1,03 × 10⁻⁵ | 1,03 × 10⁻⁵ | 0 | 3.246 |
| 4 Kanten | 1.041 | 5 | 1,35 × 10⁻⁶ | 0 | 0 | 0 |

Die Tabelle gilt für den einzelnen Reiz aus Ruhe mit Fast-Schreibung.
Der Median bei Tick 4 ist für zwei Kanten 50,6-mal so groß wie für
drei. Die kürzeren Wege haben dort bereits einen weiteren Tick zur
Verarbeitung. Bei drei Kanten überschreiten erstmals 380 Paare die
Schwelle 0,0001 in Tick 5, weitere 1.401 in Tick 6 und 1.465 in Tick 7.

## Zeitverlauf aus Ruhe

Alle Spalten beziehen sich auf den jeweiligen Zeitpunkt und alle 54.675
Paare, einschließlich der Nullen. Die Quantile beruhen auf dem Betrag
der Differenz und dem kleinsten Rang mit mindestens dem angegebenen Anteil.

| Tick | Ungleich 0 | ≥ 10⁻⁶ | ≥ 10⁻⁴ | ≥ 10⁻³ | Median | 95. Perzentil | Maximum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 14.906 | 14.898 | 14.564 | 53 | 0 | 4,60 × 10⁻⁴ | 0,00152 |
| 4 | 53.634 | 51.885 | 14.749 | 1.185 | 1,55 × 10⁻⁵ | 8,13 × 10⁻⁴ | 0,00266 |
| 5 | 54.675 | 53.481 | 15.166 | 2.710 | 3,32 × 10⁻⁵ | 9,98 × 10⁻⁴ | 0,00324 |
| 6 | 54.675 | 53.931 | 16.571 | 3.462 | 4,64 × 10⁻⁵ | 1,08 × 10⁻³ | 0,00349 |
| 7 | 54.675 | 54.035 | 17.952 | 620 | 5,44 × 10⁻⁵ | 7,17 × 10⁻⁴ | 0,00227 |
| 8 | 54.675 | 53.923 | 15.618 | 9 | 4,57 × 10⁻⁵ | 3,88 × 10⁻⁴ | 0,00120 |
| 12 | 54.675 | 50.217 | 0 | 0 | 5,71 × 10⁻⁶ | 1,81 × 10⁻⁵ | 4,50 × 10⁻⁵ |
| 16 | 54.675 | 1.985 | 0 | 0 | 3,83 × 10⁻⁷ | 9,36 × 10⁻⁷ | 2,22 × 10⁻⁶ |
| 32 | 54.675 | 0 | 0 | 0 | 5,59 × 10⁻¹² | 1,46 × 10⁻¹¹ | 4,19 × 10⁻¹¹ |

Bei Tick 4 ist die Aktivität der Ruhekontrolle null. Für die beobachteten
Reize folgt aus $z=h/0{,}125$ und $|h|\le 0{,}002660262$ die Schranke
$|z|\le m=0{,}021283$. Selbst wenn ein Logit $m$ erreicht und alle übrigen
bei $-m$ liegen, ist sein Softmax-Anteil höchstens
$e^{2m}/(134+e^{2m}) < 0{,}00773$.
Die Schranke gilt nur für die isolierten Reize dieser Startgraphen.
Ob Training selektiv stärkere Antworten erzeugt, erfordert einen
[eigenen Lernversuch](h102-matrix-protocol.md).

## Kontrollen und Grenzen

- **Vorgeschichte.** `Prefix` erhält vor dem Vergleich die IDs
  6, 44, 111 und 6 mit je vier Ticks, aus SplitMix64 ab Seed 102000.
  Die beiden Zweige laufen anschließend mit denselben bis dahin
  entstandenen Zuständen weiter. Bei Tick 4 bleiben dieselben 14.749
  Paare über oder auf 10⁻⁴. Ein festes Präfix deckt keine längeren
  Sprachkontexte ab.
- **Schreiben.** `Rest` und `Prefix` verwenden die lokale H101-Regel
  mit Stärke 0,65. `NoWrite` und `PrefixNoWrite` setzen sie vom Start
  an auf null. Bei Tick 4 stimmen aus Ruhe alle Aktivitätsdifferenzen
  beider Varianten überein. Das prüft den unmittelbaren Reiz,
  spätere Reaktivierung bleibt offen.
- **Präzision.** An allen zwölf archivierten Zeitpunkten tritt weder
  eine Aktivität mit Betrag ab 0,99 an einem Ausgang auf noch eine
  von null verschiedene Differenz innerhalb von vier FP32-Schritten
  beim größeren der beiden Beträge. Das schließt Rundung innerhalb
  des Graphen nicht aus. Nach 32 Ticks sind trotz numerisch erkennbarer
  Unterschiede alle Beträge kleiner als 10⁻⁶.

## Reproduktion

Die [Tabelle](h102-reachability.tsv) enthält je Seed und Weglänge
eigene Zeilen. Der Wert 0 in `seed` oder `hops` fasst die jeweilige
Dimension zusammen. `reachable` zählt strukturell rechtzeitig erreichbare
Paare, `nonzero` und `ge_*` die aktuellen Antworten, `ever_*` alle bis
einschließlich dieses Ticks erreichten Schwellen. Der optionale
Paarbericht enthält die Vorzeichen, die erste Überschreitung über
sämtliche 32 Ticks (0 falls ausgeblieben) und die signierten Differenzen.

```bash
cargo test --release --locked --example neural_path_probe
cargo build --release --locked --example neural_path_probe
out=$(mktemp -d)
target/release/examples/neural_path_probe > "$out/replay.tsv"
cmp "$out/replay.tsv" docs/benchmarks/h102-reachability.tsv
target/release/examples/neural_path_probe --pairs > "$out/pairs.tsv"
awk 'NR>1 && $8 != $5+1 {bad++} END {print NR-1, bad+0}' "$out/pairs.tsv"
```

Der Tabellenlauf benötigte hier 6,67 Sekunden und maximal 110.500 KiB
Prozessspeicher unter Linux auf einem Ryzen 9 7900X mit Rust 1.101.0.
Er umfasst 65.760 Ticks inklusive Präfixen und wiederholten Kontrollen,
ohne Training. Die Speicherung für Quantile gehört zur Auswertung.
Eine zweite Ausführung lieferte eine bytegleiche Tabelle. Die
Einzelprüfung ergab 218.700 Paarbedingungen und null Abweichungen
vom frühesten strukturellen Zeitpunkt.
