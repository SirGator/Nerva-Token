# H107 · Ruheaktivität und direkte Tokenwahl

Mit dem Zusatzgewicht λ = 16 gewinnt nach dem Weitertraining bei allen
**192 von 192 Reizen** wieder der richtige Ausgang. Ohne Zusatzgradient
gelingt das bei 61 von 192 Reizen. Beide Varianten hatten schon direkt
nach der Kontaktbildung alle 192 Zuordnungen richtig. Die Verbesserung
betrifft also den Erhalt der direkten Entscheidung. Gleichzeitig sinkt
die Wahrscheinlichkeit, die das Modell dem Zieltoken zuweist.

## Hauptvergleich

Der [Versuchsplan](h107-token-protocol.md) übernimmt die acht Reize und
acht Kontexttokens aus [H104](h104-token.md). Jeder der drei Startgraphen
durchläuft acht Zuordnungen. Die 24 Fälle sind abhängig. Nach der
Kontaktbildung trainieren alle Varianten 64 Updates mit denselben acht
Paaren und vier zusätzlichen Ticks ohne Reiz pro Update. λ gewichtet
die halbe Varianz der 16 Logits am Ende der Ruhephase. Die Auswertung
verwendet unveränderte direkte Ausgaben, ohne Ruhewertabzug.

Bei Paired sind die direkten Gewinner in allen drei Varianten eindeutig.
Δ misst zusätzliche Treffer gegenüber A, über die acht Rotationen jedes
Graphen summiert. Die Ruhespanne ist die mittlere Differenz zwischen
höchster und niedrigster Ruheaktivität der acht Kontextausgänge. Die NLL
ist der mittlere Verlust für die acht Reizantworten in Nats ohne Zusatzterm.

| Kontaktgewicht | λ | Richtig / 192 | Δ je Graph / 64 | Ruhespanne | NLL | Kriterium / 3 |
|---|---:|---:|---|---:|---:|---:|
| 0,1 | A · 0 | 61 | Referenz | 0,01151 | 2,5221 | – |
| 0,1 | B · 2 | 79 | +11 / +7 / 0 | 0,00886 | 2,5663 | 1 |
| **0,1** | **C · 16** | **192** | **+43 / +40 / +48** | **0,00243** | **2,6883** | **3** |
| 0,4 | A · 0 | 116 | Referenz | 0,01375 | 2,4422 | – |
| 0,4 | B · 2 | 164 | +7 / +20 / +21 | 0,01006 | 2,4988 | 2 |
| 0,4 | C · 16 | 192 | +11 / +28 / +37 | 0,00270 | 2,6378 | 3 |

Nur C erfüllt bei Gewicht 0,1 alle Vorgaben auf jedem Graphen. Auch
beim zweiten Gewicht besteht C. Die Kontextantworten und die rein
diagnostisch um die Ruheaktivität jedes Ausgangs bereinigten Reizantworten
bleiben überall in Paired bei 192/192. Beim Hauptgewicht steigt die
mittlere Reizantwort über Ruhe von 0,00328 auf 0,00354. Keine erreicht
die frühere H104-Schwelle 0,005. Die Ruhespanne sinkt deutlich stärker.

Die bessere Rangfolge allein genügt für hohe Zielwahrscheinlichkeiten
noch nicht. Bei Gewicht 0,1 fällt deren geometrisches Mittel
$\exp(-\mathrm{NLL})$ von 8,03 % auf 6,80 % (Gleichverteilung 6,25 %).
Die acht verwendeten Zielklassen bilden nur die Hälfte des Vokabulars.
Der Zusatzterm erfasst dagegen die Ruheunterschiede aller 16 Klassen.
Damit bestraft er auch einen gemeinsamen Vorsprung der acht Zielklassen.
Dieser Versuch isoliert den Beitrag dieses Effekts zur NLL nicht.

## Kontrollen

* In Fixed und Balanced ohne neu gebildete Pfade bleibt die direkte
  Auswahl für alle Reize eines Falls gleich. Sie trifft bei jedem λ genau
  24/192 Ziele. Bei A und B bestehen 192 Gleichstände, bei C keiner.
  Nach Abzug der Ruheaktivität gibt es keinen strikten Treffer.
* In Shift verbinden die gebildeten Kanten jeweils die falschen Partner.
  Bei Gewicht 0,4 und C gewinnen alle 192 ursprünglich gekoppelten
  Alternativen und **kein einziges Trainingsziel**. Bei 0,1 und C sind
  es 139 Alternativen und zehn Trainingsziele. Die Stabilisierung
  kann somit auch eine falsche Zuordnung erhalten. Die Topologie bleibt
  nach der Bildung fixiert.

## Nachträgliche Zwischenwerte

Wir haben nach dem Hauptvergleich ausschließlich Paired um zwei
Zwischenwerte ergänzt. Bei Kontaktgewicht 0,4 liefert λ = 8 alle Treffer
mit 0,0436 Nats weniger Verlust als C. Bei 0,1 fehlen dabei 47 Treffer.

| Kontaktgewicht | λ | Richtig / 192 | NLL |
|---|---:|---:|---:|
| 0,1 | 4 | 91 | 2,6009 |
| 0,1 | 8 | 145 | 2,6466 |
| 0,4 | 4 | 186 | 2,5418 |
| 0,4 | 8 | 192 | 2,5942 |

Alle Messungen betreffen wiederholt trainierte Zuordnungen in einem
48-Zellen-Modell mit 16 direkten Ausgängen. Der
[Sprachvergleich](h107-language.md) prüft die Regel auf separaten
Testgeschichten und einem zurückgehaltenen Buchtext.

## Reproduktion

Der [Runner](../../examples/neural_formation.rs) schreibt die
[Hauptdaten](h107-token.tsv) und die [Zwischenwerte](h107-token-extra.tsv)
getrennt. Der [Prüfer](tools/h107_token.py) validiert alle 1.728 und 288
Zeilen. Er vergleicht A für beide Kontaktgewichte mit allen archivierten
H104-Messwerten sowie die Anfangswerte aller Varianten. Der Hauptlauf
benötigte lokal rund drei Sekunden auf einem CPU-Kern nach dem Build.

```sh
cargo test --locked --release --example neural_formation
cargo build --locked --release --example neural_formation
out=$(mktemp -d)
target/release/examples/neural_formation --homeostasis > "$out/main.tsv"
target/release/examples/neural_formation --homeostasis-extra > "$out/extra.tsv"
cmp "$out/main.tsv" docs/benchmarks/h107-token.tsv
cmp "$out/extra.tsv" docs/benchmarks/h107-token-extra.tsv
python3 -B docs/benchmarks/tools/h107_token.py
```
