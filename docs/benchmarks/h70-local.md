# H70-D · Die gelernte Schreibregel bevorzugt frühe Inhalte

Die gelernte Regel verdoppelt fast die Trefferquote nach 64 ablenkenden
Tokens. Sie verschlechtert die Aufnahme derselben Inhalte, wenn die
Ablenkung vor ihnen steht. **Keines der drei vorab festgelegten
Abrufkriterien erreicht die geforderten acht Graphen.** Auch die
getrennte Anpassung auf Buchtext erreicht das Sprachkriterium nicht.

[Vorabplan](h70-local-protocol.md) · [500 Messzeilen](h70-local.tsv) ·
[Versuch](../../examples/key_value_recall/edge_local.rs) ·
[Prüfer](tools/h70_local_report.py) · [Parametersuche](tools/h70_fit_local.py)

## Gelerntes Gatter im Abrufexperiment

Die [33 Bewertungen](h70-local-recall-fit.tsv) auf zwei separaten
Graphen reduzierten die mittlere Validierungs-NLL von 1,283 auf 0,471.
Der beste gefundene Punkt ist (−3, 12, 0, 8). Mit vorzeichenbehafteter
Koaktivität e und bisheriger Spur s ergibt sich

```text
z = s / (0,001 + |s|)
g = sigmoid(−3 + 12 |e| + 8 e z)
```

Stimmen die Vorzeichen überein, öffnet das Gatter stärker als bei
entgegengesetztem Vorzeichen und gleichem Betrag. Dieser Zusammenhang
gilt für die lokale Evidenz. Er ordnet keinem einzelnen Token eine
semantische Bedeutung zu. NERVA_Math `6c2dbc4` beweist diese Eigenschaft
und die strikten Schranken in reeller Arithmetik. FP32 kann runden.

### Test auf den zehn Graphen aus C

Jede Zelle zeigt die Zahl richtiger Einzelantworten von 19.200.
Die Spalte ohne Spurenmerkmale setzt die beiden direkten Einflüsse von
z auf die Schreibstärke auf null. Die Spur wirkt weiterhin beim Lesen.
Die 80 Zählerzeilen der festen Regel für die vier mit C gemeinsamen
Längen werden über beide Füllfolgen und alle Graphen geprüft.

| Aufgabe | Bisherige Regel | Startpunkt | Gelernt | Ohne Spurenmerkmale | Gelöscht |
|---|---:|---:|---:|---:|---:|
| Sofort | 18.290 | 18.984 | 18.238 | 19.054 | 6.368 |
| 16 danach | 11.066 | 12.585 | 15.575 | 12.304 | 6.368 |
| 64 danach | 6.986 | 8.900 | 13.902 | 8.718 | 6.368 |
| 1.024 danach | 5.984 | 6.371 | 7.960 | 6.310 | 6.368 |
| 64 davor | 10.329 | 8.916 | 7.342 | 8.763 | 6.368 |

* **Langabruf** erreicht das Kriterium in 0/10 Graphen. Nach 1.024
  Fülltokens sind mit der gelernten Regel noch 227 von 2.560
  Schreibpaaren und 2.387 von 19.840 Abfragepaaren korrekt. Die NLL
  steigt auf 17,145 gegenüber 4,196 bei der bisherigen Regel. Die
  feste Skalierung der Ridge-Scores führt bei dieser Länge zu teils
  sehr sicheren Fehlentscheidungen. Die Anpassung reichte bis Länge 64.
* **Aufnahme bei früher und später Präsentation** erfüllt das Kriterium
  in 0/10 Graphen. Bei 64 vorangehenden Fülltokens sind 116 Schreibpaare
  korrekt, gegenüber 685 mit der bisherigen Regel.
* **Spurenmerkmale bei Länge 1.024** erreichen den Mindestvorteil
  in 2/10 Graphen (809 und 811).

Explorativ zeigt sich bei 64 nachfolgenden Fülltokens ein deutlicher
Effekt. Gegenüber der bisherigen Regel steigt die Einzelquote von
36,39 % auf 72,41 %, die Zahl korrekter Schreibpaare von 142 auf 1.400.
Alle zehn Graphen verbessern sich auf beiden Paarmaßen. Gegenüber
der Version ohne Spurenmerkmale steigen beide Paarmaße ebenfalls in
allen zehn Graphen. Das Ergebnis gilt für den eingefrorenen Aufbau
mit jeweils eigenem trainiertem Lesekopf. Die Position der gültigen
Paare begünstigt Regeln, die frühe Informationen schützen.

## Anpassung auf Buchtext

Die [17 Bewertungen](h70-local-book-fit.tsv) auf PG514 mit Seed 37
lieferten (−5, 8, −12, 0). Diese Variante senkt die Schreibstärke bei
wachsendem Betrag der Spur unabhängig von deren Vorzeichen.
Die Validierungs-NLL sank von 5,947226 auf 5,944466. Das unveränderte
Grundmodell erreichte auf diesen Passagen bereits 5,944409.

Mittlere NLL in Nats pro Ziel auf den beiden getrennten Testbüchern.
Die letzte Spalte löscht nur die gelernte Spur nach dem Warmup und
erlaubt anschließend wieder Schreibvorgänge.

| Seed | Buch | Grundmodell | Bisherige Regel | Startpunkt | Gelernt | Gelöscht |
|---:|---|---:|---:|---:|---:|---:|
| 37 | PG55 | 5,732257 | 5,732358 | 5,734461 | 5,732301 | 5,732289 |
| 37 | PG16 | 5,443920 | 5,443955 | 5,444905 | 5,443940 | 5,443928 |
| 91 | PG55 | 5,712284 | 5,712294 | 5,714666 | 5,712360 | 5,712283 |
| 91 | PG16 | 5,505566 | 5,505469 | 5,506392 | 5,505615 | 5,505563 |

Über [16 Passagen](h70-local-books.tsv) mit 2.048 Zielübergängen pro
Variante liegt die gelernte Regel 0,001552 Nats unter dem Startpunkt
und **0,000047 Nats über dem Grundmodell**. In keiner der vier
Modell-Buch-Kombinationen übertrifft sie beide Vergleichswerte. Die
PG55-Werte des Grundmodells und der bisherigen Regel stimmen mit dem
[ersten Versuch](h70-intrinsic.md) überein. Das Grundmodell blieb
eingefroren. Das Gatter wurde durch direkte Suche über vier Parameter
angepasst. Freie Textqualität wurde nicht gemessen. Der separate
[Generationstest](../../tests/synaptic_trace.rs) prüft 16 freilaufende
Schritte auf Reproduzierbarkeit und den Einfluss der Spur auf die Logits.

## Reproduktion

Token `c964017`, NERVA `1f69b1f`, CPU, Rust 1.101.0. Die Befehle
verwenden die jeweils ausgewählten Koeffizienten aus der letzten
Ausgabe der Suche. Für die Textmessung werden die archivierten
[Medium-Modelle](h70-intrinsic.md) und die lokalen 16.000-Byte-Textdateien
aus dem Korpus `gutenberg-expanded` benötigt. Die Messdaten enthalten
keine Buchtexte oder Modellgewichte.

```bash
set -e
cargo build --locked --release --features checkpoint --example train_text
cargo build --locked --release --example key_value_recall
mkdir -p target/h70/local
python3 docs/benchmarks/tools/h70_fit_local.py > target/h70/recall-fit.tsv
cmp target/h70/recall-fit.tsv docs/benchmarks/h70-local-recall-fit.tsv
for seed in 801 809 811 821 823 827 829 839 853 857
do
  target/release/examples/key_value_recall --h70-local "$seed" -3 12 0 8 > "target/h70/local/$seed.tsv"
done
python3 docs/benchmarks/tools/h70_local_report.py --combine target/h70/local/*.tsv > target/h70/local.tsv
cmp target/h70/local.tsv docs/benchmarks/h70-local.tsv
python3 docs/benchmarks/tools/h70_local_report.py target/h70/local.tsv
python3 docs/benchmarks/tools/h70_fit_local.py --book "$MODEL37" "$CORPUS/pg514.txt" > target/h70/book-fit.tsv
cmp target/h70/book-fit.tsv docs/benchmarks/h70-local-book-fit.tsv
python3 -B docs/benchmarks/tools/h70_local_books.py "$MODEL37" "$MODEL91" "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" -5 8 -12 0 > target/h70/local-books.tsv
cmp target/h70/local-books.tsv docs/benchmarks/h70-local-books.tsv
```

SHA-256 der drei Eingaben

```text
141b52cdb020edf50734c603fa3a745970a04af8c9db251c70383e446fd9ed7d  pg514.txt
c4365caa9bfa609838b19ae09199a6ea89b5a94e7cc5bd3a5a4fedda79e657a3  pg55.txt
484e36b634d9346cbe96f1cc92d5743f75c765b55ecac95030cb38ad77019b1a  pg16.txt
```

[H70-E](h70-update.md) prüft mit denselben Koeffizienten, ob das Netz einen Wert ersetzen und die drei anderen behalten kann.
