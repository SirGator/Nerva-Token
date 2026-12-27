# H97 · Kann der native Sprachkopf den Tierhinweis nutzen?

**Ein einziger Kopf über alle 135 Wörter trifft 110 von 192 Testverben
und löst 28 von 96 Paaren vollständig.** Er trainiert auf allen 22 Zielen
pro Geschichte mit Einheitsgewicht. Die Vorkonditionierung beim Fit nutzt
nur die Trainingsmerkmale. Der Kopf erhält beim Test weder die Position
noch eine Einschränkung auf die acht Verben.

[Versuchsplan](h97-head-protocol.md) · [Daten](h97-head.tsv) ·
[Auswertung](tools/h97_head.py) · [Rust-Projektion](../../src/model/fast_training/fitted_head.rs)

## Ergebnisse auf denselben H95-Testgeschichten

Wir frieren drei frisch initialisierte 1.000er-Netze ein. Jeder Lauf erhält
die nativen 250 zentrierten Eingänge für 256 Trainingsgeschichten und
je 64 getrennte Validierungs- und Testgeschichten. Die richtigen bisherigen
Tokens werden vorgegeben. Bei einem Paar unterscheiden sich die Präfixe
nur im Tier. Die Paarspalte zählt zwei richtige Entscheidungen über den
gesamten Wortschatz. Beide Verlustspalten messen ungewichtete Nats je Ziel.

| Schreibung | Fit | Verben / 192 | Paare / 96 | Verbverlust | Gesamtverlust |
|---|---|---:|---:|---:|---:|
| Fast | All | 110 | 28 | 1,310 | 0,975 |
| Fast | W32 | 120 | 35 | 1,285 | 0,938 |
| Fast | Verb | 134 | 49 | 1,231 | 740,231 |
| Fast | Raw | 28 | 2 | 2,120 | 1,228 |
| Aus | All | 24 | 0 | 2,230 | 0,746 |
| Aus | W32 | 24 | 0 | 2,451 | 0,807 |
| Aus | Verb | 29 | 0 | 2,922 | 3.116,120 |
| Aus | Raw | 18 | 0 | 2,168 | 1,204 |

**All und Raw.** Beide verwenden exakt dieselbe regularisierte
Kreuzentropie und beginnen mit null gesetzten Kopfparametern. Die
nachträgliche Kontrolle Raw verzichtet auf Vorkonditionierung. Bei den
Seeds 13501–13503 löst All mit Fast 8, 10 und 10 Paare, Raw löst 0, 1
und 1. Auf der Validierung ergeben sich zusammen 35 und 4 richtige Paare.
Alle Fits erreichen die Grenze von 300 L-BFGS-Schritten. Der Unterschied
betrifft das Ergebnis bei diesem Iterationslimit. Eine Konvergenz zum
Optimum ist damit nicht belegt.

**W32 und Verb.** W32 gewichtet das Tierverb beim Fit 32-fach. Verb nutzt
nur die Verbposition zur Anpassung desselben 135er-Kopfs. Bei Fast treffen
All, W32 und Verb alle 768 Trainingsverben. Die extrem hohen Gesamtverluste
von Verb zeigen die Kosten der Spezialisierung. Die übrigen 21 Positionen
erhalten kein Trainingsgewicht, und einzelne falsche Logits werden dort
sehr groß. Ohne Schreibung ändert sich in keinem Testpaar das vorhergesagte
Wort beim Austausch des Tiers.

**Abgrenzung.** Das Ergebnis zeigt, dass ein gemeinsamer nativer Kopf im
festen Fast-Zustand nutzbare Kontextinformation findet. Der globale Verlust
bleibt höher als bei deaktivierter Schreibung im All-Fit und als beim
[gemeinsamen Training in H95](h95.md). Gegenüber H95 ändern sich zusätzlich
das Festhalten des Netzes, Optimierer, Regularisierung und Rechenbudget.
Der Vergleich von All mit Raw isoliert die Koordinatenwahl innerhalb
dieser Diagnose.

## Numerik und Prüfung

Die Rechnung in transformierten Koordinaten erhält die L2-Strafe auf
ursprüngliche Gewichte und Bias. Vor dem Test rechnen wir in die native
Matrix und den Bias zurück. Das Skript vergleicht die Trainingslogits
vor und nach dieser Umrechnung in FP64. Die maximale absolute Abweichung
zwischen FP64 und der tatsächlich ausgewerteten FP32-Projektion beträgt
bei All weniger als 0,0004 und über sämtliche Fits weniger als 0,0073.
Die TSV enthält unter `grad_inf` die maximale absolute Gradientenkoordinate
im jeweiligen Optimierungsraum. Die Normen verschiedener Koordinatensysteme
sind nicht direkt vergleichbar.

```bash
python3 -B docs/benchmarks/tools/h97_head.py docs/benchmarks/h97-head.tsv
cargo test --locked --release --lib fitted_head
cargo build --locked --release --example fit_native
out=$(mktemp -d)
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
  python -B docs/benchmarks/tools/h97_head.py "$out/head.tsv" --reproduce --jobs 3
cmp "$out/head.tsv" docs/benchmarks/h97-head.tsv
```

Der Rust-Test prüft bitgenaue Projektion mit den Originalgewichten und
die Ablehnung ungültiger Dimensionen oder Werte. Andere numerische
Bibliotheken und CPUs können zu abweichenden L-BFGS-Verläufen führen.
