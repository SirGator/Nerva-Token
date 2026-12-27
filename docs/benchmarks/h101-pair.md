# H101 · Kann ein Paarverlust die direkte Verbvorhersage verbessern?

**Beide Varianten lösen nach 1.024 Updates kein einziges Testpaar
vollständig.** Der Zusatzverlust verfehlt damit das vorab gesetzte
Ziel von mindestens sieben zusätzlichen Paaren je Initialisierung.
Er erhöht den mittleren Sprachverlust in jedem der drei Läufe.

[Versuchsplan](h101-pair-protocol.md) · [Messwerte](h101-pair.tsv) ·
[Trainingsprogramm](../../examples/h101_direct_pairs.rs)

## Verbwahl im gesamten Wortschatz

Das direkte Netz erhält den Anfang der Geschichte mit einem Tier an
Position 10. Das Verb an Position 19 muss die höchste Bewertung unter
allen 135 Tokens erreichen. Ein vollständiges Paar verlangt dies für
beide Tierwechsel desselben Satzrahmens. Im ersten Arm trainieren wir
mit der Kreuzentropie an allen Positionen. Im zweiten kommt der
[Paarverlust aus H97](h97-paired-protocol.md) mit Gewicht 16 hinzu.

Die folgenden Testwerte bündeln drei Initialisierungen. Die NLL misst
den mittleren negativen Logarithmus der Wahrscheinlichkeit des richtigen
Tokens in Nats je Ziel. Die Treffer zählen absolute Vorhersagen. Die
zusätzlichen Zeilen ohne Schreibung verwenden dieselben trainierten
Modelle, setzen aber die Fast-Schreibstärke erst bei der Auswertung auf null.

| Paargewicht | Schreibung | Treffer / 4.224 | NLL | Verben / 192 | Verb-NLL | Paare / 96 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | aktiv | 1.196 | 3,36064 | 1 | 4,29366 | 0 |
| 16 | aktiv | 1.049 | 3,75719 | 0 | 4,87770 | 0 |
| 0 | aus | 1.203 | 3,37665 | 1 | 4,27748 | 0 |
| 16 | aus | 1.032 | 3,81958 | 0 | 4,93076 | 0 |

## Was die Zuordnung zweier vorgegebener Verben misst

Eine zweite Auswertung fragt, ob die Summe der beiden passenden
Verblogits größer ist als bei vertauschter Zuordnung. Dabei bleiben
alle anderen Tokens außer Betracht. Schon sehr kleine Unterschiede
genügen. Bei Seed 13501 gewinnt die passende Zuordnung mit Paarverlust
in allen 32 Testpaaren. Zugleich gewinnt keines der 64 richtigen Verben
unter allen 135 Tokens.

| Seed | Richtige Zuordnung / 32 bei Gewicht 0 → 16 | Gesamt-NLL bei Gewicht 0 → 16 |
|---:|---:|---:|
| 13501 | 18 → 32 | 3,51561 → 3,83580 |
| 13502 | 21 → 15 | 3,31912 → 3,79406 |
| 13503 | 18 → 25 | 3,24718 → 3,64171 |

Über die drei Seeds steigt diese Zahl im Test von 57 auf 72 von 96.
Der Effekt wechselt zwischen den Seeds das Vorzeichen. Auch ohne
Fast-Schreibung ergeben sich 57 und 70 richtige Zuordnungen. Auf der
**Validierung** liegen vor dem ersten Update bereits 73 richtige
Zuordnungen vor, am Ende sind es 56 und 70. Die Zählung allein belegt
daher keinen Erwerb einer zuverlässigen Verbwahl.

## Aufwand und Kontrolle

Je Seed und Arm fallen 90.112 reguläre Trainingsziele an. Der Paarverlust
erfordert zusätzlich 77.824 Eingabetokens, weil das Modell die vier
Präfixe eines Batches erneut durchläuft. Dadurch steigt der Aufwand im
Vorwärtslauf um 86,36 %, von 360.448 auf 671.744 Ticks. Jeder Lauf hat
1.024 Optimierungsschritte. Die Vergleichszahlen beschreiben weder die
Wandzeit noch den Aufwand der Rückwärtsrechnung.

Am Start stimmen je Seed Validierungsverlust, Gesamttreffer, richtige
Verben und vollständige Paare mit der Fixed-Variante der
[Phasenstudie](h101-training-protocol.md) überein. Hier bleibt die
Lernrate für Graph und Zellparameter durchgehend bei 0,001 und die
zusätzliche lokale Oja-Regel entfällt. Alle Testwerte beruhen auf
vorgegebenen Präfixen. Die drei Starts sehen dieselben Geschichten.
Damit sind die 96 Paarauswertungen statistisch abhängig.

## Reproduktion im Tokenrepo

~~~bash
cargo build --locked --release --example h101_direct_pairs
set -euo pipefail
out=$(mktemp -d)
export out
cp target/release/examples/h101_direct_pairs "$out/run"
echo "H101 $out"
for seed in 13501 13502 13503; do
    for weight in 0 16; do printf '%s %s\n' "$seed" "$weight"; done
done | xargs -P 6 -n 2 bash -ec '
    "$out/run" "$1" "$2" > "$out/$1-$2.tsv"
' _
awk 'FNR>1 || NR==1' "$out"/1350?-*.tsv > "$out/pair.tsv"
cmp "$out/pair.tsv" docs/benchmarks/h101-pair.tsv
~~~
