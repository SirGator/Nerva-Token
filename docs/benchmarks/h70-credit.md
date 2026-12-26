# H70-O · Wo sollte ein Vorhersagefehler die Plastizität erhöhen?

**Der Beitrag einer Synapse zum Vorhersagefehler reicht im getesteten
Modell nicht aus, um die richtige Gedächtnisspur zuverlässig zu ändern.**
Nach 64 gemischten Fülltokens löst die gezielte Verteilung 389 zusätzliche
Fälle vollständig und verliert 344 zuvor gelöste Fälle. Das ergibt 45
zusätzliche Treffer unter 38.400 Fällen. Auf fünf Graphen steigt die
Quote, auf fünf sinkt sie. **Keiner der zehn Graphen erfüllt das vorab
festgelegte Kriterium.** Die Standardarchitektur bleibt unverändert.

[Versuchsplan](h70-credit-protocol.md) · [Vorversuch H70-N](h70-prediction.md) ·
[Zusatzversuch mit einzelnen Paaren](h70-credit-pair-protocol.md)

![Bei gemischten Fülltokens gewinnt Credit im laufenden Modell netto 45 Fälle und verliert nach Wiederherstellung der Erwartung netto 206. Die Matrix rechts zeigt alle Abweichungen zur Referenz in Prozentpunkten.](h70-credit.png)

## Was wir verändert haben

In [H70-N](../../examples/key_value_recall/edge_prediction.rs) erhöht
eine unerwartete Aktivität die Schreibfreigabe für alle gedämpften
Eingänge eines Zielneurons. Welcher Eingang sollte mehr davon erhalten?
Für die beobachtete Aktivität $y$ und die Vorhersage $z=\sum_i b_i x_i$
berechnen wir den Fehler einmal mit und einmal ohne den Vorhersageterm
$c_i=b_i x_i$ jeder Synapse. Die Koeffizienten $b_i$ stammen aus dem
Zustand vor der Anpassung. Die Funktion $\operatorname{clip}$ begrenzt
auf $[-1,1]$.

$$
s_i = |y-\operatorname{clip}(z)| - |y-\operatorname{clip}(z-c_i)|.
$$

Bei positivem $s_i$ wäre die Vorhersage ohne diesen Term genauer gewesen.
Die tatsächliche Aktivität bleibt bei dieser Rechnung fest. Damit messen
wir den [Beitrag zur Vorhersage](../../examples/key_value_recall/edge_attribution.rs).
Ob dieselbe Synapse eine gespeicherte Zuordnung beeinflusst, prüfen wir
durch den anschließenden Eingriff in ihre Gedächtnisspur.

Zehn neue Graphen (9101–9110) erhalten jeweils einen mit Predict
trainierten Lesekopf. Für jeden Fall starten alle fünf Varianten im
selben Zustand mit demselben eingefrorenen Lesekopf. **Predict** bleibt
unverändert. **Credit** verschiebt Schreibstärke zum Eingang mit dem
höheren $s_i$, **Reverse** in die Gegenrichtung. Zwei Zufallsvarianten
nutzen entgegengesetzte, pro Paar ausgeloste Richtungen. Wir bilden
Paare nur innerhalb desselben Zielneurons und derselben Änderungsrichtung.

Die Auswahl verwendet weder Tokenrollen noch Zielantworten. Den
Eingriffszeitpunkt legen wir von außen fest. Der [Hauptversuch](../../examples/key_value_recall/edge_credit.rs)
ändert genau einen Schreibschritt beim zweiten Token der letzten Eingabe.
Danach verarbeitet das Netz wie gewohnt den Marker und die Abfragen.
**Live** lernt seine Erwartung durchgehend. **Restore** setzt nach den
Fülltokens nur die Vorhersagekoeffizienten auf den früheren Stand zurück.
Das ist eine Diagnose mit bekannter Grenze der Ablenkung.

## Wie viele Zuordnungen bleiben nutzbar?

Ein Gesamttreffer erfordert 20 richtige Antworten. Wir fragen alle vier
Zuordnungen vor dem Eingriff und in vier getrennten Fortsetzungen ab.
Diese enthalten jeweils eine von zwei möglichen Korrekturen, eine
Bestätigung oder ein ablenkendes Schlüsselpaar. Eine neue Bindung prüfen
wir separat. Die Fälle teilen sich Präfixe. Maßgeblich für die Entscheidung
sind die zehn Graphen.

| Fülltokens | Erwartung | Predict | Credit | Reverse | Ø Zufall A/B | Gewonnen / verloren gegenüber Predict |
|---|---|---:|---:|---:|---:|---:|
| Keine | Beide | 39,64 % | 39,06 % | 39,77 % | 39,36 % | 96 / 151 |
| 64 gemischt | Live | 23,16 % | 23,27 % | 22,80 % | 23,03 % | 389 / 344 |
| 64 periodisch | Live | 3,70 % | 3,73 % | 3,64 % | 3,65 % | 65 / 53 |
| 64 gemischt | Restore | 22,63 % | 22,09 % | 22,90 % | 22,52 % | 294 / 500 |
| 64 periodisch | Restore | 3,26 % | 3,16 % | 3,30 % | 3,23 % | 41 / 77 |

Ohne Fülltokens gibt es 9.600 Fälle, bei 64 Fülltokens je Zeile 38.400.
Credit sollte nach 64 Tokens auf mindestens acht Graphen die drei
Vergleiche jeweils um mindestens zwei Prozentpunkte übertreffen und
in keiner der fünf Teilaufgaben mehr als einen Prozentpunkt gegenüber
Predict verlieren. **In allen vier Bedingungen erfüllen 0 von 10 Graphen
diese Anforderungen.**

Bei gemischten Folgen mit **Restore** tritt der Zielkonflikt auf allen
zehn Graphen auf. Die Quote, mit der beide Korrekturen gelingen, steigt
von 49,73 % auf 50,10 %. Gleichzeitig sinkt die Quote, mit der alle sechs
übrigen Antworten in diesen beiden Fortsetzungen stimmen, von 63,32 %
auf 61,54 %. Die Gegenrichtung schützt diese Antworten besser (64,59 %)
und löst weniger Korrekturen (49,35 %).

## Ist der Eingriff groß genug, um etwas zu verändern?

Bei einer Korrektur mit gemischten Fülltokens in Live verteilen wir
24,67 % der gegenüber reiner Depression zusätzlich freigegebenen
Schreibmenge um. Im Mittel betrifft das 950,5 Synapsenpaare pro Korrektur.
Bei periodischen Folgen sind
es 946,7 Paare und 23,46 %. Der kleine Nettoeffekt im Gesamttest verdeckt
gegenläufige Änderungen einzelner Antworten.

Die [Lean-Beweise](https://github.com/SirGator/NERVA_Math/blob/e2225e9/Token/Memory/SynapticTrace.lean#L713)
zeigen für reelle Zahlen, dass $|s_i|\leq |c_i|$ gilt. Sie bestimmen die
größte in beide Richtungen zulässige Verschiebung $\delta$ nach Begrenzung
der Spuren. Beide Richtungen erhalten die Summe und ändern die Beträge
zusammen um $2|\delta|$ in der L1-Norm. Der Vorteil von Credit gegenüber
Reverse bei der mit den Scores gewichteten Schreibung ist konstruktionsbedingt
$2\delta|s_1-s_2|$. Über die Richtigkeit der Antworten folgt daraus nichts.

Nach Umrechnung in `f32` betrug die größte Abweichung der Schreibsumme
je Zielneuron und Vorzeichen im Hauptversuch rund $1{,}043\cdot10^{-7}$.
Die Toleranz lag bei $10^{-5}$. Diese Kontrolle gilt für den
Eingriff selbst. Spätere Zustände dürfen sich auseinanderentwickeln.

## Was bewirkt ein einzelnes Paar?

Nach Sichtung der Hauptmessung haben wir einen [explorativen Zusatztest](../../examples/key_value_recall/edge_credit_pair.rs)
durchgeführt. Wir vergleichen das Paar mit dem größten Scoreabstand
(**Top**) mit einem zufällig ausgewählten anderen Paar desselben
Zielneurons und Vorzeichens. Für beide gilt der kleinere verfügbare
Spielraum. Jeweils nur ein Paar ändert sich. In jeder Bedingung waren
alle 76.800 Korrekturen auswertbar.

Der Antwortabstand ist der Ausgabewert der richtigen Klasse abzüglich
des Werts der stärksten Alternative. Als Effekt messen wir die Änderung
dieses Abstands von Reverse zu Credit. Ein größerer Effekt kann auch
bedeuten, dass der Abstand weniger stark sinkt. Gleichstände im direkten
Vergleich zählen halb. Die Mittelwerte sind in Millionsteln der jeweiligen
Lesekopfeinheit angegeben. Sie sind keine Wahrscheinlichkeiten.

| 64 Fülltokens | Erwartung | Top hat größeren Effekt auf die Zielantwort | Mittlerer Effekt Top / anderes Paar | Top, übrige drei Antworten im Mittel | Top, korrekte Zielantworten gewonnen / verloren |
|---|---|---:|---:|---:|---:|
| Gemischt | Live | 53,03 % | +13,08 / −1,68 | −2,13 | 7 / 10 |
| Periodisch | Live | 50,09 % | −1,34 / −7,30 | +3,90 | 4 / 2 |
| Gemischt | Restore | 53,38 % | +26,32 / +6,73 | −65,57 | 6 / 4 |
| Periodisch | Restore | 52,54 % | +18,40 / +3,85 | −96,97 | 5 / 1 |

Bei gemischten Folgen in Live war der mittlere Scoreabstand von Top
rund 39-mal so groß wie beim Vergleichspaar. Beim Richtungswechsel
von Top wechselte die Zielantwort nur 17-mal zwischen richtig und falsch.
Mehrere gleichzeitig veränderte Paare können sich gegenseitig beeinflussen.
Der Einzelpaartest erfasst solche Wechselwirkungen nicht.

## Konsequenz für die nächste Untersuchung

Der Vorhersagefehler liefert in diesem synthetischen Abrufversuch nur
einen schwachen Hinweis darauf, **wo** eine Korrektur nützt. Offen bleibt,
ob sich die beteiligten Synapsen an ihrer früheren gemeinsamen Aktivität
erkennen lassen. Ein nächster Test könnte eine lokal fortgeschriebene
Spur dieser Aktivität mit gleich aktiven, unbeteiligten Eingängen
vergleichen. Dabei sollten Schreibmenge und Lesekopf wieder gleich
bleiben und die richtige Zuordnung erst in der Auswertung bekannt sein.
Die Übertragbarkeit auf fortlaufende Sprachgenerierung ist offen.

## Daten und Reproduktion

[Antworten](h70-credit.tsv) · [Schreibmengen](h70-credit-budget.tsv) ·
[Einzelpaare](h70-credit-pair.tsv)

Alle drei Tabellen wurden in einem zweiten Lauf mit denselben Graphen
bytegenau reproduziert. Verwendet wurden Nerva-Token `e5e62df`, NERVA
`af5616a`, Rust 1.101.0 und Python 3.14.10 auf der CPU. Im Token-Repository
lassen sich die Daten wie folgt erzeugen und prüfen.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{cells,budget,pairs}
export out
tools=docs/benchmarks/tools
cargo build --locked --release --example key_value_recall
printf '%s\n' {9101..9110}-{Live,Restore} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-credit \
    "${1%-*}" "${1#*-}" "$out/budget/$1.tsv" > "$out/cells/$1.tsv"
  target/release/examples/key_value_recall --h70-credit-pair \
    "${1%-*}" "${1#*-}" > "$out/pairs/$1.tsv"' _
for kind in credit credit-budget credit-pair
do
  case "$kind" in
    credit) dir=cells ;;
    credit-budget) dir=budget ;;
    credit-pair) dir=pairs ;;
  esac
  tool="$tools/h70_${kind//-/_}_report.py"
  python3 -B "$tool" --combine "$out/$dir/"*.tsv > "$out/$kind.tsv"
  cmp "$out/$kind.tsv" "docs/benchmarks/h70-$kind.tsv"
  python3 -B "$tool" "$out/$kind.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die Grafik entsteht mit Matplotlib 3.11.2 über
`python3 -B docs/benchmarks/tools/h70_credit_plot.py`.
Im Math-Repository (`e2225e9`) benötigt Lean die kompilierten Mathlib-Module.
Bei einer frischen Installation lädt `lake exe cache get` diese Module.
Anschließend prüft
`lake env lean -DwarningAsError=true Token/Memory/SynapticTrace.lean`
den Namensraum `SynapticCredit`.
