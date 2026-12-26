# H94 · Wie viele Hinweise überstehen einen Zwischentext?

**Bei vier variablen Hinweisen erzeugte Fast nach 128 Zwischentokens
817 von 960 Folgen vollständig richtig.** Bei 16 Zwischentokens waren
es 880 von 960. Die zusätzliche Verzögerung kostet 6,56 Prozentpunkte
bei den vollständigen Folgen und 1,64 Punkte je variablem Hinweis.

[Versuchsplan](h94-capacity-protocol.md) · [Daten](h94-capacity.tsv) ·
[Positionskontrolle](h94-capacity-rotated.tsv) · [Auswerter](tools/h94_capacity.py)

## Hauptergebnis

Ein 256er-Netz und ein gemeinsamer Lesekopf pro Seed erzeugen nach vier
Hinweisen und einem Zwischentext sieben Tokens frei. Zu jedem der vier
Plätze gehört ein Antwortwort. Nur die Zahl der variablen Plätze wechselt.
Die anderen Plätze tragen feste Standardwerte. Alle zehn Seeds sehen
dieselben sechs neuen Testtexte pro Verzögerung. Die folgenden Zellen
zeigen **korrekte variable Antworten / vollständig korrekte Folgen** in
Prozent. Pro Last und Verzögerung wurden 480, 1.440, 1.920 bzw. 960 Folgen
ausgewertet.

| Variable Hinweise | 16 Tokens | 64 Tokens | 128 Tokens |
|---:|---:|---:|---:|
| 1 | 89,17 / 87,08 | 92,08 / 90,42 | 87,92 / 81,88 |
| 2 | 92,81 / 82,08 | 94,06 / 85,00 | 90,87 / 74,31 |
| 3 | 95,40 / 82,19 | 96,30 / 84,58 | 94,38 / 75,36 |
| 4 | 97,92 / 91,67 | 97,58 / 90,31 | 96,28 / 85,10 |

Der Wechsel von einem auf vier variable Hinweise erhöht die Einzelquote
um 8,75, 5,49 und 8,36 Prozentpunkte. Bei 128 Tokens ist der Unterschied
bei allen zehn Seeds positiv. Wenn nur ein variabler Hinweis wechselt,
sind bei dieser Verzögerung mit Last 1 beide Varianten in 82,92 % der
Paare korrekt, mit Last 4 in 93,39 %. Der Wechsel von 16 auf 128 Tokens
senkt die Einzelquote bei Last 1 bis 4 um 1,25, 1,94, 1,02 und 1,64 Punkte.
Bei Last 4 betrifft der Rückgang neun der zehn Seeds.

## Welche Fehler ändern sich?

**Standardantworten.** Bei 128 Tokens und einem variablen Hinweis sind
51 von 480 Antworten fälschlich der jeweilige Standardwert (10,63 %).
Bei vier variablen Hinweisen sind es 50 von 3.840 (1,30 %). Alle übrigen
Fehler zusammen steigen von 1,46 % auf 2,42 %. Die seltenere Verwechslung
mit dem Standardwert erklärt rechnerisch den gesamten Anstieg der
Einzelquote. Wie stark die übrigen Standardwerte im Eingabestrom die
Entscheidung beeinflussen, bleibt kausal offen.

**Transfer.** Ein zweiter Kopf schließt vier der 16 Viererkombinationen
aus dem Training aus. Bei 128 Zwischentokens sinkt der exakte Erfolg auf
denselben vier Kombinationen von 194/240 auf 159/240 (80,83 auf 66,25 %).
Alle zehn Seeds verlieren. Die Einzelquote sinkt von 95,21 auf 91,46 %.
Auch bei 16 bzw. 64 Tokens verliert die exakte Quote jeweils 13,33 Punkte.
Die vier Kombinationen sind strukturiert ausgewählt und repräsentieren
keine Zufallsstichprobe aller möglichen Texte.

**Position der Antwort.** Im Hauptlauf betrafen alle 316 Wortfehler bei
vier variablen Hinweisen das Tier an erster Antwortposition. Nach
Verschiebung der Antworten um zwei Felder betreffen über alle drei
Verzögerungen weiterhin 376 von 470 Wortfehlern das Tier, jetzt an
dritter Position. Nur 39 Fehler liegen an der neuen ersten Antwort.
Bei 128 Tokens sind nach Rotation 805/960 Folgen richtig. Das Tier steht
weiterhin am Anfang der Eingabe. Eingabeposition und Wortwahl bleiben
daher als mögliche Erklärungen verbunden.

Diese Aufgabe zeigt einen Unterschied zwischen der Wiedergabe bekannter
Kombinationen und dem Transfer. Die Zahl der variablen Felder ändert
zugleich die Zahl der Standardwerte und die Häufigkeit jeder Kombination
beim Fit. Eine allgemeine Obergrenze des Gedächtnisses lässt sich aus
diesen vier Laststufen nicht ableiten.

## Reproduktion

Die folgenden Bash-Befehle erzeugen beide Läufe mit jeweils 15.120
Fortsetzungen und prüfen die vollständige Fallmenge. Mit `--by-seed`
gibt das Auswertungsskript zusätzlich die Einzelwerte je Seed aus.

```bash
cargo test --locked --release --example context_generation
cargo build --locked --release --example context_generation
mkdir -p target/h94-capacity
for seed in {13201..13210}; do
  target/release/examples/context_generation "$seed" --capacity > "target/h94-capacity/$seed.tsv"
  target/release/examples/context_generation "$seed" --capacity rotate > "target/h94-capacity/r$seed.tsv"
done
awk 'FNR > 1 || NR == 1' target/h94-capacity/132*.tsv > target/h94-capacity/full.tsv
awk 'FNR > 1 || NR == 1' target/h94-capacity/r132*.tsv > target/h94-capacity/rotated.tsv
python3 -B docs/benchmarks/tools/h94_capacity.py target/h94-capacity/full.tsv
python3 -B docs/benchmarks/tools/h94_capacity.py target/h94-capacity/rotated.tsv --rotated
cmp target/h94-capacity/full.tsv docs/benchmarks/h94-capacity.tsv
cmp target/h94-capacity/rotated.tsv docs/benchmarks/h94-capacity-rotated.tsv
```
