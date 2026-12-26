# H70-H · Was ändert die Auswahl auf zehn Initialisierungen?

**Die neue Leseregel lässt die Spur fast vollständig durch.** Nach
64 Fülltokens löst sie 9.885 von 38.400 Fällen vollständig. Offenes
Lesen löst 9.886, die bisherige Regel aus [H70-G](h70-read.md) nur
4.988. Damit erklärt die Rückkehr zum offenen Lesen das Ergebnis gut.
Ein zusätzlicher Nutzen der aktivitätsabhängigen Auswahl ist in diesem
Versuch nicht belegt.

[Vorabplan](h70-multigraph-protocol.md) · [Suche](h70-multigraph-fit.tsv) ·
[Validierung](h70-multigraph-validation.tsv) · [Abschlusstest](h70-multigraph.tsv) ·
[Auswertung](tools/h70_multigraph_report.py)

## Drei Entscheidungen

| Vorab festgelegtes Kriterium | Ergebnis | Urteil |
|---|---|---|
| Validierungsfehler gegenüber G senken und nah am offenen Lesen bleiben | 10/10 | Erfüllt |
| Vollständige Treffer gegenüber G um mindestens fünf Prozentpunkte steigern und bei allen Längen nah am offenen Lesen bleiben | A 10/10, B 7/10 | Nur in A erfüllt |
| Bei Länge 64 mindestens fünf Punkte über offenem und statischem Lesen liegen und die kurzen Längen erhalten | A 0/10, B 0/10 | In keiner Gruppe erfüllt |

Die Schwelle war acht von zehn Initialisierungen **je Gruppe**.
Die zusammengefasste Quote kann diese getrennten Entscheidungen
nicht ersetzen.

## Wie gemessen wurde

Die [Suche](tools/h70_fit_multigraph.py) verwendet dieselben 31
Bewertungen wie G, nun mit zehn Initialisierungen pro Kandidat. Die
Kandidaten späterer Suchschritte hängen von den bisherigen Gewinnen ab.
Die beiden Originalseeds sind in den zehn enthalten. Zehn weitere
Initialisierungen prüfen die unveränderte Validierungsaufgabe. Zwei
getrennte Gruppen mit je zehn weiteren Initialisierungen bilden den
Abschlusstest. Die [zyklische Topologie](../../src/model.rs) bleibt
gleich. Wir variieren die Initialisierung des Netzes.

Das Netz verarbeitet vier Zuordnungen und anschließend einzelne Schlüssel
als Ablenkung. Nach einer Änderung muss es den neuen Wert und die übrigen
drei Werte korrekt wiedergeben. Ein vollständiger Treffer verlangt alle
vier Antworten vor der Änderung und alle vier nach jeder der zwei
möglichen Änderungen desselben Schlüssels. Die Aktivität wird jeweils
vor der Abfrage zurückgesetzt. Nur die temporären Synapsenspuren bleiben.

Die fünf Leseparameter werden nach der Suche eingefroren. Jeder Graph
erhält pro Arm einen auf den Trainingsbelegungen angepassten linearen
Lesekopf. Die Löschkontrolle übernimmt den Kopf von Multi. Der Versuch
prüft die Übertragbarkeit der **Leseregel** mit neu angepasstem Kopf.
Die Schreibregel aus F, die drei trainierten Längen, die Testbelegungen
und die Grammatik bleiben gleich. Geänderte Endbelegungen können mit
dem Training überlappen. Das Ergebnis gilt für diese synthetische
Aufgabe. Eine Verbesserung der Sprachqualität lässt sich daraus
nicht ableiten.

## Was die Suche ausgewählt hat

Die Auswahl wurde [vor der Validierung eingefroren](https://github.com/SirGator/Nerva-Token/commit/c092406).
Für begrenzte Quellaktivität x, Zielaktivität y und Spur s gilt

    Pair    r = sigmoid(6 − 12 |x| + 16 |y|)
    Multi   r = sigmoid(6 + 8 |x| + 4 |y| + 6 |s / 0,9|)
    Static  r = sigmoid(6 + 6 |s / 0,9|)
    Offen   r = 1

Die alte Regel Pair kann die Spur bei hoher Aktivität der Quelle und
geringer Aktivität des Ziels stark abschwächen. Bei Multi und Static
ist jedes zusätzliche Glied im Argument der Sigmoidfunktion positiv
oder null. Damit bleiben beide Regeln mindestens zu 99,7527 % offen.

Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/f757efb/Token/Memory/SynapticTrace.lean)
begrenzt auch die Abweichung des Übertragungsfaktors von der offenen
Regel. Für dieselbe Spur gilt in reeller Arithmetik

    |(1 + r s) − (1 + s)| ≤ 0,9 / (6 exp(7)) < 0,000137.

Die Schranke gilt pro Kante und Schritt. Spätere Netzaktivitäten,
Spuren und diskrete Antworten können abweichen.

## Validierung auf zehn weiteren Initialisierungen

Kleinere mittlere negative Log-Likelihood (NLL) ist besser.
Die Validierungsbelegungen und Füllfolgen sind identisch zur Suche.

| Leseregel | NLL in Nats |
|---|---:|
| Pair | 0,417583953 |
| Static | 0,348765794 |
| OpenRead | 0,348696404 |
| Multi | 0,348693944 |

Multi übertrifft Pair auf allen zehn Initialisierungen. Gegenüber
OpenRead zeigt sich eine niedrigere NLL bei fünf und eine höhere
bei fünf Initialisierungen. Der größte absolute Abstand pro
Initialisierung beträgt 0,000031 Nats.

## Abschlusstest auf den zwei neuen Gruppen

Vollständige Treffer in Prozent. Pro Spalte gehen 19.200 Fälle ein.
Die beiden Füllfolgen bei Länge null sind identisch. Mehrere Fälle
teilen ein Präfix. Die Initialisierung ist die Einheit der Auswertung.

| Leseregel | A · 0 | A · 16 | A · 64 | B · 0 | B · 16 | B · 64 |
|---|---:|---:|---:|---:|---:|---:|
| OpenRead | 57,67 | 47,42 | 34,66 | 61,24 | 52,56 | 16,83 |
| Pair | 47,71 | 40,20 | 18,26 | 47,47 | 35,65 | 7,72 |
| Static | 57,67 | 47,42 | 34,60 | 61,19 | 52,52 | 16,84 |
| Multi | 57,68 | 47,42 | 34,65 | 61,24 | 52,57 | 16,83 |
| Erased | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |

Nach 64 Fülltokens liegt Multi auf 19 von 20 Initialisierungen über
Pair. Für die verlangten fünf Punkte fehlen in Gruppe B drei Erfolge.
Seed 1521 verliert 0,57 Punkte, 1529 gewinnt 4,11 und 1530 gewinnt
1,61 Punkte. Gegenüber OpenRead gewinnt Multi bei drei Initialisierungen,
verliert bei fünf und erreicht bei zwölf genau dieselbe Trefferzahl.
Der Abstand pro Initialisierung beträgt höchstens 0,16 Prozentpunkte.

A und B unterscheiden sich in **Initialisierungen und Füllfolgen**.
Der große Abstand ihrer Trefferquoten lässt sich anhand dieser
Messung keiner der beiden Ursachen einzeln zuordnen.

## Zusatzanalyse · Sind zehn Initialisierungen der Grund für die Verbesserung?

Dafür reicht der Vergleich mit der ursprünglichen Zweiergruppe nicht aus.
Wir haben nach der Hauptvalidierung [fünf Paarvergleiche](h70-multigraph-pairs-protocol.md)
festgelegt. Jedes Paar der Suchgruppe erhielt seine eigene
[vollständige Suche](h70-multigraph-pairs-fit.tsv) und wurde
[auf denselben zehn Validierungsgraphen geprüft](h70-multigraph-pairs-validation.tsv).
Die erste Suche reproduziert alle 31 Kandidaten und NLL-Werte aus G.

| Paar | Gewählte Koeffizienten | Mittlere NLL | Besser als OpenRead |
|---|---|---:|---:|
| 881, 883 | 6, −12, 16, 0, 0 | 0,417584 | 0/10 |
| 1201, 1202 | 6, −4, 0, 6, 0 | 0,349097 | 4/10 |
| 1203, 1204 | 6, 16, 0, 6, 16 | 0,348693 | 5/10 |
| 1205, 1206 | 6, 16, 8, 24, −8 | 0,348693 | 7/10 |
| 1207, 1208 | 6, 0, 0, 0, 0 | 0,348830 | 3/10 |

Das ursprüngliche Paar schneidet ungewöhnlich schlecht ab. Die anderen
vier Zweiergruppen liegen im Mittel jeweils weniger als 0,0005 Nats
vom offenen Lesen entfernt. Die Gruppen stammen alle aus der einen
Zehnergruppe. Die optimale Zahl von Initialisierungen bleibt offen.

## Zusatzanalyse · Welche Rolle spielt die Reihenfolge der Ablenkung?

In der [Kreuzkontrolle](h70-multigraph-cross-protocol.md) erhält
jede der 20 Initialisierungen beide Füllfolgenpaare. Jede Folge
enthält bei Länge 64 jeden der vier Schlüssel genau 16 Mal. Es ändert
sich allein die Reihenfolge der Ablenkungen innerhalb desselben Präfixes.
Die [600 ergänzenden Messzeilen](h70-multigraph-cross.tsv) stimmen bei
Länge null und bei gelöschter Spur mit der Hauptprüfung überein.

Vollständige Treffer nach 64 Fülltokens in Prozent, je 19.200 Fälle.

| Initialisierungen | Leseregel | Folgen A (1601, 1603) | Folgen B (1607, 1609) |
|---|---|---:|---:|
| A | OpenRead | 34,66 | 12,87 |
| B | OpenRead | 39,18 | 16,83 |
| A | Multi | 34,65 | 12,89 |
| B | Multi | 39,17 | 16,83 |

Bei identischem Füllfolgenpaar erreicht die Gruppe B in beiden Fällen
mehr Treffer als Gruppe A. Die Rangfolge aus der Hauptprüfung kehrt
sich also um. **Bei jeder der 20 Initialisierungen** helfen die Folgen
A gegenüber den Folgen B, unter OpenRead im Mittel um 22,07 Punkte
und unter Multi um 22,05 Punkte.

| Füllseed | OpenRead | Multi |
|---|---:|---:|
| 1601 | 51,61 % | 51,60 % |
| 1603 | 22,23 % | 22,22 % |
| 1607 | 9,36 % | 9,36 % |
| 1609 | 20,34 % | 20,36 % |

Diese vier festen Folgen zeigen eine starke Abhängigkeit von der
Reihenfolge. Wie oft sie bei weiteren Folgen auftritt, bleibt offen.
Als Nächstes lohnt ein Versuch, der bei gleichen Symbolhäufigkeiten
frühe und späte Blöcke unabhängig vertauscht. So ließe sich prüfen,
ob der Einbruch überwiegend in den letzten Tokens oder über die
gesamte Ablenkung entsteht. Bislang bleibt offenes Lesen der Standard.

[H70-I](h70-dynamics.md) hält die gespeicherte Spur konstant und prüft
den Einfluss lokaler neuronaler und synaptischer Zustände beim Abruf.

## Reproduktion

Token `221cf8b` enthält den Rust-Versuch, die Auswertungsskripte
liegen in diesem Stand unter `docs/benchmarks/tools`. Verwendet wurden
[NERVA `25fee51`](https://github.com/SirGator/NERVA/commit/25fee51),
NERVA_Math `f757efb`, Rust 1.101.0, Python 3.14.10 und CPU-Ausführung.
Die Suche über zehn Initialisierungen, die Validierung und die 600
Zeilen der Hauptprüfung wurden in einem zweiten Lauf bytegleich
reproduziert. Die Zusatzanalysen sind explorativ.

Die folgenden Bash-Befehle laufen im Token-Repository. Für die
Paaranalyse dienen die archivierten Werte aus G und H als Referenzen.
Die Kreuzkontrolle prüft ihre 600 zusätzlichen Zeilen zusammen mit
den archivierten Ergebnissen der Hauptprüfung.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{primary,cross}
tools=docs/benchmarks/tools
bin=target/release/examples/key_value_recall
cargo build --locked --release --example key_value_recall
python3 -B "$tools/h70_fit_multigraph.py" > "$out/fit.tsv"
cmp "$out/fit.tsv" docs/benchmarks/h70-multigraph-fit.tsv
python3 -B "$tools/h70_fit_multigraph.py" --validate 6 8 4 6 0 > "$out/validation.tsv"
cmp "$out/validation.tsv" docs/benchmarks/h70-multigraph-validation.tsv

for seed in {1501..1510} {1521..1530}
do
  if [ "$seed" -le 1510 ]; then
    primary=(1601 1603)
    cross=(1607 1609)
  else
    primary=(1607 1609)
    cross=(1601 1603)
  fi
  "$bin" --h70-multigraph "$seed" "${primary[@]}" 6 8 4 6 0 > "$out/primary/$seed.tsv"
  "$bin" --h70-multigraph "$seed" "${cross[@]}" 6 8 4 6 0 > "$out/cross/$seed.tsv"
done
python3 -B "$tools/h70_multigraph_report.py" --combine "$out"/primary/*.tsv > "$out/main.tsv"
cmp "$out/main.tsv" docs/benchmarks/h70-multigraph.tsv
python3 -B "$tools/h70_multigraph_report.py" "$out/main.tsv"
python3 -B "$tools/h70_multigraph_pairs.py" "$out"
cmp "$out/pairs-fit.tsv" docs/benchmarks/h70-multigraph-pairs-fit.tsv
cmp "$out/pairs-validation.tsv" docs/benchmarks/h70-multigraph-pairs-validation.tsv
python3 -B "$tools/h70_multigraph_cross.py" --combine "$out"/cross/*.tsv > "$out/cross.tsv"
cmp "$out/cross.tsv" docs/benchmarks/h70-multigraph-cross.tsv
python3 -B "$tools/h70_multigraph_cross.py" "$out/cross.tsv"
```
