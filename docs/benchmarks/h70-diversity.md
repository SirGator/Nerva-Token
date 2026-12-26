# H70-K · Kann ein Lesekopf auf unbekannte Störfolgen übertragen?

**Mehr verschiedene Folgen im Training helfen, solange die Ablenkung
ähnlich aufgebaut bleibt.** Nach 64 unbekannten gemischten Fülltokens
löst der durchgehend aktive Graph 50,98 % der Änderungsfälle vollständig,
wenn der Kopf auf 216 verschiedenen Störfolgen trainiert wurde. Mit
vier Trainingsfolgen sind es 24,38 %. Bei periodischer Ablenkung
erreicht derselbe Kopf mit 216 Trainingsfolgen nur 1,90 %.

[Vorabplan](h70-diversity-protocol.md) · [15.600 Messzeilen](h70-diversity.tsv) ·
[5.460 Trefferlisten](h70-robust.tsv) · [Zusatzversuch](h70-periodic-protocol.md) ·
[5.400 weitere Messzeilen](h70-periodic.tsv)

![Durchgehende Verarbeitung nach 64 Fülltokens. Links steigt die Trefferquote mit der Vielfalt im Training. Rechts werden verschiedene Trainingspläne auf gemischten und periodischen Testfolgen verglichen.](h70-diversity.png)

Links sind alle Köpfe auf denselben zehn Graphen ausgewertet. Rechts
nutzen wir zehn neue Graphen und eine neue zyklische Testreihenfolge.
Beide Teile zeigen den durchgehenden Lauf bei 64 Fülltokens.

## Was haben wir verändert?

In [H70-J](h70-continuous.md) hing die Leistung des Lesekopfs stark
davon ab, ob er die genaue Füllfolge kannte. Jetzt trainieren wir einen
festen linearen Kopf über mehrere Folgen, Verzögerungen und Änderungen.
Pro Graph und Trainingsplan beantwortet dieser eine Kopf alle Testfragen.
Die [Schreibregel](h70-joint.md), die 128 Neuronen und 2.048 Kanten,
die Dynamik des Netzes und das Trainingsbudget bleiben gleich. Im Test
erhalten die Köpfe innerhalb einer Abfragebedingung dieselben neuronalen
Antworten. Sie haben keinen Zugriff auf die Kennung der Folge. Es gibt
keine Schreibpause.

Alle Köpfe sehen beim Training dieselben 54 Belegungen in je vier
Reihenfolgen mit den Längen 0, 16 und 64. Das ergibt je Kopf 36.432
gewichtete Beispiele. Wir variieren, wie viele verschiedene Füllfolgen
auf die 216 Präfixe verteilt werden. Jeder der vier Pläne D1 bis D216
wird mit drei verschiedenen Vorräten wiederholt. Legacy ist die feste
Zuteilung nach Rotation aus J und hat nur einen Durchlauf. Für alle
Pläne prüfen wir dieselben 15 zurückgehaltenen Belegungen in 16
neuen Präsentationsreihenfolgen.

**Ein vollständiger Änderungsfall** verlangt zwölf richtige Antworten.
Zuerst lesen wir alle vier Werte. Dann ersetzen wir in zwei unabhängigen
Fortsetzungen denselben Wert durch je eine seiner beiden Alternativen.
Alle vier Antworten müssen in jeder Fortsetzung stimmen. So fällt auch
eine Strategie durch, die nur die alte Belegung bewahrt.

## Hauptversuch mit 16 unbekannten gemischten Folgen

Jeder Viererblock enthält alle vier Schlüssel in neu gemischter
Reihenfolge. Je Länge zählen wir 460.800 Änderungsfälle pro D-Plan
und 153.600 für Legacy. Die Spalten mit 0, 16 und 64 zeigen den Anteil
vollständig gelöster Änderungsfälle.
Die letzte Spalte erfasst nur den Abruf vor der Änderung.

| Abfragestart | Plan | 0 Tokens | 16 Tokens | 64 Tokens | Vierergruppe bei 64 |
|---|---|---:|---:|---:|---:|
| Aus Ruhe | Legacy | 57,31 % | 41,21 % | 23,86 % | 51,90 % |
| Aus Ruhe | D1 | 61,24 % | 28,63 % | 4,94 % | 19,39 % |
| Aus Ruhe | D4 | 58,25 % | 46,15 % | 22,44 % | 50,78 % |
| Aus Ruhe | D24 | 56,64 % | 53,53 % | 44,09 % | 76,01 % |
| Aus Ruhe | D216 | 55,92 % | 54,58 % | 48,88 % | 79,96 % |
| Durchgehend | Legacy | 66,93 % | 45,58 % | 24,48 % | 51,72 % |
| Durchgehend | D1 | 70,12 % | 31,56 % | 5,90 % | 21,20 % |
| Durchgehend | D4 | 67,41 % | 51,35 % | 24,38 % | 52,13 % |
| Durchgehend | D24 | 66,40 % | 60,36 % | 46,21 % | 76,07 % |
| Durchgehend | D216 | 65,93 % | 61,90 % | **50,98 %** | 79,67 % |

Die Zählung umfasst je Länge dieselben zehn Graphen. Wiederholungen und
Füllfolgen auf einem Graphen sind keine unabhängigen Initialisierungen.
Bei Länge null sind die Eingaben über Füllfolgen identisch.
Beim Abruf aus Ruhe (Open) wird nur die Spur übernommen. Bei LiveOpen
bleibt auch der neuronale Zustand bis zur Frage erhalten.

### Vorab festgelegte Entscheidungen

Für jeden Graphen mitteln wir über die jeweiligen Füllfolgen und
Trainingswiederholungen. Die Schwelle liegt bei acht von zehn Graphen.

| Testmenge und Abfrage | Primärkriterium D216 gegenüber D4 | Ursprünglicher Abruf | Änderung gegenüber Legacy |
|---|---:|---:|---:|
| Gemischt, aus Ruhe | 7/10 | 10/10 | 10/10 |
| Gemischt, durchgehend | **8/10** | 10/10 | 10/10 |
| Periodisch, aus Ruhe | 0/10 | 1/10 | 0/10 |
| Periodisch, durchgehend | 0/10 | 3/10 | 0/10 |

Bei gemischten Folgen steigen die vollständigen Änderungen nach 64
Tokens bei jedem Graphen in beiden Abfragebedingungen um mehr als die
geforderten fünf Prozentpunkte. Auch die Quote der Fälle mit beiden
neuen Werten richtig und das Ergebnis nach 16 Tokens erfüllen die
jeweiligen Bedingungen.
Den Ausschlag gibt der **sofortige Abruf mit Änderung**. Ohne Ablenkung
verliert D216 gegenüber D4 bei drei Graphen aus Ruhe und zwei Graphen
im durchgehenden Lauf mehr als die erlaubten drei Prozentpunkte.

Durchgehend steigen bei 64 Tokens die vollständigen Fälle von 112.362
auf 234.903 von jeweils 460.800. Beide neuen Werte stimmen in 82,01 %
der Fälle gegenüber 67,81 % bei D4. Alle sechs Antworten zu unveränderten
Werten bleiben in 69,32 % gegenüber 46,52 % richtig. Der Zugewinn zeigt
sich in jedem der drei Trainingsvorräte. Die vollständigen Treffer liegen
bei D216 zwischen 50,85 % und 51,18 %, bei D4 zwischen 24,33 % und 24,48 %.

## Was funktioniert bei jeder einzelnen Folge?

Für jede der 240 Vierergruppen pro Graph und Trainingswiederholung
prüfen wir, ob alle vier Werte vor der Änderung bei **jeder** der
16 gemischten Folgen strikt den höchsten Score erzielen. In der
[Trefferliste](h70-robust.tsv) steht ein Bit pro Gruppe, beginnend
mit dem höchstwertigen Bit der ersten Hexziffer. Die Kennung 0 steht
für die unmittelbare Abfrage, alle anderen für 64 Fülltokens.
Wir schneiden die Treffermengen vor dem Zusammenfassen der Graphen
und Wiederholungen.

| Plan | Aus Ruhe bei allen 16 | Durchgehend bei allen 16 |
|---|---:|---:|
| D1 | 6 / 7.200 | 19 / 7.200 |
| D4 | 24 / 7.200 | 46 / 7.200 |
| D24 | 945 / 7.200 | 981 / 7.200 |
| D216 | 1.549 / 7.200 | 1.553 / 7.200 |

Durchgehend sind bei D216 im Mittel 79,67 % der Vierergruppen richtig.
Nur **21,57 %** bleiben bei allen 16 Folgen korrekt. Bei D4 sind es
0,64 %. Von den 1.553 über alle Folgen stabilen Gruppen waren 1.548
auch sofort strikt richtig. Dieser Test umfasst nur die Ausgangswerte.
Er gibt keine Garantie für eine weitere unbekannte Folge.

## Zusatzversuch zur periodischen Ablenkung

Im ersten Belastungstest mit vier zyklischen Verschiebungen der Folge
3, 4, 5, 6 erreicht D216 bei 64 Tokens nur 1,18 % vollständige Fälle
aus Ruhe und 1,90 % durchgehend. Die vier Schlüssel kommen genauso
häufig vor wie bei den gemischten Folgen. Diese Beobachtung führte
zum [separat geplanten Zusatzversuch](h70-periodic-protocol.md).

Dafür haben wir mit zehn neuen Graphen den durchgehenden Lauf wiederholt.
Wir testen alle vier Startphasen der Folge 3, 5, 4, 6. Pro Trainingsplan
werden 20 der 216 gemischten Füllfolgen durch periodische Folgen ersetzt.
Bei Other bleibt die gesamte Testreihenfolge einschließlich aller ihrer
Rotationen ausgeschlossen. Bei Seen ersetzen wir vier der anderen
Perioden durch die vier Testphasen. Nur dieser Kontrollkopf kennt die
konkreten periodischen Testfolgen.

| Kopf | Gemischt bei 0 | Gemischt bei 16 | Gemischt bei 64 | Periodisch bei 16 | Periodisch bei 64 |
|---|---:|---:|---:|---:|---:|
| Random · keine Ersetzung | 68,57 % | 67,22 % | 56,99 % | 59,99 % | 4,11 % |
| Other · andere Perioden | 66,93 % | 65,72 % | 54,95 % | 55,87 % | 5,35 % |
| Seen · Testfolge enthalten | 67,24 % | 65,76 % | 54,81 % | 58,41 % | 20,96 % |

Bei 64 periodischen Fülltokens steigt die Zahl vollständiger Fälle
von 4.736 auf 6.168 von 115.200. Nur **einer von zehn Graphen** erreicht
mindestens fünf Prozentpunkte Zugewinn bei höchstens drei Punkten
Rückstand auf jeder gemischten Länge. Das verfehlt die vorab festgelegte
Schwelle von acht Graphen. Seen erreicht 24.150 Treffer. Seine höhere
Quote setzt Kenntnis dieser konkreten Folge im Training voraus.
Wir haben im Zusatzversuch nur eine neue zyklische Reihenfolge mit
Periode vier geprüft.

## Warum der Lesekopf eine Rolle spielt

Innerhalb jeder Abfragebedingung erhalten die Köpfe dieselben neuronalen
Antworten. Die höheren Trefferquoten zeigen, dass der Abruf bei
unbekannten Folgen besser trainiert werden kann. Sie belegen keine
zusätzliche Speicherkapazität der Synapsen.

Für einen festen Kopf sei $t$ der richtige Wert und $i$ eine Alternative.
Beim Wechsel von der Antwort $x$ zur Antwort $x'$ gewinnt $t$ genau
dann strikt, wenn für jede Alternative $i\ne t$ gilt

$$
\sum_j (w_{ij}-w_{tj}) (x'_j-x_j) a_j
< \mathrm{score}_t(x) - \mathrm{score}_i(x).
$$

Die linke Seite misst, wie viel die Alternative gegenüber dem Ziel
aufholt. Rechts steht der anfängliche Vorsprung des Ziels. Hier ist
$a_j$ der feste Skalierungsfaktor der Standardisierung. Zentrierung
und Bias fallen in der Differenz der Änderungen weg. Der
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/3defec1/Token/Stability/Attention.lean#L384)
gilt für reelle Arithmetik. Die Trefferlisten prüfen die strikte
Rangfolge der tatsächlich berechneten Scores. Sie schließen
Gleichstände aus. Der Beweis macht keine Aussage über Rundung oder
die Verteilung künftiger Eingaben.

## Grenzen und Konsequenz

Das Ergebnis spricht für abwechslungsreiche Störfolgen beim Training
des Lesekopfs auf dieser Aufgabe. Der Test umfasst vier Schlüssel und
drei Werte. Geänderte Endbelegungen können mit Trainingsbelegungen
übereinstimmen. Wir messen keine freie Textgenerierung. Weder die
Schreibregel noch der Standard des Sprachmodells wurden geändert.

Als nächsten Schritt bietet sich ein direkter Test auf wiederkehrende
Übergänge an. Wir können die Länge identischer Wiederholungen bei
gleichen Symbolhäufigkeiten variieren und messen, ob die Spur dabei
an ihre Begrenzung stößt. Ein Vergleich mit einer lokal gedämpften
Schreibregel müsste erneut echte Ersetzungen und den Erhalt der
anderen Werte prüfen. Die vorliegenden Messungen klären die Ursache
des Einbruchs bei periodischen Folgen noch nicht.

[H70-L](h70-repetition.md) untersucht diese Wiederholungen mit
direkten Messungen der lokalen Schreibbeiträge und zwei Formen
synaptischer Schreibhemmung.

## Reproduktion

Token `6545b64`, NERVA `fbe3172`, NERVA_Math `3defec1`.
Die Rohdaten und Auswertungen wurden auf der CPU mit Rust 1.101.0
und Python 3.14.10 bytegleich wiederholt. Bash im Token-Repository
mit NERVA als Nachbarverzeichnis. Die Grafik benötigt optional
Matplotlib 3.11.2.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{cells,masks,periodic}
bin=target/release/examples/key_value_recall
tools=docs/benchmarks/tools
cargo build --locked --release --example key_value_recall
for seed in {2201..2210}
do
  for boundary in Open LiveOpen
  do
    id="$seed-$boundary"
    "$bin" --h70-diversity "$seed" "$boundary" "$out/masks/$id.tsv" > "$out/cells/$id.tsv"
  done
done
for seed in {2601..2610}
do
  "$bin" --h70-periodic "$seed" > "$out/periodic/$seed.tsv"
done
python3 -B "$tools/h70_diversity_report.py" --combine "$out"/cells/*.tsv > "$out/diversity.tsv"
python3 -B "$tools/h70_robust_report.py" --combine --reference "$out/diversity.tsv" \
  "$out"/masks/*.tsv > "$out/robust.tsv"
python3 -B "$tools/h70_periodic_report.py" --combine "$out"/periodic/*.tsv > "$out/periodic.tsv"
for name in diversity robust periodic
do
  cmp "$out/$name.tsv" "docs/benchmarks/h70-$name.tsv"
  python3 -B "$tools/h70_${name}_report.py" "$out/$name.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die [Grafik](tools/h70_diversity_plot.py) lässt sich mit
`python3 -B docs/benchmarks/tools/h70_diversity_plot.py` aus den
drei archivierten Tabellen neu erzeugen.
