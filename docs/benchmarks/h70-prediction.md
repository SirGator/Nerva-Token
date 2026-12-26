# H70-N · Löst ein Vorhersagefehler gezielte Plastizität aus?

**Der Vorhersagefehler kann die Schreibung automatisch verstärken.
Das Netz lernt auch eine Erwartung, mit der es bei wiederkehrenden
Folgen Korrekturen von Bestätigungen unterscheidet. Nach 64 ablenkenden
Tokens verfehlt die Regel auf allen zehn Graphen das Ziel.**

Zwei Eingriffe grenzen den Grund ein. Erstens lässt sich die frühere
Erwartung durch Wiederherstellen der Vorhersagekoeffizienten wieder
nutzbar machen. Zweitens führt dies bei gleichem Lesekopf zwar zu mehr
gelungenen Korrekturen, zugleich gehen mehr der übrigen Zuordnungen
verloren. Die Standardarchitektur bleibt unverändert.

[Versuchsplan vor der Messung](h70-prediction-protocol.md) ·
[Lokale Dynamik](../../examples/key_value_recall/edge_prediction.rs) ·
[Lean-Modell](https://github.com/SirGator/NERVA_Math/blob/270e2e1/Token/Memory/SynapticTrace.lean#L576)

![Die mittlere Freigabe bei Korrektur und Bestätigung gleicht sich nach 64 Fülltokens an. Nach Wiederherstellung der Vorhersagekoeffizienten liegt die Rangquote in allen vier Fällen über 93 Prozent.](h70-prediction.png)

## Was automatisch geschieht

Jedes Zielneuron schätzt seine nächste Aktivität aus den Aktivitäten
$x$ der eingehenden Quellen am Ende des vorigen Tokens. Jede Kante
trägt einen flüchtigen Koeffizienten $b_i$, der anfangs null ist.
Die Vorhersage entsteht vor dem nächsten Token. Erst danach liegen
der tatsächliche Ausgang $y$ und der Vorhersagefehler vor.

$$
z=\langle b,x\rangle,\quad p=\operatorname{clip}_{[-1,1]}(z),\quad
g=\frac{|y-p|}{2},\qquad b'=b+\frac{y-z}{0.01+\|x\|^2}x .
$$

Für eine Kante zum Zielneuron wird aus dem ursprünglichen Beitrag $u$
mit bisheriger Depression $d$ der tatsächliche Schreibbeitrag

$$v=(1-d+dg)u.$$

Die Kopplung an den Fehler ist im Versuch vorgegeben. **Gelernt wird
die Erwartung.** Die Eingabe verrät weder die Tokenrolle noch den
Zeitpunkt einer Korrektur. Alle eingehenden Kanten eines Zielneurons
teilen sich den Fehler, haben aber eigenes $d$ und $u$. Die
trainierten Modellgewichte bleiben bei der Auswertung fest.

In Lean ist bewiesen, dass bei festem $d>0$ und $u\ne0$ der Betrag
$|v|$ mit dem absoluten Fehler strikt wächst. Bei perfekter Vorhersage
bleibt die Depression vollständig wirksam. Die obere Grenze ist $|u|$.
Diese Aussage gilt vor der Begrenzung der Spur. Bei wiederholtem
identischem $(x,y)$ multipliziert sich das rohe Residuum pro Schritt mit
$0.01/(0.01+\|x\|^2)$. Gleiche Tokens können im rekurrenten Netz zu
unterschiedlichen Aktivitätsvektoren führen.

## 1. Wann das Signal Korrekturen erkennt

Wie in [H70-M](h70-novelty.md) endet die Sequenz in zwei Fällen exakt
gleich, etwa mit `3→0`. Einmal war vorher `3→0` richtig, einmal `3→1`.
Die ersten beiden Werte werden ausgetauscht, ihre Häufigkeiten bleiben
gleich. Wir prüfen die erste und die zweite ursprüngliche Position des
Schlüssels getrennt. Zehn neue Graphen sehen jeweils 144 gepaarte Fälle
pro Folge. Die passive Diagnose lässt die Schreibung bei reiner Depression.

Die **Freigabe** ist der mit der zurückgehaltenen Schreibmenge gewichtete
Mittelwert von $g$. Die **Rangquote** zählt, wie oft die Freigabe bei
Korrektur größer ist als bei Bestätigung. Gleichstand zählt halb.
Beim Tausch ändern wir ausschließlich die Vorhersage und mitteln die
Wirkung über beide realisierten Aktivitätszustände. Die tatsächliche
Aktivität und die Gewichte bleiben innerhalb jedes Zustands gleich.

| Vorgeschichte | Rangquote 1. / 2. Position | Nur Erwartung getauscht, 1. / 2. | Graphen mit erfülltem Kriterium |
|---|---:|---:|---:|
| Sofort | 88,47 / 99,24 % | 88,54 / 99,24 % | 10/10 |
| 16 Durchgänge derselben sechs Tokens | 97,71 / 99,93 % | 97,64 / 99,93 % | 10/10 |
| 64 gemischte Schlüssel | 69,97 / 48,44 % | 68,65 / 59,08 % | 0/10 |
| 64 periodische Schlüssel | 67,17 / 44,32 % | 65,99 / 54,84 % | 0/10 |

Das Kriterium verlangt in **beiden** Positionen mindestens 60 % für
die reguläre Messung und den Tausch, mindestens fünf Prozentpunkte
Vorsprung gegenüber der Nullvorhersage und weniger Freigabe bei
Bestätigungen als mit Nullvorhersage. Vor dem Werttoken liegt die
Kontrolle überall bei 50 %.

Der Abstand der Freigaben ist entscheidend. Nach 16 Durchgängen
derselben Folge beträgt die mittlere Freigabe an erster Position
31,39 % bei Korrektur und 20,55 % bei Bestätigung. Nach 64 gemischten
Schlüsseln sind es 32,06 % und 31,99 %. Selbst die Bestätigung löst
jetzt mehr Freigabe aus als die Nullvorhersage mit 28,06 %.
Ein Paar aus zwei Schlüsseln ohne neuen Wert kann ebenfalls unerwartet
sein. Direkt nach den drei Paaren liegt die Rangquote einer Korrektur
gegenüber dieser Ablenkung bei nur 48,96 %.

## 2. Wie das Weiterlernen die Erwartung verändert

In einer [explorativen Zusatzmessung](h70-forecast-memory-protocol.md)
verarbeiten zwei Vorhersagemodelle exakt dieselben lokalen Aktivitäten
während der Ablenkung. Das eine startet mit den gelernten Koeffizienten,
das andere mit null. Für ihren Unterschied $\Delta=b-c$ gilt nach einem
gemeinsamen Lernschritt die in Lean geprüfte Identität

$$
\|\Delta'\|^2=\|\Delta\|^2-
\frac{0.02+\|x\|^2}{(0.01+\|x\|^2)^2}
\langle\Delta,x\rangle^2 .
$$

Der Abstand wächst unter diesen Bedingungen nie. Liegt die frühere
Differenz senkrecht zu allen späteren Eingangsvektoren, bleibt sie
vollständig erhalten. Nach 64 gemischten Schlüsseln bleiben in dieser
Messung **7,43 %** der anfänglichen quadrierten Distanz zwischen den
Koeffizienten, bei periodischen Schlüsseln **7,01 %**. Dieser Anteil
misst den Einfluss des Anfangszustands. Er lässt sich nicht in einen
Prozentsatz erhaltener Gedächtnisinhalte umrechnen.

Um die Wirkung auf das Signal zu isolieren, stellen wir unmittelbar
vor dem letzten Schlüssel ausschließlich die Koeffizienten von vor der
Ablenkung wieder her. Die Neuronenaktivität, Synapsenspuren und
Depression bleiben erhalten. Der Versuch prüft für jedes Paar, dass
die tatsächlichen Ausgänge und Fehlergewichte bei der Messung identisch
sind. Bei 64 gemischten Schlüsseln steigen die Rangquoten auf
**93,70 % und 96,27 %**, bei periodischen auf **93,58 % und 95,82 %**.
In beiden Positionen und Umgebungen vergrößert sich der mittlere
Freigabeabstand auf jedem Graphen. Die Änderung der Koeffizienten
trägt also zum Verlust des Signals bei.

## 3. Was bei tatsächlicher Schreibung gelingt

Die Regel wird ab der ersten Eingabe auch beim Training des jeweiligen
linearen Lesekopfs verwendet. Die 54 Trainingsbelegungen und 15
Testbelegungen, der D216-Plan und die 16 zurückgehaltenen Reihenfolgen
entsprechen [H70-M](h70-novelty.md). Für den Gesamttreffer müssen
alle vier Antworten vor der Änderung, je vier nach beiden möglichen
Ersetzungen und je vier nach Bestätigung und Ablenkung stimmen.
Pro Zelle der Tabelle gibt es 38.400 Fälle mit geteilten Präfixen.
Die neue Bindung wird zusätzlich an 9.600 Präsentationen geprüft.

| 64 Fülltokens | Beide Korrekturen | Übrige sechs richtig | Bestätigung | Ablenkung | Neue Bindung | Alle 20 |
|---|---:|---:|---:|---:|---:|---:|
| Gemischt · Off | 84,29 | 71,81 | 72,79 | 82,04 | 78,19 | **45,68** |
| Gemischt · Shadow | 31,84 | 61,41 | 67,25 | 83,16 | 78,35 | 12,48 |
| Gemischt · Predict | 44,98 | 68,23 | 73,39 | 84,71 | 84,04 | 23,45 |
| Gemischt · Uniform | 47,07 | 84,88 | 82,91 | 94,39 | 92,16 | 33,16 |
| Gemischt · Zero | 38,16 | 78,92 | 80,45 | 92,22 | 89,66 | 24,31 |
| Periodisch · Off | 42,31 | 13,80 | 16,23 | 12,51 | 14,04 | 1,67 |
| Periodisch · Shadow | 27,24 | 27,27 | 38,53 | 37,66 | 35,76 | 3,16 |
| Periodisch · Predict | 34,59 | 28,63 | 38,98 | 34,12 | 38,95 | 4,30 |
| Periodisch · Uniform | 39,20 | 47,64 | 57,20 | 60,86 | 59,57 | **11,46** |
| Periodisch · Zero | 31,32 | 26,85 | 36,27 | 33,00 | 32,33 | 3,77 |

Alle Angaben in Prozent. Off verwendet die gelernte Schreibregel ohne
zusätzliche Hemmung, Shadow die Depression aus L. Predict gibt lokal
nach Vorhersagefehler frei, Zero nach Aktivitätsstärke. Uniform verteilt
die gleiche zusätzliche Schreibmenge mit einem gemeinsamen Freigabefaktor.
Diese Gleichheit gilt bei identischem Start vor Rundung und Begrenzung.
Spätere Verläufe können auseinanderlaufen.

Bei 64 erfüllt **kein Graph** in einer der beiden Umgebungen alle
vorgegebenen Verhaltenskriterien. Die lokale Verteilung der Freigabe
liegt im Mittel deutlich unter Uniform. Jede Variante hat einen separat
trainierten Lesekopf. Der folgende Eingriff hält den Kopf fest.

## 4. Bessere Vorhersage und Schutz anderer Inhalte

Für den [zweiten Eingriff](h70-restore-protocol.md) bleibt das Training
bei Predict. Erst im Test stellen wir den früheren Vorhersagezustand
vor jedem Zweig wieder her. Alle während der Ablenkung bereits
geschriebenen Spuren bleiben bestehen. Ohne Ablenkung sind alle
Zähler exakt gleich. Die Tabelle zeigt die Änderung durch den Eingriff
gegenüber Predict in **Prozentpunkten**.

| Bedingung | Vorher alle vier | Beide Korrekturen | Übrige sechs | Vorher und beide Änderungen vollständig | Bestätigung | Ablenkung | Alle 20 | Neue Bindung |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 gemischt | −2,28 | +7,78 | −7,42 | +2,31 | −4,27 | −5,73 | +0,60 | −4,86 |
| 64 gemischt | −2,26 | +6,50 | −6,82 | +1,01 | −3,91 | −6,70 | −0,32 | −5,22 |
| 16 periodisch | −2,52 | +7,64 | −6,64 | +2,23 | −4,16 | −5,46 | +0,76 | −4,33 |
| 64 periodisch | −1,54 | +2,82 | −2,07 | +0,27 | −2,72 | −4,06 | −0,04 | −3,67 |

Bei 64 gemischten Schlüsseln steigt die Quote beider Korrekturen von
44,98 % auf 51,48 %. Die sechs übrigen Antworten bleiben nur noch
in 61,41 % gegenüber 68,23 % der Fälle richtig. Beide Effekte treten
auf allen zehn Graphen auf. Die Gesamtquote geht von 23,45 % auf
23,13 % zurück. Auch die Abfrage ohne neue Bindung enthält ein
Markertoken, dessen Schreibbeitrag der Eingriff beeinflussen kann.

Die Wiederherstellung setzt Kenntnis der Grenze und eine Kopie der
Koeffizienten voraus. Sie dient nur der Diagnose. Die Aufgabe hat vier
Schlüssel und drei Werte. Korrigierte Endbelegungen können mit
Trainingsbelegungen überlappen. Sprachqualität und freies Generieren
wurden hier nicht gemessen.

## Nächste Forschungsfrage

Ein Fehler am Zielneuron erhöht die Plastizität aller seiner gedämpften
Eingänge mit vorhandenem Schreibbeitrag. Welche davon zur falschen
Vorhersage beigetragen haben, bleibt offen. Der nächste Test sollte bei
identischem Zustand, identischem Lesekopf und gleicher gesamter
Schreibmenge nur die Verteilung innerhalb eines Zielneurons verändern.
Der Vergleich mit einer zufälligen Umverteilung würde zeigen, ob die
Richtung des einzelnen Eingangs und sein Anteil am Vorhersagefehler
beim Schutz unbeteiligter Zuordnungen helfen.

## Daten und Reproduktion

[4.860 Zeilen zur Vorhersage](h70-prediction.tsv) ·
[850 Zeilen zum Verhalten](h70-plasticity.tsv) ·
[4.080 Zeilen zum Zustand der Vorhersage](h70-forecast-memory.tsv) ·
[170 Zeilen zum Eingriff bei gleichem Lesekopf](h70-restore.tsv) ·
[Grafikskript](tools/h70_prediction_plot.py)

Token `2163abb`, NERVA `af5616a`, NERVA_Math `270e2e1`, CPU,
Rust 1.101.0 und Python 3.14.10. Die vier Tabellen wurden bytegleich
wiederholt. Das prüft die Reproduzierbarkeit auf denselben Graphen.
Bash im Token-Repository mit NERVA als Nachbarverzeichnis.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{prediction,forecast-memory,plasticity,restore}
export out
tools=docs/benchmarks/tools
cargo build --locked --release --example key_value_recall
for study in prediction forecast-memory
do
  export study
  printf '%s\n' {8101..8110} | xargs -P 8 -n 1 sh -ec '
    target/release/examples/key_value_recall "--h70-$study" "$1" > "$out/$study/$1.tsv"' _
done
printf '%s\n' {8101..8110}-{Off,Shadow,Predict,Uniform,Zero} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-plasticity \
    "${1%-*}" "${1#*-}" > "$out/plasticity/$1.tsv"' _
printf '%s\n' {8101..8110} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-plasticity "$1" Restore > "$out/restore/$1.tsv"' _
for study in prediction plasticity forecast-memory restore
do
  case "$study" in
    forecast-memory) runner=(python3 -B "$tools/h70_forecast_memory_report.py" --reference "$out/prediction.tsv") ;;
    restore) runner=(python3 -B "$tools/h70_plasticity_report.py" --restore "$out/plasticity.tsv") ;;
    *) runner=(python3 -B "$tools/h70_${study}_report.py") ;;
  esac
  "${runner[@]}" --combine "$out/$study/"*.tsv > "$out/$study.tsv"
  cmp "$out/$study.tsv" "docs/benchmarks/h70-$study.tsv"
  "${runner[@]}" "$out/$study.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die Grafik entsteht mit Matplotlib 3.11.2 über
`python3 -B docs/benchmarks/tools/h70_prediction_plot.py`.
Im Math-Repository prüft `lake env lean -DwarningAsError=true Token/Memory/SynapticTrace.lean`
den Namensraum `ActivityPrediction`.
